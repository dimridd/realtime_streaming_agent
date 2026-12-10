"""
Storage layer. Same public names as production; local in-memory stand-ins so the demo needs no infrastructure:

    build_the_mapping / SessionManager / AstraDbClusterConnection -> tenant routing + per-cluster session
    AstraIndex (astra_index)                                      -> vector knowledge base (Phase I writes, Phase II reads)
    mongo_db / insert_in_mongo                                    -> transcript + answer persistence (recovery reads it)

process_sentence_to_kb_pipeline keeps its production signature and is still fired from routes.py with
asyncio.create_task. What changed: Phase I (STEP I-IV, commented out in production) is now the LangGraph
knowledge graph with the Context Verification Agent in front of ingestion -> src/agents/knowledge_graph.py
"""
from collections import defaultdict, deque
from datetime import datetime
from typing import Dict, List
import asyncio
import hashlib
import math
import time
import uuid

from src.config import confy
from src.core.globals import meeting_intents
from src.core.lexical import coverage, keywords, split_sentences
from src.core.logger import MikiSummarizerLogger
from src.core.instrumentation import timed

logger = MikiSummarizerLogger(name=__name__, log_level=confy.log_level)


# ------------------------------------------------------------------ tenants ---
def build_the_mapping() -> Dict[str, str]:
    """tenant_key -> cluster name. Production reads this from config/secrets."""
    return {"tenant_" + t.replace(".", "_").replace("-", "_"): "cluster_local" for t in confy.TENANTS}


class LocalSession:
    def __init__(self, cluster: str):
        self.cluster = cluster
        self.keyspace = None

    def set_keyspace(self, keyspace: str):
        self.keyspace = keyspace


class SessionManager:
    """One session per cluster, created lazily and reused (production: Cassandra/Astra sessions)."""

    def __init__(self, max_retries=3, retry_delay=2):
        self.sessions: Dict[str, LocalSession] = {}

    def get_session(self, cluster):
        if cluster not in self.sessions:
            self.sessions[cluster] = LocalSession(cluster)
        return self.sessions[cluster]


class AstraDbClusterConnection:
    """Production: per-tenant transcript tables in Astra. Here: an in-memory table per tenant."""

    def __init__(self):
        self.tables: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))

    def insert_entry(self, tenant_name, meeting_id, text, session=None):
        self.tables[tenant_name][meeting_id].append(text)

    def retrieve_the_transcript(self, tenant_name, meeting_id, session=None):
        return " ".join(self.tables[tenant_name][meeting_id])


# ------------------------------------------------------------ vector index ---
class HashingEmbedder:
    """Deterministic, dependency-free embedding (production: all-MiniLM-L6-v2 / OpenAI embeddings)."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        for tok in keywords(text):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


def initiate_splitter(text: str, chunk_size: int = 600) -> List[str]:
    chunks, current = [], ""
    for sentence in split_sentences(text):
        if current and len(current) + len(sentence) > chunk_size:
            chunks.append(current.strip())
            current = ""
        current += " " + sentence
    if current.strip():
        chunks.append(current.strip())
    return chunks


class AstraIndex:
    """
    In-memory stand-in for the Astra vector collection.
    similarity = 0.3 * cosine + 0.7 * keyword coverage (keeps named terms like "NRR" from being out-ranked).
    """

    def __init__(self):
        self.embedder = HashingEmbedder()
        self.docs: List[dict] = []
        self.urls = set()

    def build_from_documents(self, documents_all: List[dict], tenant: str = "") -> int:
        added = 0
        for doc in documents_all:
            url = doc.get("url") or doc.get("title", "")
            if url in self.urls:                       # de-duplicate: concurrent pipelines may find the same page
                continue
            self.urls.add(url)
            for chunk in initiate_splitter(doc["content"]):
                self.docs.append({"id": str(uuid.uuid4()), "tenant": tenant, "content": chunk,
                                  "embedding": self.embedder.embed(chunk),
                                  "metadata": {"url": doc.get("url", ""), "title": doc.get("title", ""),
                                               "query": doc.get("query", ""), "ingested_at": time.time()}})
                added += 1
        return added

    def search_content(self, query: str, top_k: int = 5) -> List[dict]:
        if not self.docs or not keywords(query):
            return []
        q = self.embedder.embed(query)
        scored = []
        for d in self.docs:
            cos = sum(a * b for a, b in zip(q, d["embedding"]))
            sim = 0.3 * cos + 0.7 * coverage(query, d["content"])
            scored.append({"content": d["content"], "metadata": d["metadata"], "similarity": round(sim, 3)})
        return sorted(scored, key=lambda r: -r["similarity"])[:top_k]

    def search_content_threshold(self, query: str, top_k: int = 5, min_similarity: float = 0.7) -> List[dict]:
        return [r for r in self.search_content(query, top_k) if r["similarity"] >= min_similarity]

    def list(self) -> List[dict]:
        return [{"content": d["content"], **d["metadata"]} for d in self.docs]


astra_index = AstraIndex()


# ------------------------------------------------------------------- mongo ---
class InMemoryMongo:
    def __init__(self):
        self.transcripts: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
        self.answers: Dict[str, Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))


mongo_db = InMemoryMongo()
knowledge_events: deque = deque(maxlen=200)      # Phase I decisions, exposed on /debug/knowledge
knowledge_runs: deque = deque(maxlen=200)        # one summary per Phase I graph run (drives the demo UI)


async def insert_in_mongo(data, tenant_name, env="LOCAL"):
    mongo_db.answers[tenant_name][data["meeting_id"]].append({**data, "meeting_date": str(datetime.today())})


# --------------------------------------------------------- Phase I pipeline ---
@timed("process_sentence_to_kb_pipeline")
async def process_sentence_to_kb_pipeline(
    tenant_key,
    meeting_id,
    new_sentences,
    session,
    astradb_cluster_connection
):
    """
    Full async background pipeline (never on the answer path):
        STEP I-IV -> knowledge_graph (LangGraph): keyphrases -> KB check -> Tavily -> Context Verification
                     Agent (parallel, one per document) -> ingest | rewrite query & retry | skip
        STEP V    -> transcript sync to Mongo (plain code: no decision to make, so no graph)
    """
    from src.agents.knowledge_graph import knowledge_graph
    from src.core.globals import transcript_cache
    from src.core.utils import insert_transcript_mongo

    extended_transcript = ". ".join(new_sentences)

    async def initiate_phase1():
        try:
            # STEP I-IV: agentic knowledge building
            history = [s for s in transcript_cache.get(meeting_id, []) if s][-8:]
            intents = meeting_intents[meeting_id]
            result = await knowledge_graph.ainvoke({
                "tenant_key": tenant_key,
                "meeting_id": meeting_id,
                "new_sentences": new_sentences,
                "meeting_summary": " ".join(history),
                "previous_intent": intents["previous"],
                "current_intent": intents["current"],
                "round": 0,
            })
            verdicts = [{k: val for k, val in v.items() if k != "_doc"} for v in result.get("verdicts", [])]
            for v in verdicts:
                knowledge_events.append({"meeting_id": meeting_id, "time": time.time(), **v})
            knowledge_runs.append({
                "meeting_id": meeting_id, "time": time.time(), "sentences": new_sentences,
                "keyphrases": result.get("keyphrases", []),
                "searched": sorted({v["query"] for v in verdicts}),
                "rounds": max((v["round"] for v in verdicts), default=0),
                "ingested_chunks": result.get("ingested", 0),
                "verdicts": verdicts,
            })
            if result.get("ingested"):
                logger.info(f"[Phase I] ingested {result['ingested']} chunk(s)", client_id=meeting_id)

            # STEP V: Insert Transcript into Mongo
            astradb_cluster_connection.insert_entry(tenant_key, meeting_id, extended_transcript, session)
            await insert_transcript_mongo(
                mongo_db=mongo_db,
                tenant_name=tenant_key,
                meeting_id=meeting_id,
                text=extended_transcript,
                word_limit=5000
            )
            logger.info(f"[Pipeline] All steps completed for meeting {meeting_id}")

        except Exception as e:
            logger.error(f"[Pipeline Error]: {e}", client_id=meeting_id)

    # Run full pipeline in background
    asyncio.ensure_future(initiate_phase1())
