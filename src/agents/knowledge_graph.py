"""
PHASE I - background knowledge building, as a LangGraph StateGraph.

Why a graph here (and not plain code): this step makes decisions that depend on what came back.
  - every web document needs a judgement call (CVA)  -> LLM agent, run in PARALLEL, one branch per doc (Send)
  - if every result for a query is rejected          -> LOOP: rewrite the query and search again (bounded)
  - approved documents                                -> ingest; nothing new                  -> stop early
Production had STEP I-IV as straight-line code (commented out) with no verification and no retry.

    START
      |
    extract_keyphrases      (deterministic: KeyBERT / rule-based)        --no phrases--> END
      |
    check_kb_relevancy      (deterministic: Astra similarity >= 0.67 => already known)  --nothing new--> END
      |
    search_web  <-----------------------------+   (tool: Tavily)
      |  fan-out: Send() one task per document |
    verify_document x N     (LLM agent: CVA)   |  reducer `verdicts` merges parallel results
      |                                        |
    decide ---- queries with no approved doc --+-- rewrite_query (LLM agent, max MIKI_MAX_QUERY_REWRITES)
      |
    ingest                  (deterministic: chunk + embed + Astra, de-duplicated by URL)
      |
     END

It runs off the answer path (asyncio.create_task in routes.py), so its LLM calls never add latency to Miki's replies.
"""
import os
import re
import time
from typing import List

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from src.agents.context_verification import verify_document as cva_verify
from src.agents.llm import prompts, run_agent
from src.agents.state import KnowledgeState, RewrittenQuery, VerifyTask
from src.config import confy
from src.core.database import astra_index
from src.core.lexical import strip_speaker
from src.core.search_engine import search_from_tavily

# --------------------------------------------------------------------------- STEP I helpers
# Transcript sentences reach Phase I lower-cased and without punctuation (ProcessText), so acronyms are matched
# as lower-case terms. With MIKI_USE_KEYBERT=true, KeyBERT (production's extractor) is used instead.
DOMAIN_TERMS = {                        # spoken form -> search term (acronym kept: it is what people say)
    "net revenue retention": "nrr", "nrr": "nrr",
    "annual recurring revenue": "arr", "arr": "arr",
    "soc 2": "soc 2", "gdpr": "gdpr", "meddicc": "meddicc", "churn rate": "churn rate",
    "data residency": "data residency", "single sign on": "sso", "sso": "sso",
}
EXPANSIONS = {"nrr": "net revenue retention nrr", "arr": "annual recurring revenue arr",
              "sso": "single sign on sso", "gdpr": "gdpr data protection regulation"}
_kw_model = None
_recently_researched: dict = {}          # phrase -> timestamp; cost guard so every sentence doesn't re-search
RESEARCH_TTL_S = 600


def generate_keyphrases(sentences: List[str], top_n: int = 3) -> List[str]:
    global _kw_model
    # Questions put to Miki are answered by Phase II (which has its own web fallback); researching them
    # here too would double the Tavily calls. Phase I prepares knowledge for what PEOPLE are discussing.
    text = " ".join(strip_speaker(s) for s in sentences if "miki" not in s.lower()).lower()
    if not text.strip():
        return []
    if os.getenv("MIKI_USE_KEYBERT", "").lower() == "true":  # pragma: no cover - optional dependency
        if _kw_model is None:
            from keybert import KeyBERT
            _kw_model = KeyBERT(model="all-MiniLM-L6-v2")
        return [kw for kw, _ in _kw_model.extract_keywords(text, keyphrase_ngram_range=(1, 3), top_n=top_n)]
    found: List[str] = []
    for term, canonical in DOMAIN_TERMS.items():
        if re.search(rf"\b{re.escape(term)}\b", text) and canonical not in found:
            found.append(canonical)
    return found[:top_n]


def _trace(node: str, **data) -> dict:
    return {"node": node, **data}


# --------------------------------------------------------------------------- nodes
async def extract_keyphrases(state: KnowledgeState) -> dict:
    """STEP I (deterministic)."""
    return {"keyphrases": generate_keyphrases(state["new_sentences"])}


async def check_kb_relevancy(state: KnowledgeState) -> dict:
    """STEP II (deterministic): skip phrases the KB already covers, or that were researched recently."""
    now, queries = time.time(), []
    for phrase in state.get("keyphrases", []):
        if now - _recently_researched.get(phrase, 0) < RESEARCH_TTL_S:
            continue
        if astra_index.search_content_threshold(phrase, top_k=3, min_similarity=confy.KB_MIN_SIMILARITY):
            continue
        _recently_researched[phrase] = now
        queries.append(phrase)
    return {"queries": queries}


async def search_web(state: KnowledgeState) -> dict:
    """STEP III (tool): Tavily, or the offline corpus."""
    docs = await search_from_tavily(state["queries"])
    return {"documents": docs, "round": state.get("round", 0) + 1}


async def verify_document(task: VerifyTask) -> dict:
    """NEW: Context Verification Agent - runs once per document, all documents in parallel."""
    verdict, mode = await cva_verify(task["doc"], task["meeting_summary"], task["previous_intent"],
                                     task["current_intent"], task["new_sentences"])
    doc = task["doc"]
    return {"verdicts": [{"round": task["round"], "query": doc["query"], "url": doc.get("url", ""),
                          "title": doc.get("title", ""), "mode": mode, **verdict.model_dump(), "_doc": doc}]}


async def decide(state: KnowledgeState) -> dict:
    """Join point after the parallel verifiers (no state change; routing happens in route_after_decide)."""
    return {}


async def rewrite_query(state: KnowledgeState) -> dict:
    """LLM agent: one better query for each query whose results were all rejected."""
    failed = _failed_queries(state)
    reasons = {q: [v["reason"] for v in _this_round(state) if v["query"] == q] for q in failed}
    rewritten = []
    for q in failed:
        def messages(q=q):
            return [{"role": "system", "content": prompts["rewrite_query_prompt"].format(
                query=q, meeting_summary=state.get("meeting_summary", ""), reasons="; ".join(reasons[q]))},
                {"role": "user", "content": "Return the JSON."}]
        result, _ = await run_agent("rewrite_query", messages, RewrittenQuery,
                                    lambda q=q: RewrittenQuery(query=EXPANSIONS.get(q, f"{q} explained")))
        rewritten.append(result.query)
    return {"queries": rewritten}


async def ingest(state: KnowledgeState) -> dict:
    """STEP IV (deterministic): chunk + embed + upsert approved documents only."""
    approved = [v["_doc"] for v in _this_round(state) if v["ingestion_decision"] == "ingest"]
    return {"ingested": astra_index.build_from_documents(approved, tenant=state["tenant_key"])}


# --------------------------------------------------------------------------- edges
def _this_round(state: KnowledgeState) -> List[dict]:
    return [v for v in state.get("verdicts", []) if v["round"] == state.get("round", 0)]


def _failed_queries(state: KnowledgeState) -> List[str]:
    verdicts = _this_round(state)
    searched = {v["query"] for v in verdicts} | set(state.get("queries", []))
    return [q for q in searched if not any(v["query"] == q and v["ingestion_decision"] == "ingest" for v in verdicts)]


def route_after_keyphrases(state: KnowledgeState) -> str:
    return "check_kb_relevancy" if state.get("keyphrases") else END


def route_after_kb_check(state: KnowledgeState) -> str:
    return "search_web" if state.get("queries") else END


def fan_out_verification(state: KnowledgeState):
    """Map step: one Send per document -> N parallel verify_document runs in the same super-step."""
    docs = state.get("documents", [])
    if not docs:
        return "decide"
    return [Send("verify_document", {
        "doc": d, "round": state["round"], "meeting_summary": state.get("meeting_summary", ""),
        "previous_intent": state.get("previous_intent", ""), "current_intent": state.get("current_intent", ""),
        "new_sentences": state["new_sentences"]}) for d in docs]


def route_after_decide(state: KnowledgeState):
    """Reduce step: ingest what passed; retry queries where nothing passed (bounded); else stop."""
    nxt = []
    if any(v["ingestion_decision"] == "ingest" for v in _this_round(state)):
        nxt.append("ingest")
    if _failed_queries(state) and state.get("round", 0) <= confy.MAX_QUERY_REWRITES:
        nxt.append("rewrite_query")
    return nxt or END


# --------------------------------------------------------------------------- graph
def build_knowledge_graph():
    g = StateGraph(KnowledgeState)
    g.add_node("extract_keyphrases", extract_keyphrases)
    g.add_node("check_kb_relevancy", check_kb_relevancy)
    g.add_node("search_web", search_web)
    g.add_node("verify_document", verify_document)
    g.add_node("decide", decide)
    g.add_node("rewrite_query", rewrite_query)
    g.add_node("ingest", ingest)

    g.add_edge(START, "extract_keyphrases")
    g.add_conditional_edges("extract_keyphrases", route_after_keyphrases, ["check_kb_relevancy", END])
    g.add_conditional_edges("check_kb_relevancy", route_after_kb_check, ["search_web", END])
    g.add_conditional_edges("search_web", fan_out_verification, ["verify_document", "decide"])
    g.add_edge("verify_document", "decide")
    g.add_conditional_edges("decide", route_after_decide, ["ingest", "rewrite_query", END])
    g.add_edge("rewrite_query", "search_web")
    g.add_edge("ingest", END)
    return g.compile()


knowledge_graph = build_knowledge_graph()
