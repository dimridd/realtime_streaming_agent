"""
PHASE II - answering a question addressed to Miki, as a LangGraph StateGraph.

Why a graph here: production chained the sources as nested generators -
stream_response -> (score < 5) -> generate_from_source -> (score < 5) -> generate_from_tavily -
with the "is this context good enough?" check parsed out of the first 20 characters of the streamed answer.
That fallback chain was commented out because it was hard to control. As a graph it becomes:
route -> retrieve -> grade -> (next source | generate), with the decision made BEFORE anything is spoken.

    START
      |
    route_query          (deterministic, ~0 ms: intro classifier, language, source plan)
      |-- intro --------> intro_reply (stream) ------------------------------+
      |                                                                      |
    retrieve  <--------------------+   (tools: transcript | Astra KB | Tavily)|
      |                            |                                         |
    grade_context  -- score < 5 ---+   (fast path: keyword coverage >= 0.8 -> no LLM call;
      |                                 otherwise LLM grader 0-10, same cut-off as extract_score_and_decide)
      |-- score >= 5, or no sources left
    generate             (stream sentence by sentence; Redis STOP checked before every sentence)
      |                                                                      |
    persist  <---------------------------------------------------------------+
      |               (Mongo, only if the answer was not interrupted)
     END

What is NOT in the graph: token buffering, wake word, answerability classifier, pause/drop commands and barge-in.
Those run on every token and stay plain code in src/core/utils.py.
"""
import asyncio
import re
from typing import List

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from src.agents.llm import prompts, run_agent, stream_text
from src.agents.state import AnswerState, GradeResult
from src.config import confy
from src.core.database import astra_index, insert_in_mongo
from src.core.globals import miki_introduction, redis_client
from src.core.lexical import coverage, split_sentences, strip_speaker
from src.core.models import miki_intro_fasttext, predict_with_fasttext
from src.core.search_engine import search_from_tavily

# "what is NRR" / "what does NRR mean" / "define churn" -> a term. "what is THE budget" -> a meeting fact.
DEFINITIONAL_RE = re.compile(
    r"\b(?:(?:what is|what are|whats|define|meaning of)\s+(?!the\b|our\b|your\b|their\b|we\b|they\b|it\b)\w+"
    r"|what does .+ (?:mean|stand for))\b")
RECAP_RE = re.compile(r"\b(summari[sz]e|summary|recap|catch me up|what (?:was|have we|did we) (?:been )?discuss(?:ed)?)\b")
_SPANISH = {"qué", "que", "cómo", "como", "cuál", "cual", "por", "el", "la", "los", "las", "es", "una", "del",
            "reunión", "dijo", "puedes", "resumen"}
NOT_FOUND = "I couldn't find that in this meeting or in the knowledge base yet."


def contains_spanish(text: str) -> bool:
    words = re.findall(r"[a-záéíóúñ]+", text.lower())
    return sum(w in _SPANISH for w in words) >= 2


def clean_query(query: str) -> str:
    return re.sub(r"\b(hey|hi|hello|miki)\b", " ", query.lower()).strip()


def _emit(kind: str, **data):
    get_stream_writer()({"type": kind, **data})


# ======================================================================= nodes
async def route_query(state: AnswerState) -> dict:
    """Deterministic router: no LLM on the hot path."""
    q = clean_query(state["query"])
    language = "es" if contains_spanish(state["query"]) else "en"
    if predict_with_fasttext(miki_intro_fasttext, state["query"]) == 1:
        route, plan = "intro", []
    elif RECAP_RE.search(q):
        route, plan = "grounded", ["transcript"]
    elif DEFINITIONAL_RE.search(q):
        route, plan = "grounded", ["knowledge_base", "transcript", "web"]   # a term: verified KB first
    else:
        route, plan = "grounded", ["transcript", "knowledge_base", "web"]   # a meeting fact: transcript first
    _emit("agent_trace", node="route_query", route=route, plan=plan, language=language)
    return {"route": route, "plan": plan[1:], "source": plan[0] if plan else "", "language": language}


async def retrieve(state: AnswerState) -> dict:
    """Tools only (no reasoning): fetch context from the current source."""
    q, source = clean_query(state["query"]), state["source"]
    if source == "transcript":
        context = _transcript_context(state.get("transcript_sentences", []), q)
    elif source == "knowledge_base":
        loop = asyncio.get_running_loop()      # Astra client is sync -> keep it off the event loop
        hits = await loop.run_in_executor(None, astra_index.search_content_threshold, q, 3, confy.KB_MIN_SIMILARITY)
        context = "\n".join(h["content"] for h in hits)
    else:
        docs = await search_from_tavily([q])
        context = "\n".join(f"{d['title']}: {d['content']}" for d in docs)
    return {"context": context}


async def grade_context(state: AnswerState) -> dict:
    """Validate before speaking. Fast path skips the LLM when the evidence obviously matches."""
    q, ctx, source = clean_query(state["query"]), state.get("context", ""), state["source"]
    best_cov = max((coverage(q, s) for s in split_sentences(ctx) or [ctx]), default=0.0)

    if not ctx.strip():
        result, mode = GradeResult(score=0, reason="no context returned"), "deterministic"
    elif RECAP_RE.search(q) and source == "transcript":
        result, mode = GradeResult(score=10, reason="recap request over the transcript"), "deterministic"
    elif best_cov >= confy.FAST_PATH_COVERAGE:
        result, mode = GradeResult(score=10, reason=f"fast path: keyword coverage {best_cov:.2f}"), "fast-path"
    else:
        def messages():
            return [{"role": "system", "content": prompts["grade_context_prompt"].format(
                question=q, source=source, context=ctx[:4000])}, {"role": "user", "content": "Return the JSON."}]
        result, mode = await run_agent("grade_context", messages, GradeResult,
                                       lambda: GradeResult(score=round(10 * best_cov), reason=f"keyword coverage {best_cov:.2f}"))

    attempt = {"source": source, "score": result.score, "mode": mode, "reason": result.reason}
    _emit("agent_trace", node="grade_context", **attempt)
    update = {"grade": result.score, "attempts": [attempt]}
    if result.score < confy.GRADE_THRESHOLD and state.get("plan"):
        update.update(source=state["plan"][0], plan=state["plan"][1:])     # fall back to the next source
    return update


async def generate(state: AnswerState) -> dict:
    passed = state.get("grade", 0) >= confy.GRADE_THRESHOLD
    source = state["source"] if passed else "none"
    _emit("agent_trace", node="generate", source=source)
    messages = _answer_messages(state, source) if passed else None
    return await _speak(state, messages, fallback_text=_offline_answer(state, source))


async def intro_reply(state: AnswerState) -> dict:
    messages = [{"role": "system", "content": prompts["intro_prompt_template"]},
                {"role": "user", "content": state["query"]}]
    return await _speak(state, messages, fallback_text=miki_introduction)


async def persist(state: AnswerState) -> dict:
    if not state.get("interrupted"):
        await insert_in_mongo({"query": state["query"], "meeting_id": state["meeting_id"],
                               "answer": state.get("answer", ""), "attempts": state.get("attempts", []),
                               "timestamp": asyncio.get_running_loop().time()},
                              state["tenant_name"], env=state.get("ENV", "LOCAL"))
    return {}


# ======================================================================= edges
def route_after_router(state: AnswerState) -> str:
    return "intro_reply" if state["route"] == "intro" else "retrieve"


def route_after_grade(state: AnswerState) -> str:
    if state["grade"] >= confy.GRADE_THRESHOLD:
        return "generate"
    # grade_context already moved `source` to the next one if any remained
    tried = {a["source"] for a in state.get("attempts", [])}
    return "retrieve" if state["source"] not in tried else "generate"


def build_answer_graph():
    g = StateGraph(AnswerState)
    g.add_node("route_query", route_query)
    g.add_node("intro_reply", intro_reply)
    g.add_node("retrieve", retrieve)
    g.add_node("grade_context", grade_context)
    g.add_node("generate", generate)
    g.add_node("persist", persist)

    g.add_edge(START, "route_query")
    g.add_conditional_edges("route_query", route_after_router, ["intro_reply", "retrieve"])
    g.add_edge("retrieve", "grade_context")
    g.add_conditional_edges("grade_context", route_after_grade, ["retrieve", "generate"])
    g.add_edge("generate", "persist")
    g.add_edge("intro_reply", "persist")
    g.add_edge("persist", END)
    return g.compile()


# ===================================================================== helpers
def _transcript_context(transcript_sentences: List[str], q: str, k: int = 4) -> str:
    # transcript_cache only prefixes "Speaker:" when the speaker changes -> carry the speaker forward
    sentences, speaker = [], ""
    for s in transcript_sentences:
        m = re.match(r"^([^:]{1,40}):\s*(.*)$", s)
        if m:
            speaker, s = m.group(1), m.group(2)
        if s.strip() and "miki" not in s.lower():                           # questions to Miki are not evidence
            sentences.append(f"{speaker}: {s}" if speaker else s)
    if RECAP_RE.search(q):
        return "\n".join(sentences[-10:])
    ranked = sorted(enumerate(sentences), key=lambda p: (-coverage(q, p[1]), -p[0]))   # ties -> most recent
    return "\n".join(s for _, s in ranked[:k] if coverage(q, s) > 0)


def _answer_messages(state: AnswerState, source: str) -> List[dict]:
    template = {"transcript": ("summarizer_prompt_template", "transcription"),
                "knowledge_base": ("external_prompt_template", "relevant_content"),
                "web": ("tavily_prompt_template", "relevant_content")}[source]
    # transcript answers get the whole running transcript, as in production; the graded excerpt is for routing
    content = (state.get("transcription") or state["context"])[-12000:] if source == "transcript" else state["context"]
    system = prompts[template[0]].format(**{template[1]: content})
    if state.get("language") == "es":
        system += "\n" + prompts["language_instruction_es"]
    return [{"role": "system", "content": system}, {"role": "user", "content": state["query"]}]


def _offline_answer(state: AnswerState, source: str) -> str:
    """Extractive answer used when no LLM is configured (keeps the demo runnable offline)."""
    if source == "none":
        return NOT_FOUND
    q, lines = clean_query(state["query"]), [l for l in state["context"].split("\n") if l.strip()]
    if source == "transcript":
        if RECAP_RE.search(q):
            points = [l for l in lines if len(strip_speaker(l).split()) >= 4][-4:]       # skip "understood."
            said = [f"{m.group(1)} said {_as_sentence(m.group(2))}" if (m := re.match(r"^([^:]{1,40}):\s*(.*)$", l))
                    else _as_sentence(l)[0].upper() + _as_sentence(l)[1:] for l in points]
            return "Here's a quick recap. " + " ".join(said)
        speaker_line = lines[0]
        m = re.match(r"^([^:]{1,40}):\s*(.*)$", speaker_line)
        return f"{m.group(1)} mentioned that {_as_sentence(m.group(2))}" if m else _as_sentence(speaker_line)
    text = lines[0].split(": ", 1)[-1] if source == "web" else lines[0]
    return " ".join(split_sentences(text)[:2])


def _as_sentence(text: str) -> str:
    text = strip_speaker(text).strip()
    return text if text.endswith((".", "!", "?")) else text + "."


async def _speak(state: AnswerState, messages, fallback_text: str) -> dict:
    """
    Sentence-level streaming through get_stream_writer(). Before every sentence the Redis key
    rs:_{meeting}_{tenant} is checked: STOP (barge-in / "Miki, pause") ends the answer immediately.
    """
    spoken: List[str] = []

    async def chunks():
        if messages is not None and confy.llm_enabled:
            async for piece in stream_text(messages):
                yield piece
        else:
            for s in split_sentences(fallback_text):
                await asyncio.sleep(confy.OFFLINE_SENTENCE_DELAY)
                yield s + " "

    buffer = ""
    async for piece in chunks():
        buffer += piece
        parts = re.split(r"(?<=[.!?])\s+", buffer)
        buffer = parts[-1]
        for sentence in parts[:-1]:
            if not await _say(state, sentence, spoken):
                return {"interrupted": True, "answer": " ".join(spoken)}
    if buffer.strip() and not await _say(state, buffer, spoken):
        return {"interrupted": True, "answer": " ".join(spoken)}
    return {"interrupted": False, "answer": " ".join(spoken)}


async def _say(state: AnswerState, sentence: str, spoken: List[str]) -> bool:
    if await redis_client.get(state["meeting_agent"]) == "STOP":
        _emit("interrupted")
        return False
    sentence = sentence.replace("**", "").replace("`", "").strip()
    if sentence:
        spoken.append(sentence)
        _emit("sentence", data=sentence)
    return True


answer_graph = build_answer_graph()
