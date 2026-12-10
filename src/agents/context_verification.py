"""
Context Verification Agent (CVA): the ingest / skip gate in front of the knowledge base.

LLM mode : your verification prompt (src/prompts/summarizer.yaml) with JSON output validated by Pydantic.
Offline  : the same four checks as transparent rules: meeting relevance, intent relevance,
           usefulness (not just matching keywords) and evidence quality (no vendor facts from generic claims).
"""
import re
from typing import List, Tuple

from src.agents.llm import prompts, run_agent
from src.agents.state import VerificationResult
from src.core.lexical import coverage, keywords

_DEFINES = re.compile(r"\b(is|are|refers to|measures|means|stands for|defined as)\b", re.IGNORECASE)
_GENERIC_CLAIM = re.compile(
    r"\b(most|many|typically|generally|usually)\b[^.]{0,40}\b(vendors|companies|providers|businesses)\b", re.IGNORECASE)


def _heuristic(doc: dict, summary: str, previous_intent: str, current_intent: str,
               batch: List[str]) -> VerificationResult:
    text = f"{doc.get('title', '')} {doc.get('content', '')}"
    words = doc.get("content", "").split()
    meeting_terms = keywords(" ".join([summary, previous_intent, current_intent, *batch]))

    matches_query = coverage(doc["query"], text) >= 0.5
    is_relevant = matches_query and len(meeting_terms & keywords(text)) >= 1

    query_terms = keywords(doc["query"])
    density = sum(1 for w in words if keywords(w) & query_terms) / max(len(words), 1)
    keyword_stuffing = density > 0.25
    is_useful = len(words) >= 15 and not keyword_stuffing
    generic_claim = bool(_GENERIC_CLAIM.search(doc.get("content", "")))

    if is_relevant and is_useful and _DEFINES.search(doc.get("content", "")) and not generic_claim:
        evidence, reason = "direct_answer", "Substantive, on-topic explanation of a term the meeting is using."
    elif is_relevant and is_useful and generic_claim:
        evidence, reason = "insufficient", "General industry claim; must not be used to infer facts about a specific vendor."
    elif is_relevant and is_useful:
        evidence, reason = "supporting_context", "Relevant background, not a direct answer."
    elif matches_query and not is_useful:
        evidence, reason = "insufficient", "Shares keywords only (thin or keyword-stuffed content)."
    else:
        evidence, reason = "insufficient", "Not related to what this meeting is discussing."

    ingest = evidence in ("direct_answer", "supporting_context")
    return VerificationResult(is_relevant=is_relevant, is_useful=is_useful, evidence_type=evidence,
                              reason=reason, ingestion_decision="ingest" if ingest else "skip")


async def verify_document(doc: dict, summary: str, previous_intent: str, current_intent: str,
                          batch: List[str]) -> Tuple[VerificationResult, str]:
    def messages():
        return [{"role": "system", "content": prompts["context_verification_prompt"].format(
            meeting_summary=summary or "(not available yet)",
            previous_intent=previous_intent or "(none)",
            current_intent=current_intent or "(none)",
            current_batch="\n".join(batch),
            web_context=f"{doc.get('title', '')}\n{doc.get('content', '')}",
        )}, {"role": "user", "content": "Return the JSON verdict."}]

    return await run_agent("context_verification", messages, VerificationResult,
                           lambda: _heuristic(doc, summary, previous_intent, current_intent, batch))
