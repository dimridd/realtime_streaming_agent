"""
Graph state + agent output schemas.

STATE  = the shared dict every node reads; a node returns only the keys it changes.
REDUCER = how LangGraph merges a node's update into a key. Default: overwrite.
          `Annotated[list, operator.add]` = append. Used where several nodes / parallel branches
          contribute to the same list (audit trail of attempts, CVA verdicts from parallel verifiers).
"""
from typing import Annotated, List, Literal, TypedDict
import operator

from pydantic import BaseModel, Field


# ------------------------------------------------------------------ Phase II ---
class AnswerState(TypedDict, total=False):
    # input (from handle_new_request)
    query: str
    transcription: str            # the transcript string, as production passed it to the prompt
    transcript_sentences: List[str]   # same transcript, sentence by sentence (for retrieval)
    meeting_id: str
    tenant_name: str
    meeting_agent: str            # Redis key rs:_{meeting}_{tenant}: STOP / RUN
    ENV: str
    # set by route_query (deterministic)
    language: str                 # "en" | "es"
    route: str                    # "intro" | "grounded"
    plan: List[str]               # sources still to try, in order
    source: str                   # source being tried now
    # set by retrieve / grade_context
    context: str
    grade: int
    attempts: Annotated[List[dict], operator.add]   # reducer: one entry appended per source tried
    # set by generate
    answer: str
    interrupted: bool


# ------------------------------------------------------------------- Phase I ---
class KnowledgeState(TypedDict, total=False):
    tenant_key: str
    meeting_id: str
    new_sentences: List[str]
    meeting_summary: str
    previous_intent: str
    current_intent: str
    keyphrases: List[str]
    queries: List[str]
    documents: List[dict]
    round: int
    verdicts: Annotated[List[dict], operator.add]   # reducer: parallel CVA branches append safely
    ingested: Annotated[int, operator.add]           # reducer: summed across ingest rounds


class VerifyTask(TypedDict):
    """Private input for ONE parallel Context Verification branch (sent with Send)."""
    doc: dict
    round: int
    meeting_summary: str
    previous_intent: str
    current_intent: str
    new_sentences: List[str]


# ------------------------------------------------------------ agent outputs ---
class GradeResult(BaseModel):
    score: int = Field(ge=0, le=10)
    reason: str = ""


class VerificationResult(BaseModel):
    is_relevant: bool
    is_useful: bool
    evidence_type: Literal["direct_answer", "supporting_context", "insufficient"]
    reason: str
    ingestion_decision: Literal["ingest", "skip"]


class RewrittenQuery(BaseModel):
    query: str
