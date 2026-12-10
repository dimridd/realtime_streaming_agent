"""
Settings object `confy` - same name and attributes that src/apps/routes.py reads
(MODEL_ID, HF_TOKEN, model_dir, ENV, log_level), plus the agentic-layer settings.

Every external service is optional. Without keys the app runs fully offline:
heuristic classifiers, in-memory Redis / Astra / Mongo, a local web corpus, rule-based agents.
"""
from pathlib import Path
import os

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# routes.py builds `AsyncOpenAI()` and `OpenAI()` at import time, and the OpenAI SDK raises if no key exists.
# A placeholder keeps routes.py byte-identical to production; it is never used for a request (see llm_enabled).
OFFLINE_OPENAI_KEY = "sk-offline-placeholder"
os.environ.setdefault("OPENAI_API_KEY", OFFLINE_OPENAI_KEY)


def _bool(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes"}


class Config:
    # --- names used by src/apps/routes.py (unchanged contract) ---------------
    ENV = os.getenv("ENV", "LOCAL")
    log_level = os.getenv("LOG_LEVEL", "INFO")
    MODEL_ID = os.getenv("MODEL_ID", "")                  # e.g. a RoBERTa classifier on the HF hub
    HF_TOKEN = os.getenv("HF_TOKEN") or None
    model_dir = BASE_DIR / "cls_models"                   # miki_cls_v5.bin (fastText) lives here if you have it

    # --- infrastructure (all optional) --------------------------------------
    REDIS_HOST = os.getenv("REDIS_HOST", "")              # empty -> in-memory Redis with TTL
    REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
    REDIS_PASSWORD = os.getenv("REDIS_PASSWORD") or None
    TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")      # empty -> data/web_corpus.json
    TENANTS = [t.strip() for t in os.getenv("MIKI_TENANTS", "acme,globex").split(",") if t.strip()]

    # --- LLM ----------------------------------------------------------------
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")
    FORCE_OFFLINE = _bool("MIKI_FORCE_OFFLINE")

    # --- agentic layer (src/agents) -------------------------------------------
    GRADE_THRESHOLD = int(os.getenv("MIKI_GRADE_THRESHOLD", "5"))      # same 0-10 cut-off as extract_score_and_decide
    FAST_PATH_COVERAGE = float(os.getenv("MIKI_FAST_PATH_COVERAGE", "0.8"))
    MAX_QUERY_REWRITES = int(os.getenv("MIKI_MAX_QUERY_REWRITES", "1"))
    KB_MIN_SIMILARITY = float(os.getenv("MIKI_KB_MIN_SIMILARITY", "0.67"))
    OFFLINE_SENTENCE_DELAY = float(os.getenv("MIKI_OFFLINE_SENTENCE_DELAY", "0.4"))
    EMIT_AGENT_TRACE = _bool("MIKI_EMIT_AGENT_TRACE", "true")     # extra "agent_trace" WS messages for the demo

    @property
    def llm_enabled(self) -> bool:
        key = os.getenv("OPENAI_API_KEY", "")
        return bool(key) and key != OFFLINE_OPENAI_KEY and not _bool("MIKI_FORCE_OFFLINE")

    @property
    def web_enabled(self) -> bool:
        return bool(self.TAVILY_API_KEY) and not _bool("MIKI_FORCE_OFFLINE")


confy = Config()
