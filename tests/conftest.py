import os
import sys
from pathlib import Path

# must be set before src.config is imported
os.environ["MIKI_FORCE_OFFLINE"] = "true"
os.environ["MIKI_OFFLINE_SENTENCE_DELAY"] = "0"
os.environ["MIKI_TENANTS"] = "acme,globex"
os.environ.pop("TAVILY_API_KEY", None)
os.environ.pop("REDIS_HOST", None)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def clean_state():
    from src.agents import knowledge_graph
    from src.core.database import astra_index, knowledge_events, knowledge_runs, mongo_db
    from src.core.globals import enter_streaming, transcript_cache

    astra_index.docs.clear()
    astra_index.urls.clear()
    knowledge_graph._recently_researched.clear()
    knowledge_events.clear()
    knowledge_runs.clear()
    transcript_cache.clear()
    enter_streaming.clear()
    mongo_db.answers.clear()
    mongo_db.transcripts.clear()
    yield
