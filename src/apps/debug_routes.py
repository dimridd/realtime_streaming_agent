"""Demo-only HTTP endpoints. Kept out of routes.py so the production entry point stays untouched."""
from fastapi import APIRouter
from fastapi.responses import FileResponse, PlainTextResponse

from src.agents.answer_graph import answer_graph
from src.agents.knowledge_graph import knowledge_graph
from src.agents.llm import llm_mode
from src.config import BASE_DIR, confy
from src.core.database import astra_index, knowledge_events, knowledge_runs, mongo_db
from src.core.globals import transcript_cache

debug_router = APIRouter()


@debug_router.get("/demo")
async def demo_page():
    return FileResponse(BASE_DIR / "static" / "index.html")


@debug_router.get("/debug/status")
async def status():
    return {"llm": llm_mode(), "web_search": "tavily" if confy.web_enabled else "offline-corpus",
            "redis": confy.REDIS_HOST or "in-memory", "tenants": confy.TENANTS}


@debug_router.get("/debug/knowledge")
async def knowledge(meeting_id: str | None = None):
    runs = [r for r in knowledge_runs if meeting_id is None or r["meeting_id"] == meeting_id]
    return {"documents": astra_index.list(), "verdicts": list(knowledge_events)[::-1], "runs": runs}


@debug_router.get("/debug/meetings/{meeting_id}")
async def meeting(meeting_id: str, tenant: str = "acme"):
    return {"transcript": [s for s in transcript_cache.get(meeting_id, []) if s],
            "answers": mongo_db.answers[tenant].get(meeting_id, [])}


@debug_router.get("/debug/graphs/{name}", response_class=PlainTextResponse)
async def graph(name: str):
    g = {"answer": answer_graph, "knowledge": knowledge_graph}[name]
    return g.get_graph().draw_mermaid()
