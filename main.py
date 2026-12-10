"""
App entry point:  uvicorn main:app --port 8000

    src/apps/routes.py        production entry point, byte-for-byte unchanged (WebSocket /api/miki/v2/ws/summarizer)
    src/apps/debug_routes.py  demo-only: console page, KB contents, CVA verdicts, Mermaid graphs
"""
from fastapi import FastAPI

from src.apps.routes import ms_router
from src.apps.debug_routes import debug_router

app = FastAPI(title="Miki real-time streaming (LangGraph)")
app.include_router(ms_router)
app.include_router(debug_router)
