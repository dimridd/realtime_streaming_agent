"""
Web search (Phase I research + Phase II last-resort fallback). Same entry point as production: search_from_tavily.

Tavily if TAVILY_API_KEY is set; otherwise a local corpus (data/web_corpus.json) that deliberately contains
bad pages (keyword spam, generic vendor claims) so the Context Verification Agent has something to reject.
"""
from typing import Any, Dict, List
import asyncio
import json

from src.config import BASE_DIR, confy
from src.core.lexical import coverage

_CORPUS = None


def _offline_corpus() -> List[Dict[str, Any]]:
    global _CORPUS
    if _CORPUS is None:
        _CORPUS = json.loads((BASE_DIR / "data" / "web_corpus.json").read_text(encoding="utf-8"))
    return _CORPUS


async def parallel_searches(queries: List[str], max_concurrency: int = 3, max_results: int = 3) -> List[Dict[str, Any]]:
    from tavily import AsyncTavilyClient  # type: ignore

    client = AsyncTavilyClient(api_key=confy.TAVILY_API_KEY)
    sem = asyncio.Semaphore(max_concurrency)

    async def do_search(q):
        async with sem:
            resp = await client.search(query=q, search_depth="basic", max_results=max_results)
        return [{"query": q, "url": r.get("url", ""), "title": r.get("title", ""), "content": r.get("content", "")}
                for r in resp.get("results", []) if r.get("content")]

    batches = await asyncio.gather(*(do_search(q) for q in queries))
    return [doc for batch in batches for doc in batch]


async def search_from_tavily(user_queries, max_results: int = 3) -> List[Dict[str, Any]]:
    queries = [user_queries] if isinstance(user_queries, str) else list(user_queries)
    if confy.web_enabled:
        return await parallel_searches(queries, max_results=max_results)

    results = []
    for q in queries:
        ranked = sorted(((coverage(q, d["title"] + " " + d["content"]), d) for d in _offline_corpus()),
                        key=lambda x: -x[0])
        results += [{"query": q, **d} for score, d in ranked[:max_results] if score >= 0.5]
    return results
