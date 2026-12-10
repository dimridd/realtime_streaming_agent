"""
The one place agents talk to an LLM.

run_agent() is the pattern every agent node uses:
    LLM enabled  -> structured JSON (JSON mode + Pydantic validation)
    LLM disabled -> deterministic heuristic (so the demo runs offline)
    LLM fails    -> same heuristic, labelled "heuristic-fallback"  (an agent never takes the meeting down)
"""
from typing import AsyncIterator, Callable, List, Tuple, Type, TypeVar
import logging

import yaml
from pydantic import BaseModel

from src.config import BASE_DIR, confy

log = logging.getLogger("miki_summarizer.agents")
T = TypeVar("T", bound=BaseModel)

with open(BASE_DIR / "src" / "prompts" / "summarizer.yaml", "r", encoding="utf-8") as f:
    prompts = yaml.safe_load(f)

_client = None


def _openai():
    global _client
    if _client is None:
        from openai import AsyncOpenAI
        _client = AsyncOpenAI()
    return _client


def llm_mode() -> str:
    return f"openai:{confy.OPENAI_MODEL}" if confy.llm_enabled else "offline-heuristics"


async def json_call(messages: List[dict], schema: Type[T]) -> T:
    resp = await _openai().chat.completions.create(
        model=confy.OPENAI_MODEL, messages=messages,
        response_format={"type": "json_object"}, temperature=0,
    )
    return schema.model_validate_json(resp.choices[0].message.content or "{}")


async def stream_text(messages: List[dict]) -> AsyncIterator[str]:
    """Async streaming: the event loop keeps serving the WebSocket while tokens arrive."""
    stream = await _openai().chat.completions.create(
        model=confy.OPENAI_MODEL, messages=messages, stream=True, temperature=0.1, top_p=0.75,
    )
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


async def run_agent(name: str, build_messages: Callable[[], List[dict]], schema: Type[T],
                    heuristic: Callable[[], T]) -> Tuple[T, str]:
    if not confy.llm_enabled:
        return heuristic(), "heuristic"
    try:
        return await json_call(build_messages(), schema), "llm"
    except Exception as exc:
        log.warning("[agent:%s] LLM call failed (%s) -> heuristic", name, exc)
        return heuristic(), "heuristic-fallback"
