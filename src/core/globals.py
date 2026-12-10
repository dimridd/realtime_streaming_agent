from collections import defaultdict
from typing import Dict, Optional
import asyncio
import time

from src.config import confy

# In-memory per-meeting transcript cache
transcript_cache = defaultdict(list)

active_tasks: Dict[str, asyncio.Task] = {}

enter_streaming = {}

# The last two questions put to Miki per meeting. The Context Verification Agent reads them as
# "previous active intent" / "current intent".
meeting_intents = defaultdict(lambda: {"previous": "", "current": ""})

miki_introduction = """Hello. I'm Miki, your AI powered chief of staff. I'm here to answer questions \
about the conversation, explain terms that come up, and help anyone catch up."""


class InMemoryRedis:
    """
    Async drop-in for the subset of redis.asyncio used by Miki (get / set with ex=).
    Used when REDIS_HOST is empty so the demo runs without infrastructure.
    """

    def __init__(self):
        self._store: Dict[str, tuple] = {}

    async def set(self, key: str, value: str, ex: Optional[int] = None):
        self._store[key] = (value, time.monotonic() + ex if ex else None)
        return True

    async def get(self, key: str):
        item = self._store.get(key)
        if not item:
            return None
        value, expires = item
        if expires is not None and time.monotonic() > expires:
            self._store.pop(key, None)
            return None
        return value


def create_redis_client():
    if not confy.REDIS_HOST:
        return InMemoryRedis()

    import redis.asyncio as redis  # only needed with a real Redis

    return redis.Redis(
        host=confy.REDIS_HOST,
        port=confy.REDIS_PORT,
        password=confy.REDIS_PASSWORD,
        decode_responses=True,
        socket_timeout=5,
        socket_connect_timeout=2,
        retry_on_timeout=True,
    )


# One client per process, shared by the hot path (sets STOP) and the answer graph (reads STOP).
redis_client = create_redis_client()
