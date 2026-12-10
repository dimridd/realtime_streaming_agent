"""@timed: logs how long a sync / async function (or async generator) took. Same decorator name as production."""
import functools
import inspect
import logging
import time

log = logging.getLogger("miki_summarizer.timing")


def timed(fn_name: str | None = None):
    def decorator(func):
        name = fn_name or func.__name__

        if inspect.isasyncgenfunction(func):
            @functools.wraps(func)
            async def agen_wrapper(*args, **kwargs):
                start = time.perf_counter()
                try:
                    async for item in func(*args, **kwargs):
                        yield item
                finally:
                    log.debug("[timed] %s took %.3fs", name, time.perf_counter() - start)
            return agen_wrapper

        if inspect.iscoroutinefunction(func):
            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                start = time.perf_counter()
                try:
                    return await func(*args, **kwargs)
                finally:
                    log.debug("[timed] %s took %.3fs", name, time.perf_counter() - start)
            return async_wrapper

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            start = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                log.debug("[timed] %s took %.3fs", name, time.perf_counter() - start)
        return sync_wrapper

    return decorator
