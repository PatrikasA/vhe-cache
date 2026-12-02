from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")


def is_transient_provider_error(exc: Exception) -> bool:
    try:
        from openai import APIConnectionError, APIStatusError, APITimeoutError
    except ImportError:
        return False
    if isinstance(exc, (APIConnectionError, APITimeoutError)):
        return True
    if isinstance(exc, APIStatusError):
        status = int(getattr(exc, "status_code", 0) or 0)
        return status in {408, 409, 429} or status >= 500
    return False


async def call_with_transient_retry(
    operation: Callable[[], Awaitable[T]],
    *,
    max_attempts: int = 3,
    initial_delay_seconds: float = 0.25,
) -> tuple[T, int]:
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least one")
    calls = 0
    while True:
        calls += 1
        try:
            return await operation(), calls
        except Exception as exc:
            if calls >= max_attempts or not is_transient_provider_error(exc):
                setattr(exc, "vhe_provider_calls", calls)
                raise
            await asyncio.sleep(initial_delay_seconds * (2 ** (calls - 1)))
