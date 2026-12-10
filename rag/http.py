"""One shared async HTTP client with retries for rate limits and transient errors."""
import asyncio
import logging
from typing import Any

import httpx

from rag.config import HTTP_RETRIES, HTTP_TIMEOUT_S

log = logging.getLogger("rag.http")

RETRY_STATUSES = {429, 500, 502, 503, 504}
BACKOFF_BASE_S = 1.0
MAX_RETRY_AFTER_S = 20.0

_client: httpx.AsyncClient | None = None


class ProviderError(RuntimeError):
    """An upstream API (Cohere, Groq, Supabase) failed after retries."""

    def __init__(self, provider: str, message: str, status: int | None = None):
        super().__init__(f"{provider}: {message}")
        self.provider = provider
        self.status = status


def client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(timeout=HTTP_TIMEOUT_S)
    return _client


def _retry_delay(resp: httpx.Response | None, attempt: int) -> float:
    header = resp.headers.get("retry-after") if resp is not None else None
    try:
        return min(float(header), MAX_RETRY_AFTER_S) if header else BACKOFF_BASE_S * 2**attempt
    except ValueError:
        return BACKOFF_BASE_S * 2**attempt


async def request_json(provider: str, method: str, url: str, *, headers: dict[str, str],
                       json: Any = None) -> Any:
    """Send a JSON request, retrying 429/5xx and network errors with backoff.

    Raises:
        ProviderError: on a non-retryable status or when retries run out.
    """
    resp: httpx.Response | None = None
    for attempt in range(HTTP_RETRIES + 1):
        try:
            resp = await client().request(method, url, headers=headers, json=json)
        except httpx.HTTPError as exc:
            if attempt == HTTP_RETRIES:
                raise ProviderError(provider, f"network error: {exc}") from exc
            await asyncio.sleep(_retry_delay(None, attempt))
            continue
        if resp.status_code < 400:
            return resp.json() if resp.content else {}  # PostgREST return=minimal has no body
        if resp.status_code not in RETRY_STATUSES or attempt == HTTP_RETRIES:
            break
        delay = _retry_delay(resp, attempt)
        log.warning("%s %s -> %s, retry in %.1fs", provider, url, resp.status_code, delay)
        await asyncio.sleep(delay)
    assert resp is not None
    raise ProviderError(provider, f"HTTP {resp.status_code}: {resp.text[:300]}", resp.status_code)
