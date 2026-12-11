"""Thin REST clients: Cohere embed + rerank, Groq chat completions."""
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal

import httpx

from rag.config import EMBED_BATCH, EMBED_DIM, LLM_MAX_TOKENS, get_settings
from rag.http import ProviderError, client, request_json

COHERE_URL = "https://api.cohere.com/v2"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
LLM_TEMPERATURE = 0.1


@dataclass(frozen=True)
class Embeddings:
    vectors: list[list[float]]
    tokens: int


@dataclass(frozen=True)
class Ranked:
    index: int          # position in the list that was sent to the reranker
    relevance: float    # 0..1


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int


def _cohere_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {get_settings().cohere_api_key}", "Content-Type": "application/json"}


async def embed(texts: list[str], input_type: Literal["search_document", "search_query"]) -> Embeddings:
    """Embed texts with Cohere in batches of EMBED_BATCH.

    Raises:
        ProviderError: if Cohere fails or returns a malformed payload.
    """
    vectors: list[list[float]] = []
    tokens = 0
    for i in range(0, len(texts), EMBED_BATCH):
        data = await request_json("cohere", "POST", f"{COHERE_URL}/embed", headers=_cohere_headers(), json={
            "model": get_settings().embed_model,
            "texts": texts[i:i + EMBED_BATCH],
            "input_type": input_type,
            "embedding_types": ["float"],
            "output_dimension": EMBED_DIM,
        })
        try:
            vectors.extend(data["embeddings"]["float"])
        except (KeyError, TypeError) as exc:
            raise ProviderError("cohere", "embed response missing embeddings.float") from exc
        tokens += int(data.get("meta", {}).get("billed_units", {}).get("input_tokens", 0))
    return Embeddings(vectors, tokens)


async def rerank(query: str, documents: list[str], top_n: int) -> list[Ranked]:
    """Rerank documents for a query with Cohere; returns best first.

    Raises:
        ProviderError: if Cohere fails or returns a malformed payload.
    """
    if not documents:
        return []
    data = await request_json("cohere", "POST", f"{COHERE_URL}/rerank", headers=_cohere_headers(), json={
        "model": get_settings().rerank_model,
        "query": query,
        "documents": documents,
        "top_n": min(top_n, len(documents)),
    })
    try:
        return [Ranked(int(r["index"]), float(r["relevance_score"])) for r in data["results"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise ProviderError("cohere", "rerank response malformed") from exc


def _chat_body(system: str, user: str, model: str = "") -> dict[str, object]:
    settings = get_settings()
    model = model or settings.llm_model
    body: dict[str, object] = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": LLM_TEMPERATURE,
        "max_completion_tokens": LLM_MAX_TOKENS,
    }
    if model.startswith("openai/gpt-oss"):
        body |= {"reasoning_effort": "low", "include_reasoning": False}
    return body


def _groq_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {get_settings().groq_api_key}", "Content-Type": "application/json"}


async def chat(system: str, user: str, model: str = "") -> Completion:
    """One-shot chat completion on Groq (OpenAI-compatible API); `model` overrides the configured LLM.

    Raises:
        ProviderError: if Groq fails or returns no message.
    """
    data = await request_json("groq", "POST", GROQ_URL, json=_chat_body(system, user, model), headers=_groq_headers())
    try:
        text = data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderError("groq", "chat response missing choices[0].message") from exc
    usage = data.get("usage", {})
    return Completion(text.strip(), int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)))


def _stream_usage(event: dict) -> dict:
    """Groq reports token usage on the last chunk, either top-level or under x_groq."""
    return event.get("usage") or event.get("x_groq", {}).get("usage") or {}


async def chat_stream(system: str, user: str) -> AsyncIterator[str | Completion]:
    """Stream a chat completion: yields text deltas, then one final Completion with token counts and full text.

    Not retried (a retry after partial output would duplicate text).

    Raises:
        ProviderError: if Groq rejects the request or the connection drops mid-stream.
    """
    body = _chat_body(system, user) | {"stream": True, "stream_options": {"include_usage": True}}
    parts: list[str] = []
    usage: dict = {}
    try:
        async with client().stream("POST", GROQ_URL, json=body, headers=_groq_headers()) as resp:
            if resp.status_code >= 400:
                raise ProviderError("groq", f"HTTP {resp.status_code}: {(await resp.aread())[:300]!r}", resp.status_code)
            async for line in resp.aiter_lines():
                if not line.startswith("data:") or line.strip() == "data: [DONE]":
                    continue
                event = json.loads(line[5:])
                usage = _stream_usage(event) or usage
                for choice in event.get("choices", []):
                    if delta := (choice.get("delta") or {}).get("content"):
                        parts.append(delta)
                        yield delta
    except (httpx.HTTPError, json.JSONDecodeError) as exc:
        raise ProviderError("groq", f"stream failed: {exc}") from exc
    yield Completion("".join(parts).strip(), int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)))
