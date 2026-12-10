"""Thin REST clients: Cohere embed + rerank, Groq chat completions."""
from dataclasses import dataclass
from typing import Literal

from rag.config import EMBED_BATCH, EMBED_DIM, LLM_MAX_TOKENS, get_settings
from rag.http import ProviderError, request_json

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


async def chat(system: str, user: str) -> Completion:
    """One-shot chat completion on Groq (OpenAI-compatible API).

    Raises:
        ProviderError: if Groq fails or returns no message.
    """
    settings = get_settings()
    body: dict[str, object] = {
        "model": settings.llm_model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": LLM_TEMPERATURE,
        "max_completion_tokens": LLM_MAX_TOKENS,
    }
    if settings.llm_model.startswith("openai/gpt-oss"):
        body |= {"reasoning_effort": "low", "include_reasoning": False}
    data = await request_json("groq", "POST", GROQ_URL, json=body, headers={
        "Authorization": f"Bearer {settings.groq_api_key}", "Content-Type": "application/json"})
    try:
        text = data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderError("groq", "chat response missing choices[0].message") from exc
    usage = data.get("usage", {})
    return Completion(text.strip(), int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)))
