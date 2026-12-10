"""Orchestration: ingest (chunk -> embed -> upsert) and ask (embed -> MMR -> rerank -> LLM -> citations)."""
import hashlib
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone

from pydantic import BaseModel

from rag import providers, store
from rag.answer import NO_ANSWER_MESSAGE, SYSTEM_PROMPT, SourceText, build_user_prompt, parse_answer
from rag.chunking import chunk_text
from rag.config import (PRICE_EMBED_PER_M_TOKENS, PRICE_LLM_IN_PER_M, PRICE_LLM_OUT_PER_M,
                        PRICE_RERANK_PER_K_SEARCHES, RERANK_TOP_N, RETRIEVE_K, get_settings)

log = logging.getLogger("rag.pipeline")
SNIPPET_CHARS = 600
EMPTY_SESSION_MESSAGE = "No documents yet. Add some text on the left first."


class Usage(BaseModel):
    embed_tokens: int = 0
    rerank_searches: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    est_cost_usd: float = 0.0


class IngestResult(BaseModel):
    doc_id: str
    chunks: int
    timings_ms: dict[str, float]
    usage: Usage


class Source(BaseModel):
    n: int
    title: str
    source: str
    section: str
    position: int
    text: str
    rerank_score: float
    vector_score: float
    cited: bool


class AskResult(BaseModel):
    answer: str
    no_answer: bool
    citations: list[int]
    sources: list[Source]
    retrieved: int
    timings_ms: dict[str, float]
    usage: Usage
    model: str


@contextmanager
def _timed(timings: dict[str, float], stage: str) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[stage] = round((time.perf_counter() - start) * 1000, 1)


def _priced(usage: Usage) -> Usage:
    usage.est_cost_usd = round(
        usage.embed_tokens / 1e6 * PRICE_EMBED_PER_M_TOKENS
        + usage.rerank_searches / 1e3 * PRICE_RERANK_PER_K_SEARCHES
        + usage.llm_input_tokens / 1e6 * PRICE_LLM_IN_PER_M
        + usage.llm_output_tokens / 1e6 * PRICE_LLM_OUT_PER_M, 6)
    return usage


async def ingest(session_id: str, text: str, title: str, source: str) -> IngestResult:
    """Chunk, embed and upsert one document into the session's namespace.

    Raises:
        ValueError: if the text produces no chunks.
        ProviderError: if Cohere or Supabase fail.
    """
    timings: dict[str, float] = {}
    doc_id = hashlib.sha256(text.encode()).hexdigest()[:16]
    with _timed(timings, "total"):
        with _timed(timings, "chunk"):
            chunks = chunk_text(text)
        if not chunks:
            raise ValueError("The text is empty after cleanup.")
        with _timed(timings, "embed"):
            emb = await providers.embed([c.text for c in chunks], "search_document")
        now = datetime.now(timezone.utc).isoformat()
        points = [{
            "id": store.point_id(session_id, doc_id, c.position),
            "vector": vec,
            "payload": {"session_id": session_id, "doc_id": doc_id, "title": title, "source": source,
                        "section": c.section, "position": c.position, "char_start": c.char_start,
                        "token_estimate": c.token_estimate, "text": c.text, "created_at": now},
        } for c, vec in zip(chunks, emb.vectors, strict=True)]
        with _timed(timings, "upsert"):
            await store.ensure_collection()
            await store.upsert(points)
    log.info("ingest doc=%s chunks=%d timings=%s", doc_id, len(chunks), timings)
    return IngestResult(doc_id=doc_id, chunks=len(chunks), timings_ms=timings,
                        usage=_priced(Usage(embed_tokens=emb.tokens)))


async def ask(session_id: str, query: str) -> AskResult:
    """Answer a question from the session's documents with inline citations.

    Raises:
        ProviderError: if Cohere, Supabase or Groq fail.
    """
    settings = get_settings()
    timings: dict[str, float] = {}
    usage = Usage()
    sources: list[Source] = []
    answer, no_answer, cited = NO_ANSWER_MESSAGE, True, []
    with _timed(timings, "total"):
        with _timed(timings, "embed"):
            emb = await providers.embed([query], "search_query")
            usage.embed_tokens = emb.tokens
        with _timed(timings, "retrieve"):
            await store.ensure_collection()
            hits = await store.search_mmr(emb.vectors[0], session_id, RETRIEVE_K)
        if not hits:
            answer = EMPTY_SESSION_MESSAGE
        else:
            with _timed(timings, "rerank"):
                ranked = await providers.rerank(query, [h.payload.get("text", "") for h in hits], RERANK_TOP_N)
                usage.rerank_searches = 1
            sources = [_to_source(n, hits[r.index], r.relevance) for n, r in enumerate(ranked, start=1)]
            if sources and sources[0].rerank_score >= settings.min_relevance:
                with _timed(timings, "llm"):
                    prompt = build_user_prompt(query, [SourceText(s.title, s.section, s.text) for s in sources])
                    completion = await providers.chat(SYSTEM_PROMPT, prompt)
                usage.llm_input_tokens, usage.llm_output_tokens = completion.input_tokens, completion.output_tokens
                parsed = parse_answer(completion.text, len(sources))
                answer, no_answer, cited = parsed.text, parsed.no_answer, parsed.cited
    for s in sources:
        s.cited = s.n in cited
        s.text = s.text[:SNIPPET_CHARS] + ("…" if len(s.text) > SNIPPET_CHARS else "")
    log.info("ask hits=%d no_answer=%s cited=%s timings=%s", len(hits), no_answer, cited, timings)
    return AskResult(answer=answer, no_answer=no_answer, citations=cited, sources=sources, retrieved=len(hits),
                     timings_ms=timings, usage=_priced(usage), model=settings.llm_model)


def _to_source(n: int, hit: store.Hit, relevance: float) -> Source:
    p = hit.payload
    return Source(n=n, title=str(p.get("title", "Untitled")), source=str(p.get("source", "")),
                  section=str(p.get("section", "")), position=int(p.get("position", 0)),
                  text=str(p.get("text", "")), rerank_score=round(relevance, 4),
                  vector_score=round(hit.score, 4), cited=False)
