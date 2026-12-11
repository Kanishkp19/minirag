"""Orchestration: ingest (chunk -> embed -> upsert) and ask (embed -> MMR -> rerank -> LLM -> citations)."""
import hashlib
import logging
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel

from rag import keyword, providers, store
from rag.answer import NO_ANSWER_MESSAGE, NO_ANSWER_TOKEN, SYSTEM_PROMPT, SourceText, build_user_prompt, parse_answer
from rag.chunking import chunk_text
from rag.http import ProviderError
from rag.config import (PRICE_EMBED_PER_M_TOKENS, PRICE_LLM_IN_PER_M, PRICE_LLM_OUT_PER_M,
                        PRICE_RERANK_PER_K_SEARCHES, RERANK_TOP_N, RETRIEVE_K, KEYWORD_K, get_settings)

log = logging.getLogger("rag.pipeline")
EMPTY_SESSION_MESSAGE = "No documents yet. Add some text on the left first."
FALLBACK_TITLE = "Untitled"
MAX_TITLE_CHARS = 120


class Usage(BaseModel):
    embed_tokens: int = 0
    rerank_searches: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    est_cost_usd: float = 0.0


class IngestResult(BaseModel):
    doc_id: str
    title: str
    chunks: int
    chars: int  # echoed so a truncated paste is visible to the user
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
    via: str = "vector"   # which retriever found it: vector, keyword or both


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


def derive_title(text: str) -> str:
    """First non-blank line of the text (markdown '#' stripped), cut to MAX_TITLE_CHARS."""
    for line in text.splitlines():
        if line := line.strip().lstrip("#").strip():
            return line[:MAX_TITLE_CHARS]
    return FALLBACK_TITLE


def _with_context(title: str, section: str, text: str) -> str:
    """Contextual header for embedding/reranking, so a chunk carries its doc and section name."""
    return "\n".join(part for part in (title, section, text) if part)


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
    title = title.strip() or derive_title(text)
    doc_id = hashlib.sha256(text.encode()).hexdigest()[:16]
    with _timed(timings, "total"):
        with _timed(timings, "chunk"):
            chunks = chunk_text(text)
        if not chunks:
            raise ValueError("The text is empty after cleanup.")
        with _timed(timings, "embed"):
            emb = await providers.embed([_with_context(title, c.section, c.text) for c in chunks], "search_document")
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
    return IngestResult(doc_id=doc_id, title=title, chunks=len(chunks), chars=len(text), timings_ms=timings,
                        usage=_priced(Usage(embed_tokens=emb.tokens)))


@dataclass
class Retrieval:
    """Everything `ask` and `ask_stream` need before the LLM runs."""
    sources: list[Source]
    retrieved: int
    timings: dict[str, float]
    usage: Usage
    answerable: bool          # best rerank score cleared the relevance gate
    message: str = NO_ANSWER_MESSAGE


async def retrieve(session_id: str, query: str) -> Retrieval:
    """Embed the query, MMR-retrieve, rerank, and apply the relevance gate."""
    timings: dict[str, float] = {}
    usage = Usage()
    with _timed(timings, "total"):
        with _timed(timings, "embed"):
            emb = await providers.embed([query], "search_query")
            usage.embed_tokens = emb.tokens
        with _timed(timings, "retrieve"):
            await store.ensure_collection()
            hits = await store.search_mmr(emb.vectors[0], session_id, RETRIEVE_K)
        if not hits:
            return Retrieval([], 0, timings, usage, False, EMPTY_SESSION_MESSAGE)
        if get_settings().hybrid:
            with _timed(timings, "keyword"):
                candidates = await _add_keyword_hits(session_id, query, hits)
        else:
            candidates = [(h, "vector") for h in hits]
        with _timed(timings, "rerank"):
            docs = [_with_context(str(h.payload.get("title", "")), str(h.payload.get("section", "")),
                                  str(h.payload.get("text", ""))) for h, _ in candidates]
            ranked = await providers.rerank(query, docs, RERANK_TOP_N)
            usage.rerank_searches = 1
    sources = [_to_source(n, *candidates[r.index], r.relevance) for n, r in enumerate(ranked, start=1)]
    gate = bool(sources) and sources[0].rerank_score >= get_settings().min_relevance
    return Retrieval(sources, len(candidates), timings, usage, gate)


async def _add_keyword_hits(session_id: str, query: str, hits: list[store.Hit]) -> list[tuple[store.Hit, str]]:
    """Hybrid search: append the best BM25 matches the vector search missed; the reranker orders the union.

    Falls back to vector-only if the keyword scan fails (it is an enhancement, not a dependency).
    """
    tagged = [(h, "vector") for h in hits]
    try:
        chunks = await store.session_chunks(session_id)
    except ProviderError as exc:
        log.warning("keyword search skipped: %s", exc)
        return tagged
    texts = [_with_context(str(c.payload["title"]), str(c.payload["section"]), str(c.payload["text"])) for c in chunks]
    by_id = {h.id: i for i, (h, _) in enumerate(tagged)}
    for idx, _score in keyword.bm25_top(query, texts, KEYWORD_K):
        chunk = chunks[idx]
        if chunk.id in by_id:
            tagged[by_id[chunk.id]] = (tagged[by_id[chunk.id]][0], "both")
        else:
            tagged.append((chunk, "keyword"))
    return tagged


def _prompt(query: str, sources: list[Source]) -> str:
    return build_user_prompt(query, [SourceText(s.title, s.section, s.text) for s in sources])


def _finish(r: Retrieval, query: str, completion: providers.Completion | None) -> AskResult:
    """Parse the model output (if any), flag cited sources, and assemble the result."""
    answer, no_answer, cited = r.message, True, []
    if completion is not None:
        r.usage.llm_input_tokens, r.usage.llm_output_tokens = completion.input_tokens, completion.output_tokens
        parsed = parse_answer(completion.text, len(r.sources))
        answer, no_answer, cited = parsed.text, parsed.no_answer, parsed.cited
    for s in r.sources:
        s.cited = s.n in cited
    r.timings["total"] = round(sum(v for k, v in r.timings.items() if k != "total"), 1)
    log.info("ask hits=%d no_answer=%s cited=%s timings=%s", r.retrieved, no_answer, cited, r.timings)
    return AskResult(answer=answer, no_answer=no_answer, citations=cited, sources=r.sources, retrieved=r.retrieved,
                     timings_ms=r.timings, usage=_priced(r.usage), model=get_settings().llm_model)


async def ask(session_id: str, query: str) -> AskResult:
    """Answer a question from the session's documents with inline citations.

    Raises:
        ProviderError: if Cohere, Supabase or Groq fail.
    """
    r = await retrieve(session_id, query)
    completion = None
    if r.answerable:
        with _timed(r.timings, "llm"):
            completion = await providers.chat(SYSTEM_PROMPT, _prompt(query, r.sources))
    return _finish(r, query, completion)


async def ask_stream(session_id: str, query: str) -> AsyncIterator[dict[str, Any]]:
    """Like `ask`, but yields events: `sources`, then `token` deltas, then `done` with the full AskResult.

    The first tokens are held back until the reply is clearly not the NO_ANSWER sentinel.
    `done` carries the cleaned answer, which replaces whatever the client streamed so far.

    Raises:
        ProviderError: if Cohere, Supabase or Groq fail (before or during the stream).
    """
    r = await retrieve(session_id, query)
    yield {"type": "sources", "sources": [s.model_dump() for s in r.sources], "retrieved": r.retrieved}
    completion = None
    if r.answerable:
        held, released = "", False
        start = time.perf_counter()
        async for item in providers.chat_stream(SYSTEM_PROMPT, _prompt(query, r.sources)):
            if isinstance(item, providers.Completion):
                completion = item
                break
            if released:
                yield {"type": "token", "text": item}
                continue
            held += item
            probe = held.lstrip()
            if NO_ANSWER_TOKEN.startswith(probe):
                continue                      # could still turn into NO_ANSWER: keep holding
            released = not probe.startswith(NO_ANSWER_TOKEN)
            if released:
                yield {"type": "token", "text": held}
        r.timings["llm"] = round((time.perf_counter() - start) * 1000, 1)
    yield {"type": "done", "result": _finish(r, query, completion).model_dump()}


def _to_source(n: int, hit: store.Hit, via: str, relevance: float) -> Source:
    p = hit.payload
    return Source(n=n, title=str(p.get("title", FALLBACK_TITLE)), source=str(p.get("source", "")),
                  section=str(p.get("section", "")), position=int(p.get("position", 0)),
                  text=str(p.get("text", "")), rerank_score=round(relevance, 4),
                  vector_score=round(hit.score, 4), cited=False, via=via)
