"""Pipeline tests with in-memory fakes for Cohere, Groq and Supabase (no network, no keys)."""
import pytest

from rag import pipeline, providers, store
from rag.config import Settings

SESSION = "3f2b8a4e-1c2d-4e5f-8a9b-0c1d2e3f4a5b"


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    saved: list[dict] = []
    llm_reply = {"text": "Annual leave is 24 days [1]."}
    settings = Settings("http://s", "k", "k", "k", "embed", "rerank", "llm", min_relevance=0.1)
    monkeypatch.setattr(pipeline, "get_settings", lambda: settings)

    async def fake_embed(texts, input_type):
        return providers.Embeddings([[0.1, 0.2] for _ in texts], tokens=10 * len(texts))

    async def fake_rerank(query, documents, top_n):
        score = 0.9 if any("leave" in d.lower() for d in documents) else 0.01
        return [providers.Ranked(i, score - i * 0.1) for i in range(min(top_n, len(documents)))]

    async def fake_chat(system, user):
        return providers.Completion(llm_reply["text"], 500, 20)

    async def fake_stream(system, user):
        text = llm_reply["text"]
        for i in range(0, len(text), 4):
            yield text[i:i + 4]
        yield providers.Completion(text, 500, 20)

    async def noop(*_args, **_kw):
        return None

    async def fake_upsert(points):
        saved.extend(points)

    async def fake_search(vector, session_id, limit):
        return [store.Hit(p["id"], 0.8, p["payload"]) for p in saved if p["payload"]["session_id"] == session_id][:limit]

    monkeypatch.setattr(providers, "embed", fake_embed)
    monkeypatch.setattr(providers, "rerank", fake_rerank)
    monkeypatch.setattr(providers, "chat", fake_chat)
    monkeypatch.setattr(providers, "chat_stream", fake_stream)
    monkeypatch.setattr(store, "ensure_collection", noop)
    monkeypatch.setattr(store, "upsert", fake_upsert)
    monkeypatch.setattr(store, "search_mmr", fake_search)

    async def fake_session_chunks(session_id):
        return [store.Hit(p["id"], 0.0, p["payload"]) for p in saved if p["payload"]["session_id"] == session_id]

    monkeypatch.setattr(store, "session_chunks", fake_session_chunks)
    return {"saved": saved, "llm": llm_reply}


async def test_ingest_is_idempotent_and_stores_citation_metadata(fakes):
    text = "# Leave\n\nAnnual leave is 24 days per year."
    first = await pipeline.ingest(SESSION, text, "Handbook", "pasted")
    second = await pipeline.ingest(SESSION, text, "Handbook", "pasted")
    assert first.doc_id == second.doc_id and first.chunks == 1
    assert fakes["saved"][0]["id"] == fakes["saved"][1]["id"]  # same point id -> overwrite in Supabase
    payload = fakes["saved"][0]["payload"]
    assert {payload["title"], payload["section"], payload["source"], payload["position"]} == {"Handbook", "Leave", "pasted", 0}
    assert first.usage.embed_tokens == 10 and first.usage.est_cost_usd > 0


async def test_ask_returns_cited_answer_with_sources(fakes):
    await pipeline.ingest(SESSION, "# Leave\n\nAnnual leave is 24 days per year.", "Handbook", "pasted")
    result = await pipeline.ask(SESSION, "How much leave do I get?")
    assert not result.no_answer and result.citations == [1]
    assert result.sources[0].cited and result.sources[0].section == "Leave"
    assert {"embed", "retrieve", "rerank", "llm", "total"} <= result.timings_ms.keys()
    assert result.usage.llm_input_tokens == 500


async def test_low_rerank_score_skips_llm(fakes):
    await pipeline.ingest(SESSION, "The office cafeteria serves lunch at noon.", "Handbook", "pasted")
    result = await pipeline.ask(SESSION, "What is the parental policy?")
    assert result.no_answer and "llm" not in result.timings_ms
    assert result.usage.llm_input_tokens == 0


async def test_empty_session_and_model_no_answer(fakes):
    empty = await pipeline.ask(SESSION, "anything?")
    assert empty.no_answer and empty.retrieved == 0
    await pipeline.ingest(SESSION, "Annual leave is 24 days.", "Handbook", "pasted")
    fakes["llm"]["text"] = "NO_ANSWER"
    result = await pipeline.ask(SESSION, "leave for contractors?")
    assert result.no_answer and result.citations == []


async def test_ingest_rejects_blank_text():
    with pytest.raises(ValueError):
        await pipeline.ingest(SESSION, "  \n ", "t", "pasted")


async def test_blank_title_is_derived_and_chars_echoed(fakes):
    text = "VEKTOROPS HANDBOOK (v2026.4)\n\nSECTION 6: RETENTION\nLogs are kept 45 days."
    result = await pipeline.ingest(SESSION, text, "  ", "pasted")
    assert result.title == "VEKTOROPS HANDBOOK (v2026.4)" and result.chars == len(text)
    assert fakes["saved"][0]["payload"]["title"] == result.title


async def _events(query):
    return [e async for e in pipeline.ask_stream(SESSION, query)]


async def test_stream_emits_sources_then_tokens_then_done(fakes):
    await pipeline.ingest(SESSION, "# Leave\n\nAnnual leave is 24 days per year.", "Handbook", "pasted")
    events = await _events("How much leave do I get?")
    assert [e["type"] for e in events][0] == "sources" and events[-1]["type"] == "done"
    streamed = "".join(e["text"] for e in events if e["type"] == "token")
    assert streamed == "Annual leave is 24 days [1]."
    assert events[-1]["result"]["citations"] == [1] and events[-1]["result"]["usage"]["llm_output_tokens"] == 20


async def test_stream_never_leaks_the_no_answer_sentinel(fakes):
    await pipeline.ingest(SESSION, "Annual leave is 24 days.", "Handbook", "pasted")
    fakes["llm"]["text"] = "NO_ANSWER"
    events = await _events("leave for contractors?")
    assert not [e for e in events if e["type"] == "token"]
    assert events[-1]["result"]["no_answer"] is True


async def test_stream_on_empty_session_finishes_without_llm():
    events = await _events("anything?")
    assert [e["type"] for e in events] == ["sources", "done"] and events[-1]["result"]["retrieved"] == 0


def _hybrid_on(monkeypatch):
    monkeypatch.setattr(pipeline, "get_settings",
                        lambda: Settings("http://s", "k", "k", "k", "embed", "rerank", "llm", min_relevance=0.1, hybrid=True))


async def test_keyword_hit_missed_by_vector_search_reaches_the_reranker(fakes, monkeypatch):
    _hybrid_on(monkeypatch)
    await pipeline.ingest(SESSION, "# Codes\n\nThe exception code is EX-7731 for late claims.", "Policy", "pasted")
    await pipeline.ingest(SESSION, "# Misc\n\nThe cafeteria serves lunch at noon.", "Other", "pasted")
    only_misc = [h for h in await store.search_mmr(None, SESSION, 12) if h.payload["section"] == "Misc"]

    async def vector_misses(vector, session_id, limit):
        return only_misc

    monkeypatch.setattr(store, "search_mmr", vector_misses)
    result = await pipeline.retrieve(SESSION, "what is EX-7731?")
    assert {s.via for s in result.sources} == {"vector", "keyword"}
    assert any(s.section == "Codes" and s.via == "keyword" for s in result.sources)


async def test_keyword_failure_falls_back_to_vector_only(fakes, monkeypatch):
    _hybrid_on(monkeypatch)
    await pipeline.ingest(SESSION, "Annual leave is 24 days.", "Handbook", "pasted")

    async def boom(session_id):
        raise pipeline.ProviderError("supabase", "down", 500)

    monkeypatch.setattr(store, "session_chunks", boom)
    result = await pipeline.retrieve(SESSION, "leave?")
    assert result.sources and {s.via for s in result.sources} == {"vector"}


async def test_hybrid_is_off_by_default_and_skips_the_keyword_stage(fakes):
    await pipeline.ingest(SESSION, "Annual leave is 24 days.", "Handbook", "pasted")
    result = await pipeline.ask(SESSION, "leave?")
    assert "keyword" not in result.timings_ms and {s.via for s in result.sources} == {"vector"}
