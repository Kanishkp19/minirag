"""Smoke test against the real services: each key, the Supabase schema, then one full ingest -> ask round trip.

Run from the repo root:  .venv/bin/python -m eval.smoke
Uses a throwaway session that is deleted at the end. Prints PASS/FAIL per step and exits 1 on the first failure.
"""
import asyncio
import sys
import uuid
from collections.abc import Awaitable, Callable

from eval.run_eval import ROOT, load_dotenv
from rag import pipeline, providers, store
from rag.config import EMBED_DIM, get_settings
from rag.http import request_json

GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
DOC = "# Office\n\nThe Jaipur office opens at 9:30 am and the cafeteria serves lunch at 1 pm."
QUESTION = "When does the Jaipur office open?"
EXPECTED = "9:30"


async def check_groq() -> str:
    s = get_settings()
    data = await request_json("groq", "GET", GROQ_MODELS_URL, headers={"Authorization": f"Bearer {s.groq_api_key}"})
    ids = {m["id"] for m in data.get("data", [])}
    if s.llm_model not in ids:
        raise RuntimeError(f"model {s.llm_model!r} not offered; set LLM_MODEL to one of: {sorted(ids)}")
    return s.llm_model


async def check_cohere() -> str:
    emb = await providers.embed(["hello"], "search_query")
    if len(emb.vectors[0]) != EMBED_DIM:
        raise RuntimeError(f"expected {EMBED_DIM}-d vectors, got {len(emb.vectors[0])}")
    return f"{EMBED_DIM}-d embeddings"


async def check_supabase() -> str:
    await store.ensure_collection()
    return "table 'chunks' reachable"


async def check_round_trip(session: str) -> str:
    ing = await pipeline.ingest(session, DOC, "Smoke test", "smoke")
    res = await pipeline.ask(session, QUESTION)
    if res.no_answer or EXPECTED not in res.answer or not res.citations:
        raise RuntimeError(f"unexpected answer: {res.answer!r}")
    top = res.sources[0]
    return f"{ing.chunks} chunk, answer {res.answer!r}, rerank {top.rerank_score}, cos {top.vector_score}"


async def step(name: str, fn: Callable[[], Awaitable[str]]) -> None:
    try:
        print(f"PASS  {name}: {await fn()}")
    except Exception as exc:  # report every failure the same way, then stop
        print(f"FAIL  {name}: {exc}")
        raise SystemExit(1) from exc


async def main() -> None:
    load_dotenv(ROOT / ".env")
    session = str(uuid.uuid4())
    await step("groq", check_groq)
    await step("cohere", check_cohere)
    await step("supabase", check_supabase)
    try:
        await step("ingest -> ask", lambda: check_round_trip(session))
    finally:
        await store.delete_session(session)
    print("All good. Start the app and try it in the browser.")


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
