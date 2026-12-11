"""Minimal eval: ingest web/public/sample.md into a throwaway session, run eval/gold.json, report metrics.

Run from the repo root:  .venv/bin/python -m eval.run_eval [DOC GOLD TITLE]
  e.g. .venv/bin/python -m eval.run_eval eval/fixtures/vektorops.md eval/gold_vektorops.json "VektorOps Handbook"
Needs the same env vars as the app (.env is read automatically).
"""
import asyncio
import json
import os
import sys
import uuid
from pathlib import Path

import unicodedata

from rag import pipeline, store
from rag.chunking import chunk_text

ROOT = Path(__file__).resolve().parent.parent
PAUSE_BETWEEN_QUESTIONS_S = 20  # stay under Groq free-tier tokens-per-minute and Cohere trial rerank limits


def load_dotenv(path: Path) -> None:
    """Tiny .env reader so the eval needs no extra dependency; existing env vars win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def _norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s).lower()


def gold_positions(doc: str, phrase: str) -> set[int]:
    """Chunk positions whose FULL text holds the gold phrase (API snippets are truncated, so match on position)."""
    return {c.position for c in chunk_text(doc) if _norm(phrase) in _norm(c.text)}


def score(item: dict, result: pipeline.AskResult, doc: str) -> dict:
    if item.get("expect_no_answer"):
        return {"answer_ok": result.no_answer, "rank": None, "cited_ok": None}
    gold = gold_positions(doc, item["gold_phrase"])
    assert gold, f"gold phrase not in sample: {item['gold_phrase']!r}"
    rank = next((i + 1 for i, s in enumerate(result.sources) if s.position in gold), None)
    answer = _norm(result.answer)
    facts_ok = all(any(_norm(alt) in answer for alt in alts) for alts in item["facts"])
    cited_ok = any(s.position in gold for s in result.sources if s.cited)
    return {"answer_ok": facts_ok and not result.no_answer, "rank": rank, "cited_ok": cited_ok}


async def main() -> None:
    load_dotenv(ROOT / ".env")
    doc_path, gold_path, title = (sys.argv[1:4] if len(sys.argv) >= 4
                                  else ("web/public/sample.md", "eval/gold.json", "Northwind Robotics Handbook"))
    gold = json.loads((ROOT / gold_path).read_text())
    session = str(uuid.uuid4())
    rows: list[tuple[dict, pipeline.AskResult, dict]] = []
    try:
        doc = (ROOT / doc_path).read_text()
        ing = await pipeline.ingest(session, doc, title, Path(doc_path).name)
        print(f"Ingested {ing.chunks} chunks in {ing.timings_ms['total']:.0f} ms")
        for i, item in enumerate(gold):
            if i:
                await asyncio.sleep(PAUSE_BETWEEN_QUESTIONS_S)
            result = await pipeline.ask(session, item["question"])
            rows.append((item, result, score(item, result, doc)))
            print(f"[{i + 1}] {item['question']}\n    -> {result.answer[:220]}\n    {rows[-1][2]}")
    finally:
        await store.delete_session(session)
    print_report(rows)


def print_report(rows: list[tuple[dict, pipeline.AskResult, dict]]) -> None:
    answerable = [s for item, _, s in rows if not item.get("expect_no_answer")]
    n = len(answerable)
    hit1 = sum(1 for s in answerable if s["rank"] == 1)
    hitk = sum(1 for s in answerable if s["rank"])
    mrr = sum(1 / s["rank"] for s in answerable if s["rank"]) / n
    print("\n| # | Question | Gold rank | Cited gold | Answer correct | Latency |\n|---|---|---|---|---|---|")
    for i, (item, res, s) in enumerate(rows, 1):
        rank = "n/a (no-answer case)" if item.get("expect_no_answer") else (s["rank"] or "miss")
        cited = "n/a" if s["cited_ok"] is None else ("yes" if s["cited_ok"] else "no")
        print(f"| {i} | {item['question']} | {rank} | {cited} | {'yes' if s['answer_ok'] else 'no'} | {res.timings_ms['total'] / 1000:.2f} s |")
    print(f"\nRetrieval (answerable, n={n}): hit@1 {hit1}/{n}, hit@5 {hitk}/{n}, MRR {mrr:.2f}")
    print(f"Answer success: {sum(1 for _, _, s in rows if s['answer_ok'])}/{len(rows)} (incl. no-answer case)")
    print(f"Citation precision proxy: {sum(1 for s in answerable if s['cited_ok'])}/{n} answers cite the gold chunk")


if __name__ == "__main__":
    asyncio.run(main())
