"""Eval: index several documents into ONE throwaway session, ask every question in eval/gold_multi.json, report metrics.

Run from the repo root:
  .venv/bin/python -m eval.run_eval                    # full run: retrieval + answers + LLM judge
  .venv/bin/python -m eval.run_eval --retrieval-only   # no LLM calls: hit@k / MRR only (cheap, for A/B tests)
Options: --no-judge (skip the faithfulness judge), --out PATH (write results JSON), --gold PATH.
Set HYBRID_SEARCH=1 to measure hybrid (BM25 + vector) retrieval; default is vector-only. Needs the same env vars as the app (.env is read automatically).
"""
import argparse
import asyncio
import json
import os
import unicodedata
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

from rag import pipeline, providers, store
from rag.chunking import chunk_text

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GOLD = "eval/gold_multi.json"
PAUSE_S = float(os.environ.get("EVAL_PAUSE_S", "8"))  # stay under Cohere trial rerank (10/min) and Groq TPM limits
JUDGE_SYSTEM = (
    "You grade a RAG answer. Given SOURCES and an ANSWER, decide whether every factual claim in the ANSWER is "
    'supported by the SOURCES. Reply with JSON only: {"faithful": true|false, "reason": "<one short sentence>"}.'
)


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


def is_gold(item: dict, source: Any, docs: dict[str, str]) -> bool:
    gold = gold_positions(docs[item["doc"]], item["gold_phrase"])
    assert gold, f"gold phrase not in {item['doc']}: {item['gold_phrase']!r}"
    return source.source == item["doc"] and source.position in gold


def score_answer(item: dict, result: pipeline.AskResult, docs: dict[str, str]) -> dict[str, Any]:
    if item.get("expect_no_answer"):
        return {"rank": None, "answer_ok": result.no_answer, "cited_ok": None}
    rank = next((i + 1 for i, s in enumerate(result.sources) if is_gold(item, s, docs)), None)
    answer = _norm(result.answer)
    facts_ok = all(any(_norm(alt) in answer for alt in alts) for alts in item["facts"])
    cited_ok = any(is_gold(item, s, docs) for s in result.sources if s.cited)
    return {"rank": rank, "answer_ok": facts_ok and not result.no_answer, "cited_ok": cited_ok}


async def judge(result: pipeline.AskResult) -> bool | None:
    """Ask the LLM whether the answer is fully supported by its cited sources; None if the judge output is unusable."""
    cited = [s for s in result.sources if s.cited] or result.sources
    sources = "\n\n".join(f"[{s.n}] {s.text}" for s in cited)
    reply = await providers.chat(JUDGE_SYSTEM, f"SOURCES:\n{sources}\n\nANSWER:\n{result.answer}")
    try:
        return bool(json.loads(reply.text[reply.text.index("{"):reply.text.rindex("}") + 1])["faithful"])
    except (ValueError, KeyError, TypeError):
        return None


def _block(subset: list[dict[str, Any]]) -> dict[str, Any]:
    ans = [r for r in subset if not r["no_answer_expected"]]
    refuse = [r for r in subset if r["no_answer_expected"]]
    n = len(ans)
    out: dict[str, Any] = {"answerable": n, "hit@1": sum(r["rank"] == 1 for r in ans),
                           "hit@5": sum(r["rank"] is not None for r in ans),
                           "mrr": round(sum(1 / r["rank"] for r in ans if r["rank"]) / n, 3) if n else None}
    if any(r["answer_ok"] is not None for r in subset):
        judged = [r for r in ans if r["faithful"] is not None]
        out |= {"answers_correct": sum(bool(r["answer_ok"]) for r in ans), "cites_gold": sum(bool(r["cited_ok"]) for r in ans),
                "faithful": f"{sum(r['faithful'] for r in judged)}/{len(judged)}" if judged else "n/a",
                "refusals_correct": f"{sum(bool(r['answer_ok']) for r in refuse)}/{len(refuse)}"}
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-question rows into overall and per-category metrics."""
    cats: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        cats[r["category"]].append(r)
    return {"overall": _block(rows), "by_category": {c: _block(v) for c, v in sorted(cats.items()) if c != "unanswerable"}}


async def ask_one(session: str, item: dict, docs: dict[str, str], retrieval_only: bool, use_judge: bool) -> dict[str, Any]:
    base = {"question": item["question"], "category": item["category"], "no_answer_expected": bool(item.get("expect_no_answer"))}
    if retrieval_only:
        r = await pipeline.retrieve(session, item["question"])
        rank = None if base["no_answer_expected"] else next((i + 1 for i, s in enumerate(r.sources) if is_gold(item, s, docs)), None)
        return base | {"rank": rank, "answer_ok": None, "cited_ok": None, "faithful": None,
                       "top_score": r.sources[0].rerank_score if r.sources else 0.0}
    result = await pipeline.ask(session, item["question"])
    scored = score_answer(item, result, docs)
    faithful = await judge(result) if use_judge and not result.no_answer else None
    return base | scored | {"faithful": faithful, "answer": result.answer, "latency_s": round(result.timings_ms["total"] / 1000, 2),
                            "top_score": result.sources[0].rerank_score if result.sources else 0.0}


async def run(gold_path: str, retrieval_only: bool, use_judge: bool) -> dict[str, Any]:
    gold = json.loads((ROOT / gold_path).read_text())
    docs = {Path(d["path"]).name: (ROOT / d["path"]).read_text() for d in gold["docs"]}
    session, rows = str(uuid.uuid4()), []
    try:
        for d in gold["docs"]:
            name = Path(d["path"]).name
            ing = await pipeline.ingest(session, docs[name], d["title"], name)
            print(f"Ingested {d['title']}: {ing.chunks} chunks")
        for i, item in enumerate(gold["questions"]):
            await asyncio.sleep(PAUSE_S if i else 0)
            rows.append(await ask_one(session, item, docs, retrieval_only, use_judge))
            print(f"[{i + 1}/{len(gold['questions'])}] {item['category']:12} rank={rows[-1]['rank']} ok={rows[-1]['answer_ok']}  {item['question'][:70]}")
    finally:
        await store.delete_session(session)
    return {"rows": rows, "summary": summarize(rows)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", default=DEFAULT_GOLD)
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--out", help="write full results JSON here")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    data = asyncio.run(run(args.gold, args.retrieval_only, not args.no_judge))
    print(json.dumps(data["summary"], indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(data, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
