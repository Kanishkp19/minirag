"""Candidate recall: does the gold chunk reach the reranker? Compares vector-only vs vector+BM25 candidates.

No rerank or LLM calls (only embeddings), so it is cheap. Includes bare-identifier queries ("FIN-129"), the case
where meaning-based search is weakest.   Run:  .venv/bin/python -m eval.candidate_recall
"""
import asyncio
import json
import re
import uuid

from eval.run_eval import ROOT, gold_positions, load_dotenv
from rag import pipeline, providers, store
from rag.config import RETRIEVE_K

ID_RE = re.compile(r"\b[A-Z]{2,3}-\d{3}\b")


async def main() -> None:
    load_dotenv(ROOT / ".env")
    gold = json.loads((ROOT / "eval/gold_multi.json").read_text())
    docs = {d["path"].split("/")[-1]: (ROOT / d["path"]).read_text() for d in gold["docs"]}
    session = str(uuid.uuid4())
    try:
        for d in gold["docs"]:
            name = d["path"].split("/")[-1]
            await pipeline.ingest(session, docs[name], d["title"], name)
        cases = []
        for q in gold["questions"]:
            if q["category"] != "exact-hard":
                continue
            ident = ID_RE.search(q["question"]).group(0)
            cases += [(q["question"], q), (ident, q), (f"{ident} approver", q)]
        vec_hits = kw_hits = 0
        for query, q in cases:
            emb = await providers.embed([query], "search_query")
            hits = await store.search_mmr(emb.vectors[0], session, RETRIEVE_K)
            both = await pipeline._add_keyword_hits(session, query, hits)
            gold_pos = gold_positions(docs[q["doc"]], q["gold_phrase"])
            in_vec = any(h.payload["source"] == q["doc"] and h.payload["position"] in gold_pos for h in hits)
            in_all = any(h.payload["source"] == q["doc"] and h.payload["position"] in gold_pos for h, _ in both)
            vec_hits, kw_hits = vec_hits + in_vec, kw_hits + in_all
            print(f"{'vec' if in_vec else '---'} {'hyb' if in_all else '---'}  {query[:70]}")
        print(f"\ngold chunk among reranker candidates: vector-only {vec_hits}/{len(cases)}, hybrid {kw_hits}/{len(cases)}")
    finally:
        await store.delete_session(session)


if __name__ == "__main__":
    asyncio.run(main())
