"""Supabase (Postgres + pgvector) via its REST API: idempotent upserts, MMR search scoped to a session.

Schema lives in supabase/schema.sql (run once in the Supabase SQL editor).
"""
import json
import math
import uuid
from dataclasses import dataclass
from typing import Any

from rag.config import MAX_SESSION_CHUNKS, MMR_CANDIDATES, MMR_DIVERSITY, UPSERT_BATCH, ConfigError, get_settings
from rag.http import ProviderError, request_json

POINT_NAMESPACE = uuid.UUID("6f1c2b1e-5d0a-4c39-9a57-2f7f4f1d9b01")
TABLE = "chunks"
HTTP_NOT_FOUND = 404

_table_ready = False


@dataclass(frozen=True)
class Hit:
    id: str
    score: float  # cosine similarity to the query
    payload: dict[str, Any]


def point_id(session_id: str, doc_id: str, position: int) -> str:
    """Deterministic id, so re-ingesting the same text overwrites instead of duplicating."""
    return str(uuid.uuid5(POINT_NAMESPACE, f"{session_id}:{doc_id}:{position}"))


def _url(path: str) -> str:
    return f"{get_settings().supabase_url}/rest/v1/{path}"


def _headers(prefer: str = "") -> dict[str, str]:
    # Secret keys (sb_secret_...) go in `apikey` only; they are not JWTs.
    h = {"apikey": get_settings().supabase_key, "Content-Type": "application/json"}
    if prefer:
        h["Prefer"] = prefer
    return h


async def ensure_collection() -> None:
    """Check once per process that supabase/schema.sql has been applied.

    Raises:
        ConfigError: if the `chunks` table does not exist yet.
        ProviderError: if Supabase is unreachable or rejects the key.
    """
    global _table_ready
    if _table_ready:
        return
    try:
        await request_json("supabase", "GET", _url(f"{TABLE}?select=id&limit=1"), headers=_headers())
    except ProviderError as exc:
        if exc.status == HTTP_NOT_FOUND:
            raise ConfigError("Supabase table 'chunks' is missing: run supabase/schema.sql") from exc
        raise
    _table_ready = True


def _row(point: dict[str, Any]) -> dict[str, Any]:
    p = point["payload"]
    keys = ("session_id", "doc_id", "title", "source", "section", "position", "char_start", "token_estimate", "text")
    # Send pgvector's own text form "[x,y,...]" so the cast never depends on JSON-array coercion.
    return {"id": point["id"], **{k: p[k] for k in keys}, "embedding": json.dumps(point["vector"])}


async def upsert(points: list[dict[str, Any]]) -> None:
    """Upsert {id, vector, payload} points in batches; an existing id is overwritten."""
    for i in range(0, len(points), UPSERT_BATCH):
        await request_json("supabase", "POST", _url(f"{TABLE}?on_conflict=id"),
                           headers=_headers("resolution=merge-duplicates,return=minimal"),
                           json=[_row(p) for p in points[i:i + UPSERT_BATCH]])


def _cos(a: list[float], b: list[float]) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


def mmr_select(relevance: list[float], vectors: list[list[float]], k: int, diversity: float) -> list[int]:
    """Maximal Marginal Relevance: greedily pick items relevant to the query but unlike those already picked.

    Args:
        relevance: similarity of each candidate to the query.
        vectors: candidate embeddings, same order.
        k: how many to pick.
        diversity: 0 = pure relevance, 1 = pure novelty.
    Returns:
        Indices of the picked candidates, in pick order.
    """
    picked: list[int] = []
    left = list(range(len(vectors)))
    # ponytail: O(k * n) cosine in pure Python; fine for n=30 candidates, use numpy if candidates grow.
    while left and len(picked) < k:
        def score(i: int) -> float:
            redundancy = max((_cos(vectors[i], vectors[j]) for j in picked), default=0.0)
            return (1 - diversity) * relevance[i] - diversity * redundancy
        best = max(left, key=score)
        picked.append(best)
        left.remove(best)
    return picked


async def search_mmr(vector: list[float], session_id: str, limit: int) -> list[Hit]:
    """Fetch the top MMR_CANDIDATES by cosine for this session, then diversify down to `limit` with MMR."""
    rows: list[dict[str, Any]] = await request_json(
        "supabase", "POST", _url("rpc/match_chunks"), headers=_headers(),
        json={"query_embedding": json.dumps(vector), "p_session_id": session_id, "match_count": MMR_CANDIDATES})
    if not rows:
        return []
    order = mmr_select([r["similarity"] for r in rows], [r["embedding"] for r in rows], limit, MMR_DIVERSITY)
    hits = []
    for i in order:
        r = rows[i]
        payload = {k: v for k, v in r.items() if k not in ("embedding", "similarity", "id")}
        hits.append(Hit(str(r["id"]), float(r["similarity"]), payload))
    return hits


async def delete_session(session_id: str) -> None:
    """Remove every chunk this session indexed."""
    await request_json("supabase", "DELETE", _url(f"{TABLE}?session_id=eq.{session_id}"),
                       headers=_headers("return=minimal"))


async def session_chunks(session_id: str) -> list[Hit]:
    """Every chunk of this session (no embeddings), for keyword search. Capped at MAX_SESSION_CHUNKS.

    ponytail: BM25 runs in Python over the whole session, fine for a few hundred chunks. Past ~1k chunks per
    session, move it into Postgres full-text search (tsvector + GIN) instead.
    """
    cols = "id,doc_id,title,source,section,position,char_start,token_estimate,text"
    rows: list[dict[str, Any]] = await request_json(
        "supabase", "GET", _url(f"{TABLE}?select={cols}&session_id=eq.{session_id}&limit={MAX_SESSION_CHUNKS}"),
        headers=_headers())
    return [Hit(str(r["id"]), 0.0, {k: v for k, v in r.items() if k != "id"}) for r in rows]
