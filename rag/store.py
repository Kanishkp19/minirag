"""Qdrant Cloud via REST: lazy collection setup, idempotent upserts, MMR search scoped to a session."""
import uuid
from dataclasses import dataclass
from typing import Any

from rag.config import EMBED_DIM, MMR_CANDIDATES, MMR_DIVERSITY, UPSERT_BATCH, get_settings
from rag.http import ProviderError, request_json

POINT_NAMESPACE = uuid.UUID("6f1c2b1e-5d0a-4c39-9a57-2f7f4f1d9b01")
HTTP_CONFLICT = 409

_collection_ready = False


@dataclass(frozen=True)
class Hit:
    id: str
    score: float  # cosine similarity to the query
    payload: dict[str, Any]


def point_id(session_id: str, doc_id: str, position: int) -> str:
    """Deterministic id, so re-ingesting the same text overwrites instead of duplicating."""
    return str(uuid.uuid5(POINT_NAMESPACE, f"{session_id}:{doc_id}:{position}"))


def _url(path: str = "") -> str:
    s = get_settings()
    return f"{s.qdrant_url}/collections/{s.collection}{path}"


def _headers() -> dict[str, str]:
    return {"api-key": get_settings().qdrant_api_key, "Content-Type": "application/json"}


def _session_filter(session_id: str) -> dict[str, Any]:
    return {"must": [{"key": "session_id", "match": {"value": session_id}}]}


async def _put_ignoring_conflict(path: str, body: dict[str, Any]) -> None:
    try:
        await request_json("qdrant", "PUT", _url(path), headers=_headers(), json=body)
    except ProviderError as exc:
        if exc.status != HTTP_CONFLICT:  # another instance created it first
            raise


async def ensure_collection() -> None:
    """Create the collection and payload indexes once per process if missing.

    Raises:
        ProviderError: if Qdrant is unreachable or rejects the schema.
    """
    global _collection_ready
    if _collection_ready:
        return
    exists = await request_json("qdrant", "GET", _url("/exists"), headers=_headers())
    if not exists.get("result", {}).get("exists"):
        await _put_ignoring_conflict("", {"vectors": {"size": EMBED_DIM, "distance": "Cosine"}})
        await _put_ignoring_conflict("/index", {"field_name": "session_id",
                                                "field_schema": {"type": "keyword", "is_tenant": True}})
        await _put_ignoring_conflict("/index", {"field_name": "doc_id", "field_schema": "keyword"})
    _collection_ready = True


async def upsert(points: list[dict[str, Any]]) -> None:
    """Upsert {id, vector, payload} points in batches, waiting for each write to be applied."""
    for i in range(0, len(points), UPSERT_BATCH):
        await request_json("qdrant", "PUT", _url("/points?wait=true"), headers=_headers(),
                           json={"points": points[i:i + UPSERT_BATCH]})


async def search_mmr(vector: list[float], session_id: str, limit: int) -> list[Hit]:
    """Top-`limit` points for this session, diversified with Qdrant's native MMR."""
    data = await request_json("qdrant", "POST", _url("/points/query"), headers=_headers(), json={
        "query": {"nearest": vector, "mmr": {"diversity": MMR_DIVERSITY, "candidates_limit": MMR_CANDIDATES}},
        "filter": _session_filter(session_id),
        "limit": limit,
        "with_payload": True,
    })
    points = data.get("result", {}).get("points", [])
    return [Hit(str(p["id"]), float(p.get("score", 0.0)), p.get("payload") or {}) for p in points]


async def delete_session(session_id: str) -> None:
    await request_json("qdrant", "POST", _url("/points/delete?wait=true"), headers=_headers(),
                       json={"filter": _session_filter(session_id)})
