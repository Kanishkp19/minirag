"""Store tests: MMR selection and row mapping (pure functions, no network)."""
import json

from rag import store


def test_mmr_with_zero_diversity_is_plain_relevance_order():
    vecs = [[1, 0], [0.99, 0.1], [0, 1]]
    assert store.mmr_select([0.9, 0.8, 0.1], vecs, k=3, diversity=0.0) == [0, 1, 2]


def test_mmr_skips_near_duplicate_in_favour_of_new_information():
    # candidate 1 is almost identical to 0; candidate 2 is less relevant but different
    vecs = [[1, 0], [0.999, 0.01], [0, 1]]
    assert store.mmr_select([0.9, 0.89, 0.6], vecs, k=2, diversity=0.5) == [0, 2]


def test_mmr_handles_fewer_candidates_than_k():
    assert store.mmr_select([0.5], [[1, 0]], k=12, diversity=0.3) == [0]
    assert store.mmr_select([], [], k=12, diversity=0.3) == []


def test_row_flattens_payload_and_serialises_vector():
    payload = {"session_id": "s", "doc_id": "d", "title": "T", "source": "x.md", "section": "S",
               "position": 2, "char_start": 10, "token_estimate": 5, "text": "hi", "created_at": "ignored"}
    row = store._row({"id": "i", "vector": [0.5, -1.0], "payload": payload})
    assert row["id"] == "i" and row["position"] == 2 and "created_at" not in row
    assert json.loads(row["embedding"]) == [0.5, -1.0]
