"""Route-level tests that need no providers."""
from fastapi.testclient import TestClient

import json

from main import app
from rag import pipeline

client = TestClient(app)


def test_extract_returns_text_for_markdown():
    r = client.post("/api/extract?filename=a.md", content=b"# Hi\n\nbody")
    assert r.status_code == 200 and r.json()["text"] == "# Hi\n\nbody"


def test_extract_rejects_unknown_type_with_error_json():
    r = client.post("/api/extract?filename=a.exe", content=b"x")
    assert r.status_code == 422 and "Unsupported" in r.json()["error"]


def test_stream_endpoint_is_ndjson_and_turns_failures_into_error_events(monkeypatch):
    async def ok(*_):
        yield {"type": "token", "text": "hi"}

    async def boom(*_):
        raise pipeline.providers.ProviderError("groq", "down", 500)
        yield  # pragma: no cover

    body = {"session_id": "3f2b8a4e-1c2d-4e5f-8a9b-0c1d2e3f4a5b", "query": "hello?"}
    monkeypatch.setattr(pipeline, "ask_stream", ok)
    r = client.post("/api/query/stream", json=body)
    assert r.headers["content-type"].startswith("application/x-ndjson")
    assert json.loads(r.text.splitlines()[0]) == {"type": "token", "text": "hi"}
    monkeypatch.setattr(pipeline, "ask_stream", boom)
    last = json.loads(client.post("/api/query/stream", json=body).text.splitlines()[-1])
    assert last["type"] == "error" and "groq" in last["error"]
