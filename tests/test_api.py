"""Route-level tests that need no providers."""
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_extract_returns_text_for_markdown():
    r = client.post("/api/extract?filename=a.md", content=b"# Hi\n\nbody")
    assert r.status_code == 200 and r.json()["text"] == "# Hi\n\nbody"


def test_extract_rejects_unknown_type_with_error_json():
    r = client.post("/api/extract?filename=a.exe", content=b"x")
    assert r.status_code == 422 and "Unsupported" in r.json()["error"]
