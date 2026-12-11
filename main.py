"""FastAPI entrypoint (Vercel detects `app` here). The UI is the Next.js app in web/, which proxies /api/* here."""
import logging
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from rag import pipeline, store
from rag.extract import MAX_FILE_BYTES, ExtractError, extract_text
from rag.config import MAX_QUERY_CHARS, MAX_TEXT_CHARS, ConfigError
from rag.http import ProviderError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("api")

MIN_QUERY_CHARS = 3
MAX_TITLE_CHARS = 120

app = FastAPI(title="Mini RAG", version="1.0.0")


def _valid_session(value: str) -> str:
    try:
        return str(uuid.UUID(value))
    except ValueError as exc:
        raise ValueError("session_id must be a UUID") from exc


class IngestRequest(BaseModel):
    session_id: str
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    title: str = Field(default="", max_length=MAX_TITLE_CHARS)  # blank -> derived from the text's first line
    source: str = Field(default="pasted", max_length=MAX_TITLE_CHARS)

    _session = field_validator("session_id")(_valid_session)

    @field_validator("source")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip() or "pasted"


class QueryRequest(BaseModel):
    session_id: str
    query: str = Field(min_length=MIN_QUERY_CHARS, max_length=MAX_QUERY_CHARS)

    _session = field_validator("session_id")(_valid_session)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    log.info("%s %s -> %d (%.0f ms)", request.method, request.url.path, response.status_code,
             (time.perf_counter() - start) * 1000)
    return response


@app.exception_handler(ProviderError)
async def provider_error(_: Request, exc: ProviderError) -> JSONResponse:
    log.error("provider failure: %s", exc)
    busy = exc.status == 429
    msg = f"{exc.provider} is rate-limiting requests, try again in a minute." if busy \
        else f"Upstream service ({exc.provider}) failed. Please retry."
    return JSONResponse({"error": msg}, status_code=503 if busy else 502)


@app.exception_handler(ConfigError)
async def config_error(_: Request, exc: ConfigError) -> JSONResponse:
    log.error("config: %s", exc)
    return JSONResponse({"error": "Server is missing configuration."}, status_code=500)


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    first = exc.errors()[0] if exc.errors() else {}
    field = ".".join(str(p) for p in first.get("loc", [])[1:]) or "request"
    return JSONResponse({"error": f"{field}: {first.get('msg', 'invalid input')}"}, status_code=422)


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/ingest", response_model=None)
async def ingest(req: IngestRequest) -> pipeline.IngestResult | JSONResponse:
    try:
        return await pipeline.ingest(req.session_id, req.text, req.title, req.source)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)


@app.post("/api/extract", response_model=None)
async def extract(request: Request, filename: str = "") -> dict[str, object] | JSONResponse:
    """Turn an uploaded PDF/DOCX/TXT/MD (raw request body) into text for the user to review before indexing."""
    if int(request.headers.get("content-length") or 0) > MAX_FILE_BYTES:
        return JSONResponse({"error": "File is over 4 MB."}, status_code=413)
    try:
        text = extract_text(filename[:MAX_TITLE_CHARS], await request.body())
    except ExtractError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    return {"text": text[:MAX_TEXT_CHARS], "chars": len(text), "truncated": len(text) > MAX_TEXT_CHARS}


@app.post("/api/query", response_model=pipeline.AskResult)
async def query(req: QueryRequest) -> pipeline.AskResult:
    return await pipeline.ask(req.session_id, req.query.strip())


@app.delete("/api/session/{session_id}", response_model=None)
async def clear_session(session_id: str) -> dict[str, str] | JSONResponse:
    try:
        sid = _valid_session(session_id)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    await store.ensure_collection()
    await store.delete_session(sid)
    return {"status": "cleared"}

