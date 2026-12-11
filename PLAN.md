# Mini RAG: Build Plan

## Goal
A user pastes text or uploads a `.txt`/`.md` file. The text is chunked, embedded, and upserted into a hosted Qdrant collection.
A question then goes through vector search with MMR, then a Cohere reranker, then a Groq LLM. The answer has inline `[n]` citations
that map to source cards. The app also shows per-stage timings, token counts, and estimated cost. It is deployed on Vercel.

## Stack (all free tiers)
| Layer | Choice | Why |
|---|---|---|
| API | **FastAPI** (Python 3.12) on **Vercel** (zero-config FastAPI, `public/` served by CDN) | One deploy, one URL, no Render cold start |
| Frontend | Plain HTML + JS + CSS in `public/` | No build step; first screen loads from the CDN |
| Vector DB | **Qdrant Cloud** free cluster (1 GB) | Hosted, native **MMR** (v1.17+), tenant payload index |
| Embeddings | **Cohere `embed-v4.0`**, `output_dimension=1024`, cosine | `search_document` / `search_query` input types |
| Reranker | **Cohere `rerank-v3.5`** | Same key as embeddings; normalised 0–1 scores |
| LLM | **Groq `openai/gpt-oss-120b`** (env-overridable) | Free and fast. Groq retired its Llama models in Aug 2026 |
| HTTP | `httpx` async, direct REST, no vendor SDKs | Few dependencies, fast cold start, explicit retries |

## Index config (Qdrant)
- Collection `mini_rag_chunks`, vector size **1024**, distance **Cosine**.
- Payload: `session_id`, `doc_id`, `title`, `source`, `section`, `position`, `char_start`, `text`, `token_estimate`, `created_at`.
- Payload index `session_id`: keyword, `is_tenant: true`, so each browser session only sees its own documents.
- **Upsert strategy:** point id = `uuid5(session_id:doc_id:position)`, where `doc_id = sha256(text)[:16]`. Re-ingesting the same text
  overwrites the same points, so it is idempotent. Upserts go in batches of 64 with `wait=true`. The collection is created lazily on first use.

## Chunking
- Target **300 tokens**, overlap **50 tokens (~17%)** (was 800/100; too coarse for short docs). Tokens are estimated as `chars / 4`; no tokenizer download is needed on serverless.
- Structure-aware: split on markdown headings into sections, then paragraphs, then sentences, with a hard cut only for oversized sentences.
  Units are packed greedily, and the tail units (≤ the overlap budget) are carried into the next chunk.
- Metadata per chunk: source (file name / "pasted"), title, section heading, position, char offset.

## Retrieval → rerank → answer
1. Embed the query (`search_query`).
2. Qdrant `points/query` with `mmr {diversity: 0.3, candidates_limit: 30}`, `limit: 12`, filtered by `session_id`.
3. Cohere rerank keeps the **top 5**.
4. No-answer guard: if the best rerank score is below `MIN_RELEVANCE` (0.10), return "not found" without calling the LLM.
5. The LLM prompt gets numbered sources `[1]..[5]`. Rules: use only the sources, cite after every claim, and reply `NO_ANSWER` if they don't contain the answer.
6. Parse the citations and drop any `[n]` outside the range. Sources come back with a `cited` flag. The UI shows clickable chips.

## API
- `POST /api/ingest {session_id, text, title?, source?}` → `{doc_id, chunks, timings_ms, usage}`
- `POST /api/query {session_id, query}` → `{answer, no_answer, citations, sources[], timings_ms, usage, cost_usd}`
- `DELETE /api/session/{session_id}` → clears that session's points
- `GET /api/health`
- Validation: text ≤ 200k chars, query 3–1000 chars, session_id must be a UUID.
- Provider errors map to 502 with a clean message; HTTP 429 and 5xx are retried with backoff that honours `Retry-After`.
- Logging: per-request line (method, path, status, ms), plus per-stage timings.

## Layout
```
main.py              FastAPI app + routes + error handlers (Vercel entrypoint)
rag/config.py        settings from env, constants, price table
rag/http.py          shared httpx client + retrying post
rag/chunking.py      structure-aware chunker
rag/providers.py     Cohere embed/rerank, Groq chat
rag/store.py         Qdrant collection, upsert, MMR search, delete
rag/answer.py        prompt building, citation parsing
rag/pipeline.py      ingest() / ask() with timings + usage + cost
public/              index.html, app.js, style.css
tests/               chunking, answer, pipeline (fake providers)
eval/                sample_doc.md, gold.json, run_eval.py
```

## Eval
`eval/sample_doc.md` is an original handbook written for this project. `gold.json` holds 5 answerable questions plus 1 unanswerable one.
`run_eval.py` ingests the doc into a temporary session and runs each question. It reports:
- **recall@5**: the gold keyphrase appears in a reranked source
- **answer success**: every expected fact appears in the answer
- **citation validity**
It then deletes the session. Results go in the README.

## Order of work
1. Scaffold, config, http client → 2. chunker + tests → 3. providers + store → 4. answer + pipeline + tests →
5. FastAPI routes → 6. frontend → 7. sample doc + eval → 8. README (diagram, params, remarks) → 9. live keys: smoke test, eval, deploy.

## Needs from you
Free accounts and keys:
- Qdrant Cloud (cluster URL + API key)
- Cohere (trial key)
- Groq (API key)
- A Vercel account linked to GitHub
