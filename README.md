# Mini RAG

Paste text (or upload a `.txt` / `.md` file), then ask questions about it. The app returns a grounded answer with inline citations `[1] [2]` that link to the source snippets shown below the answer.

**Live demo:** [minirag-two.vercel.app](https://minirag-two.vercel.app) (API: [minirag-api.vercel.app/api/health](https://minirag-api.vercel.app/api/health)) · **Resume:** _TODO link_ · **Author:** Kanishk Pandey

Pipeline: **chunk → Cohere embed → Supabase pgvector (+ MMR) → Cohere rerank → Groq LLM → citations**, with a FastAPI backend and a Next.js 16 frontend (TypeScript + Tailwind v4), both on Vercel.

## Architecture

```mermaid
flowchart LR
    subgraph Web["Next.js on Vercel (web/)"]
        UI[Paste / upload · Ask · Answer + sources + timings]
        PX["rewrite /api/* → BACKEND_URL"]
        UI --> PX
    end
    subgraph API["FastAPI on Vercel (Python 3.12)"]
        ING["/api/ingest"] --> CH[Chunker<br/>300 tok, 50 overlap]
        Q["/api/query"] --> RET[Retrieve<br/>MMR top-12]
        RET --> RR[Rerank top-5]
        RR --> GATE{best score<br/>≥ 0.10?}
        GATE -- no --> NA[No-answer]
        GATE -- yes --> LLM[Grounded prompt<br/>+ citation parser]
    end
    PX -->|session_id| ING & Q
    CH -->|search_document| EMB[(Cohere embed-v4.0<br/>1024-d)]
    EMB -->|upsert| QD[(Supabase pgvector<br/>public.chunks)]
    Q -->|search_query| EMB
    RET <--> QD
    RR <--> CR[(Cohere rerank-v3.5)]
    LLM <--> GQ[(Groq<br/>openai/gpt-oss-120b)]
```

| Path | What it does |
|---|---|
| `main.py` | FastAPI app, request validation, error mapping, request logging |
| `rag/chunking.py` | Structure-aware chunker (headings → paragraphs → sentences) |
| `rag/providers.py` | Cohere embed + rerank, Groq chat (plain REST via `httpx`) |
| `rag/store.py` | Supabase REST: idempotent upsert, cosine search + MMR, session delete |
| `supabase/schema.sql` | Table, HNSW index, RLS, `match_chunks` search function |
| `rag/answer.py` | Grounded prompt, `NO_ANSWER` sentinel, citation parsing |
| `rag/pipeline.py` | `ingest()` / `ask()` with per-stage timings, token usage and cost estimate |
| `rag/http.py` | Shared async client; retries 429/5xx with backoff, honouring `Retry-After` |
| `web/` | Next.js app: `components/RagApp.tsx` (session + state), `Library.tsx` (paste/upload/index), `AskPanel.tsx` + `Answer.tsx` (question, cited answer, timings, sources); `public/sample.md` |
| `eval/` | Gold set + eval script |

## Index config (Supabase Postgres + pgvector)

Schema: [`supabase/schema.sql`](supabase/schema.sql), run once in the Supabase SQL editor.

| Setting | Value |
|---|---|
| Table | `public.chunks` |
| Vectors | `embedding vector(1024)`, **cosine** (Cohere `embed-v4.0` with `output_dimension=1024`) |
| Index | **HNSW** on `embedding vector_cosine_ops`; b-tree on `session_id` |
| Columns (metadata) | `session_id`, `doc_id`, `title`, `source`, `section`, `position`, `char_start`, `token_estimate`, `text`, `created_at` |
| Upsert strategy | Row id = `uuid5("{session_id}:{doc_id}:{position}")`, with `doc_id = sha256(text)[:16]`. PostgREST upsert (`on_conflict=id`, `resolution=merge-duplicates`), so re-indexing the same text **overwrites** instead of duplicating. Batches of 64. |
| Search | SQL function `match_chunks(query_embedding, p_session_id, match_count)` returns the top 30 by cosine distance (`<=>`) for that session. |
| Tenancy | Each browser gets a random UUID `session_id` (in localStorage). Every search and delete is filtered by it, so users only see their own documents. |
| Security | Row Level Security is on with no policies, and `match_chunks` is revoked from `anon`/`authenticated`: only the server's secret key can read or write. |

## Chunking

- **Size 300 tokens, overlap 50 tokens (~17%).** Started at 800, but a 5k-char handbook then became only 2 chunks spanning several sections each; 300 gives about one section per chunk, sharper citations and smaller LLM prompts (eval stayed 6/6 on both test docs). Tokens are estimated as `chars / 4`. This avoids shipping a tokenizer to a serverless function; Cohere reports the real billed tokens, and the UI shows them.
- **Structure-aware:** markdown headings set the `section` label. Paragraphs are split into sentences, and units are packed greedily up to the budget. The last sentences (≤ 100 tokens) of a chunk are repeated at the start of the next one, so facts that straddle a boundary are still retrievable. Runaway sentences are hard-cut.
- Each chunk stores `source`, `title`, `section`, `position` and `char_start`, and these show up in the citations.

## Retriever + reranker

| Stage | Setting |
|---|---|
| Query embedding | Cohere `embed-v4.0`, `input_type=search_query` |
| Retrieval | pgvector cosine search returns **30 candidates** for the session, then **MMR** (`diversity 0.3`, i.e. λ = 0.7) picks **top 12** in Python (`store.mmr_select`) |
| Rerank | Cohere `rerank-v3.5`, keeps **top 5** |
| No-answer gate | If the best rerank score is **< 0.10** (`MIN_RELEVANCE`), return "not found" without calling the LLM |
| LLM | Groq `openai/gpt-oss-120b`, temperature 0.1, max 700 output tokens, `reasoning_effort=low` |
| Answer rules | Use only the numbered sources; cite after every factual sentence; reply `NO_ANSWER` if the sources don't contain the answer. Out-of-range citations are stripped server-side. |

## Providers (all free tiers)

| Need | Provider |
|---|---|
| Vector DB | [Supabase](https://supabase.com) free project (Postgres + pgvector) |
| Embeddings + rerank | [Cohere](https://dashboard.cohere.com) trial key |
| LLM | [Groq](https://console.groq.com) |
| Hosting | [Vercel](https://vercel.com): one project for the FastAPI backend (repo root), one for the Next.js frontend (`web/`) |

## Quick start

```bash
git clone https://github.com/Kanishkp19/minirag && cd minirag
python3.12 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
cp .env.example .env        # fill in SUPABASE_URL, SUPABASE_SECRET_KEY, COHERE_API_KEY, GROQ_API_KEY
# once: run supabase/schema.sql in the Supabase SQL editor
.venv/bin/python -m eval.smoke   # checks every key + one real ingest -> ask round trip
.venv/bin/uvicorn main:app --env-file .env --port 8000 --reload

# second terminal: the UI (proxies /api/* to http://127.0.0.1:8000 by default)
cd web && npm install && npm run dev
# open http://localhost:3000 → "load the sample handbook" → ask "How many days of annual leave do I get?"
```

Tests (no keys or network needed; providers are faked):

```bash
.venv/bin/pytest -q
```

Deploy (two Vercel projects from the same repo, so API keys never reach the browser):

1. **Backend:** import the repo with root directory `.` (auto-detected as FastAPI) and add the four provider env vars.
2. **Frontend:** import the same repo again with root directory `web` (auto-detected as Next.js) and set `BACKEND_URL` to the backend's URL. The browser only calls the frontend origin; Next.js rewrites `/api/*` to the backend server-side, so there is no CORS setup.

### API

| Method | Path | Body | Returns |
|---|---|---|---|
| `POST` | `/api/ingest` | `{session_id, text, title?, source?}` | `doc_id, chunks, timings_ms, usage` |
| `POST` | `/api/query` | `{session_id, query}` | `answer, no_answer, citations, sources[], retrieved, timings_ms, usage, model` |
| `DELETE` | `/api/session/{session_id}` | none | clears that session's vectors |
| `GET` | `/api/health` | none | `{status: ok}` |

Errors always come back as `{"error": "..."}`: `422` for invalid input, `502` when a provider fails, `503` when a provider rate-limits.

## Evaluation

The gold set ([`eval/gold.json`](eval/gold.json)) has 5 answerable questions and 1 unanswerable question about [`web/public/sample.md`](web/public/sample.md). That document is an original, fictional handbook written for this project. To run the eval:

```bash
.venv/bin/python -m eval.run_eval
```

Metrics:
- **hit@1 / hit@5 / MRR**: rank of the chunk containing the gold phrase after reranking
- **Answer success**: every expected fact appears in the answer, or the no-answer case is correctly refused
- **Citation proxy**: the answer cites the gold chunk

Results (live run on 10 Dec 2026: Supabase pgvector, Cohere `embed-v4.0` + `rerank-v3.5`, Groq `openai/gpt-oss-120b`):

| # | Question | Gold rank | Cited gold | Answer correct | Latency |
|---|---|---|---|---|---|
| 1 | Paid annual leave and carry-over? | 1 | yes | yes | 2.97 s |
| 2 | Yearly learning budget? | 1 | yes | yes | 1.97 s |
| 3 | Deadline for expense claims? | 1 | yes | yes | 2.67 s |
| 4 | Home internet reimbursement? | 1 | yes | yes | 2.22 s |
| 5 | Before entering the robot test bay? | 1 | yes | yes | 21.10 s* |
| 6 | Stock ticker? (not in the doc) | n/a | n/a | correctly refused | 2.03 s |

- **Retrieval:** hit@1 5/5, MRR 1.00. **Answers:** 6/6 correct, including the refusal. **Citations:** 5/5 answers cite the gold chunk.
- \*Groq free-tier rate limit (HTTP 429). The client retried with backoff and the answer was still correct; normal latency is 2–3 s.
- **Precision/recall note:** the gold chunk is ranked first every time and always cited, so on this set retrieval recall is 5/5 and citation precision is 5/5. The caveat: the sample doc produces 12 chunks of about 300 tokens, so finding the right chunk is easy. A harder test would use several long documents with near-duplicate sections and score the answers with an LLM judge (e.g. Ragas faithfulness).

## Remarks (limits, trade-offs, next steps)

- **Free-tier limits.** A Cohere trial key allows about 1,000 calls/month and about 10 rerank calls/minute. Each question costs 2 Cohere calls (embed + rerank). Groq's free tier has a tokens-per-minute cap, so the eval pauses between questions. All clients retry `429` responses with backoff, and the UI shows a friendly "rate-limited" message.
- **Vector DB choice.** The plan was Qdrant Cloud (native MMR), but Qdrant paused new free-tier clusters, so the store is Supabase pgvector with MMR done in Python over 30 candidates. Only `rag/store.py` changed. Free Supabase projects pause after a week without traffic, so open the dashboard before a demo.
- **gpt-oss quirks.** The model sometimes cites as `【1】` or `【1†L3-L5】` and writes narrow no-break spaces (`9:30\u202fam`). The parser normalises the text with NFKC and accepts both bracket styles, and the prompt asks for plain `[n]`.
- **Throttling.** After a burst (e.g. the eval), the Cohere trial key slowed reranks to as much as 38 s instead of returning 429. The Next.js proxy timeout is raised to 120 s so slow answers still arrive instead of showing a bare 500.
- **Groq model choice.** Groq retired `llama-3.3-70b-versatile` in Aug 2026, so the default is `openai/gpt-oss-120b`. It can be overridden with `LLM_MODEL`.
- **Token counts are estimates** (`chars/4`) for chunk sizing. Billed token counts from the providers are used for the cost display. Costs are computed at list prices; on free tiers the real cost is $0.
- **Chunk size.** 300-token chunks suit handbook/FAQ-style text. Very long narrative documents may want larger chunks; change `CHUNK_TOKENS` in `rag/config.py`.
- **No auth / rate limiting of our own.** Sessions are anonymous UUIDs; they isolate data but are not a security boundary. Next: per-IP rate limiting (Upstash Redis), plus a TTL cleanup job for old sessions using `created_at`.
- **Uploads** are `.txt` / `.md`, read in the browser. Next: PDF/DOCX parsing server-side.
- **Next steps:** stream the answer over SSE; hybrid search (BM25 + dense) for exact terms like IDs; a larger eval set scored with Ragas faithfulness and answer-relevance; OpenTelemetry traces per stage.

## Credits

- No template was used. The API shapes follow the official docs of [Supabase](https://supabase.com/docs/guides/ai) / [pgvector](https://github.com/pgvector/pgvector), [Cohere](https://docs.cohere.com/) and [Groq](https://console.groq.com/docs) and Vercel's [FastAPI guide](https://vercel.com/docs/frameworks/backend/fastapi).
