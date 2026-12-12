# Mini RAG

Paste text (or upload a PDF, DOCX, `.txt` or `.md` file), then ask questions about it. The answer streams in word by word with inline citations `[1] [2]`. Clicking a citation opens the source passage and highlights the sentence that most likely backs the claim.

**Live demo:** [minirag-two.vercel.app](https://minirag-two.vercel.app) (API: [minirag-api.vercel.app/api/health](https://minirag-api.vercel.app/api/health)) · **Resume:** [Google Drive](https://drive.google.com/file/d/1hmFwuuWYRK9vlH2dY4ri8TpbG8HOQgkN/view?usp=sharing) · **Author:** Kanishk Pandey

Pipeline: **chunk → Cohere embed → Supabase pgvector (+ MMR) → Cohere rerank → Groq LLM → citations**, with a FastAPI backend and a Next.js 16 frontend (TypeScript + Tailwind v4), both on Vercel.

## Architecture

```mermaid
flowchart LR
    subgraph Web["Next.js on Vercel (web/)"]
        UI[Paste / upload · Ask · Streamed answer + sources + timings]
        PX["rewrite /api/* → BACKEND_URL"]
        UI --> PX
    end
    subgraph API["FastAPI on Vercel (Python 3.12)"]
        EXT["/api/extract<br/>PDF · DOCX → text"]
        ING["/api/ingest"] --> CH[Chunker<br/>300 tok, 50 overlap]
        Q["/api/query/stream"] --> RET[Retrieve<br/>MMR top-12<br/>+ optional BM25]
        RET --> RR[Rerank top-5]
        RR --> GATE{best score<br/>≥ 0.10?}
        GATE -- no --> NA[No-answer]
        GATE -- yes --> LLM[Grounded prompt<br/>streamed + citation parser]
    end
    PX -->|session_id| ING & Q & EXT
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
| `rag/extract.py` | PDF (pypdf) and DOCX (stdlib zip + XML) to text, with readable errors |
| `rag/chunking.py` | Structure-aware chunker (headings → paragraphs → sentences) |
| `rag/keyword.py` | BM25 keyword search used by the optional hybrid mode |
| `rag/providers.py` | Cohere embed + rerank, Groq chat and streaming chat (plain REST via `httpx`) |
| `rag/store.py` | Supabase REST: idempotent upsert, cosine search + MMR, session delete |
| `supabase/schema.sql` | Table, HNSW index, RLS, `match_chunks` search function |
| `rag/answer.py` | Grounded prompt, `NO_ANSWER` sentinel, citation parsing |
| `rag/pipeline.py` | `ingest()` / `ask()` / `ask_stream()` with per-stage timings, token usage and cost estimate |
| `rag/http.py` | Shared async client; retries 429/5xx with backoff, honouring `Retry-After` |
| `web/` | Next.js app: `components/RagApp.tsx` (session + state), `Library.tsx` (paste/upload/index), `AskPanel.tsx` + `Answer.tsx` (question, streamed cited answer, source-match badge, timings, sources with the supporting sentence highlighted); `lib/highlight.ts` (sentence matching, confidence label); `public/sample.md` |
| `eval/` | 41-question gold set over 4 documents, eval script with LLM judge, document generator, candidate-recall probe |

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
| Hybrid (optional, `HYBRID_SEARCH=1`) | BM25 over the session's chunks adds up to 5 keyword matches the vector search missed; the reranker orders the union. **Off by default**: it made no measurable difference on our eval (see Evaluation) |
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
| `POST` | `/api/extract?filename=x.pdf` | raw file bytes (≤ 4 MB) | `text, chars, truncated` (PDF, DOCX, TXT, MD) |
| `POST` | `/api/query` | `{session_id, query}` | `answer, no_answer, citations, sources[], retrieved, timings_ms, usage, model` |
| `POST` | `/api/query/stream` | same | newline-delimited JSON events: `sources`, `token`…, `done` (same payload as `/api/query`) or `error` |
| `DELETE` | `/api/session/{session_id}` | none | clears that session's vectors |
| `GET` | `/api/health` | none | `{status: ok}` |

Errors come back as `{"error": "..."}`: `422` for invalid input, `413` for oversized uploads, `502` when a provider fails, `503` when a provider rate-limits. On the stream endpoint a failure after the first byte arrives as an `error` event instead.

## Evaluation

The gold set ([`eval/gold_multi.json`](eval/gold_multi.json)) has **41 questions over 4 documents indexed together in one session**: two handbooks, a policy pack full of identifiers (`HR-204`, `EX-7731`, `Form 27-B`), and a generated catalogue of 300 near-identical policy sections ([`eval/make_catalog.py`](eval/make_catalog.py)). All documents are fictional.

| Category | Questions | What it tests |
|---|---|---|
| semantic | 12 | plain questions about handbook facts |
| exact | 8 | identifiers and rare terms (`EX-7731`, `Form 27-B`, a hotline extension) |
| exact-hard | 10 | one section out of ~300 near-duplicates, asked by id (`FIN-129`) |
| cross-doc | 6 | same topic in two companies' documents (leave days, learning budget) |
| unanswerable | 5 | facts that are in no document; the right answer is a refusal |

```bash
.venv/bin/python -m eval.run_eval                     # retrieval + answers + faithfulness judge
.venv/bin/python -m eval.run_eval --retrieval-only    # embeddings + rerank only, no LLM calls
HYBRID_SEARCH=1 .venv/bin/python -m eval.run_eval --retrieval-only   # same, with BM25 candidates
.venv/bin/python -m eval.run_eval --rejudge eval/results/full.json   # re-grade stored answers
```

Metrics: **hit@k / MRR** (rank of the gold chunk, in the right document, after reranking), **answer correct** (every expected fact appears), **cites gold** (the answer cites the gold chunk), **faithful** (a second model, `openai/gpt-oss-20b`, checks that every claim is supported by the sources), and **refusals correct**.

Results (live run, 12 Dec 2026: Supabase pgvector, Cohere `embed-v4.0` + `rerank-v3.5`, Groq `openai/gpt-oss-120b`; raw numbers in [`eval/results/`](eval/results)):

| Metric | Result |
|---|---|
| Retrieval, 36 answerable questions | hit@1 36/36, hit@5 36/36, MRR 1.00 |
| Answers correct | 36/36 |
| Answers citing the gold chunk | 36/36 |
| Refusals on unanswerable questions | 5/5 |
| Faithful (LLM judge) | 35/36 |
| Median / max latency | 4.2 s / 6.6 s |

- **Faithfulness caveat.** The one miss is an artefact of the offline re-grade: the answer cited two sources, but the re-grade only supplied the gold chunk as `[1]`, so the judge flagged the citation to `[2]`. The first judge run scored 30/36 because the judge could not see which document a chunk came from (title and section were missing from its prompt). Fixing the prompt and switching to a different judge model resolved all six. Both are good reminders that LLM judges are noisy and need spot-checking.
- **Hybrid search made no measurable difference.** Dense-only and hybrid (BM25 candidates added before the reranker) both scored hit@1 36/36. A separate probe ([`eval/candidate_recall.py`](eval/candidate_recall.py)) asked 30 queries about the 300-section catalogue, including bare identifiers like `FIN-129`: the gold chunk was already among the vector search's candidates in 30/30 cases, with or without BM25. Cohere `embed-v4.0` plus MMR copes well with identifiers at this scale, so hybrid ships **off by default** (`HYBRID_SEARCH=1` to enable) rather than adding a Supabase scan to every question. It is worth revisiting with much larger corpora or noisier identifiers.
- **The set is still easy for this stack.** Everything scored full marks, so it is a regression test rather than a discriminating benchmark. A harder test needs real documents, paraphrased questions and a stronger judge than the generator.
- **Rate limits shaped the eval.** The Groq free tier caps `gpt-oss-120b` at 200k tokens per day; three full runs exhausted it, which is why the judge runs on a separate model and `--rejudge` exists.

## Remarks (limits, trade-offs, next steps)

- **Free-tier limits.** A Cohere trial key allows about 1,000 calls/month and about 10 rerank calls/minute. Each question costs 2 Cohere calls (embed + rerank). Groq's free tier has a tokens-per-minute cap, so the eval pauses between questions. All clients retry `429` responses with backoff, and the UI shows a friendly "rate-limited" message.
- **Vector DB choice.** The plan was Qdrant Cloud (native MMR), but Qdrant paused new free-tier clusters, so the store is Supabase pgvector with MMR done in Python over 30 candidates. Only `rag/store.py` changed. Free Supabase projects pause after a week without traffic, so open the dashboard before a demo.
- **gpt-oss quirks.** The model sometimes cites as `【1】` or `【1†L3-L5】` and writes narrow no-break spaces (`9:30\u202fam`). The parser normalises the text with NFKC and accepts both bracket styles, and the prompt asks for plain `[n]`.
- **Throttling.** After a burst (e.g. the eval), the Cohere trial key slowed reranks to as much as 38 s instead of returning 429. The Next.js proxy timeout is raised to 120 s so slow answers still arrive instead of showing a bare 500.
- **Groq model choice.** Groq retired `llama-3.3-70b-versatile` in Aug 2026, so the default is `openai/gpt-oss-120b`. It can be overridden with `LLM_MODEL`.
- **Token counts are estimates** (`chars/4`) for chunk sizing. Billed token counts from the providers are used for the cost display. Costs are computed at list prices; on free tiers the real cost is $0.
- **Chunk size.** 300-token chunks suit handbook/FAQ-style text. Very long narrative documents may want larger chunks; change `CHUNK_TOKENS` in `rag/config.py`.
- **No auth / rate limiting of our own.** Sessions are anonymous UUIDs; they isolate data but are not a security boundary. Next: per-IP rate limiting (Upstash Redis), plus a TTL cleanup job for old sessions using `created_at`.
- **Uploads.** PDF and DOCX are parsed server-side (≤ 4 MB, Vercel's request cap). Scanned PDFs have no text layer and are rejected with a clear message; OCR is not included.
- **Streaming.** Answers stream as NDJSON. The first tokens are held back until the reply is clearly not the `NO_ANSWER` sentinel, and the final `done` event replaces the streamed text with the cleaned answer (odd citation styles normalised). The streamed Groq call is not retried: a retry after partial output would duplicate text.
- **Highlighted sentence and source-match badge.** Both are computed in the browser. The sentence is the one with the most word overlap with the claim, so it is a best guess. The badge (High ≥ 0.60, Medium ≥ 0.30 top rerank score) says how well the sources match, not that the answer is correct; thresholds come from the eval (every answerable question scored ≥ 0.65, unanswerable ones ≤ 0.36).
- **Next steps:** follow-up questions (query rewriting with chat history); per-IP rate limiting; OCR for scanned PDFs; a harder eval (real documents, paraphrased questions, a stronger judge model than the generator); OpenTelemetry traces per stage.

## Credits

- No template was used. The API shapes follow the official docs of [Supabase](https://supabase.com/docs/guides/ai) / [pgvector](https://github.com/pgvector/pgvector), [Cohere](https://docs.cohere.com/) and [Groq](https://console.groq.com/docs) and Vercel's [FastAPI guide](https://vercel.com/docs/frameworks/backend/fastapi).
