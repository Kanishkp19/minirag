# Progress
- Done: chunker, Cohere/Groq clients, pipeline, FastAPI routes, Next.js frontend (web/), sample doc, eval harness, README. 18 unit tests pass.
- Done: vector store switched Qdrant -> Supabase pgvector (Qdrant paused free clusters). Schema in supabase/schema.sql; MMR in Python (store.mmr_select). `.env` created from .env.example (empty values).
- RESUME HERE: user fills .env (SUPABASE_URL, SUPABASE_SECRET_KEY, COHERE_API_KEY, GROQ_API_KEY) and runs supabase/schema.sql → `.venv/bin/python -m eval.smoke` → `.venv/bin/python -m eval.run_eval` → paste results into README → push to GitHub (public) → deploy 2 Vercel projects (root `.` + root `web` with BACKEND_URL) → fill live URL + resume link → submit form.
- Open: tune MIN_RELEVANCE after seeing real rerank scores.
