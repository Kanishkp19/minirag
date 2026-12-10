# Progress
- Done: chunker, Cohere/Groq/Qdrant clients, pipeline, FastAPI routes, sample doc, eval harness, README. 14 unit tests pass.
- Done: frontend rebuilt in Next.js 16 (`web/`), proxying /api/* to FastAPI via rewrites. Verified in browser (light/dark, desktop/mobile, citation jump) with a stubbed API; real backend reached through the proxy.
- RESUME HERE: user adds keys to .env → run backend (:8000) + `cd web && npm run dev` → `python -m eval.run_eval` → paste results into README → push to GitHub (public) → deploy 2 Vercel projects (root `.` + root `web` with BACKEND_URL) → fill live URL + resume link → submit form.
- Open: confirm Groq model id via GET https://api.groq.com/openai/v1/models; tune MIN_RELEVANCE after seeing real rerank scores.
