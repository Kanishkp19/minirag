# Progress
- Done: full app (FastAPI + Next.js in web/), Supabase pgvector store, eval. 19 unit tests pass.
- Done: live verification 10 Dec 2026: smoke test passes; eval hit@1 5/5, MRR 1.00, 6/6 answers, 5/5 cite gold; browser test OK (2.7 s round trip, citations open full passage, clean console).
- RESUME HERE: push to a public GitHub repo → deploy 2 Vercel projects (root `.` with SUPABASE_URL, SUPABASE_SECRET_KEY, COHERE_API_KEY, GROQ_API_KEY; root `web` with BACKEND_URL) → check the live site → fill live URL + resume link in README → submit form.
- Open: MIN_RELEVANCE 0.10 is fine so far (refusal case handled); confirm Vercel's external-rewrite timeout is enough for slow (throttled) answers.
