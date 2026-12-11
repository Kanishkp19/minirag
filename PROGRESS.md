# Progress
- Done earlier: full app, Supabase pgvector store, deployed on Vercel (frontend https://minirag-two.vercel.app, backend https://minirag-api.vercel.app), pushed to github.com/Kanishkp19/minirag.
- 2026-12-12, branch `improvements` (NOT merged to main yet; main auto-deploys): PDF/DOCX upload (`/api/extract`), streamed answers (`/api/query/stream`), 41-question multi-doc eval + judge, opt-in BM25 hybrid search (`HYBRID_SEARCH=1`, off: no measured gain), highlighted supporting sentence, source-match badge. Stale PLAN.md removed. 43 Python tests + 4 web tests pass; checked locally through the Next proxy.
- RESUME HERE: (1) add the resume link in README (line 5, still TODO); (2) open a PR / merge `improvements`, then check the Vercel preview: streaming through the proxy, PDF upload (4 MB cap); (3) submit the MS Form with repo URL, live URL, resume link.
- No schema change was needed, so nothing to re-run in Supabase for this branch. (The 2026-12-11 `schema.sql` change must still be applied if it wasn't.)
- Groq free tier: 200k tokens/day on gpt-oss-120b. Avoid full evals back to back; use `--retrieval-only` or `--rejudge`.
- Free Supabase projects pause after ~1 week idle; open the dashboard before reviewers look.
