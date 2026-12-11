# Progress
- Done: full app, Supabase pgvector store, eval (hit@1 5/5, 6/6 answers), pushed to github.com/Kanishkp19/minirag.
- Done: deployed on Vercel. Frontend https://minirag-two.vercel.app (project `minirag`, root web/, BACKEND_URL set). Backend https://minirag-api.vercel.app (project `minirag-api`, 4 provider keys). Live check: sample ingest, cited answer, refusal, clean console.
- Deploys: both projects auto-deploy on push to main (frontend Root Directory = web). For a manual CLI deploy, run `vercel deploy --prod` from the repo root for both.
- RESUME HERE: add the resume link in README (still TODO) → submit the MS Form with repo URL, live URL, resume link.
- Note: free Supabase projects pause after ~1 week idle; open the dashboard before reviewers look.
- 2026-12-11: "missing chunk #2" was a truncated paste (API got ~5k chars), not a pipeline bug. Hardened: chunks 800→300 tokens (5 chunks for the VektorOps doc, not 2), plain-text SECTION headings, auto title, chars echoed in UI, title+section in embed/rerank text, unicode-hyphen fold, exact per-session search in schema.sql (MUST re-run in Supabase SQL editor). Live eval: VektorOps 6/6, sample 6/6 (`python -m eval.run_eval eval/fixtures/vektorops.md eval/gold_vektorops.json "VektorOps Handbook"`).
