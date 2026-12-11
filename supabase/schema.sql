-- Mini RAG schema for Supabase (Postgres + pgvector).
-- Run once: Supabase dashboard -> SQL Editor -> paste this file -> Run. Safe to re-run.

create extension if not exists vector;

create table if not exists public.chunks (
  id             uuid primary key,          -- uuid5(session:doc:position) -> re-ingest overwrites
  session_id     uuid        not null,      -- per-browser tenant
  doc_id         text        not null,      -- sha256(text)[:16]
  title          text        not null,
  source         text        not null,
  section        text        not null default '',
  position       int         not null,
  char_start     int         not null,
  token_estimate int         not null,
  text           text        not null,
  created_at     timestamptz not null default now(),
  embedding      vector(1024) not null      -- Cohere embed-v4.0, output_dimension=1024
);

create index if not exists chunks_session_idx on public.chunks (session_id);
create index if not exists chunks_embedding_idx on public.chunks using hnsw (embedding vector_cosine_ops);

-- RLS on with no policies: the public anon/publishable key can read nothing.
-- Only the server's secret key (which bypasses RLS) can touch this table.
alter table public.chunks enable row level security;

-- Top-k chunks for one session by cosine similarity. Embeddings are returned so the
-- API can run MMR (diversity re-ranking) over the candidates.
-- The session's rows are materialized first, so the search is EXACT within the session.
-- Ordering the whole table through the HNSW index would filter AFTER the approximate scan
-- (ef_search = 40 global candidates), silently dropping a session's chunks once other sessions fill the table.
-- ponytail: exact scan is fine for per-session sizes (a few hundred chunks); past ~10k per session,
-- switch back to the HNSW index with `set hnsw.iterative_scan = relaxed_order` (pgvector >= 0.8).
create or replace function public.match_chunks(query_embedding vector(1024), p_session_id uuid, match_count int)
returns table (
  id uuid, doc_id text, title text, source text, section text, "position" int,
  char_start int, token_estimate int, text text, similarity float, embedding real[]
)
language sql stable
set search_path = public, extensions
as $$
  with s as materialized (
    select * from public.chunks where session_id = p_session_id
  )
  select c.id, c.doc_id, c.title, c.source, c.section, c.position,
         c.char_start, c.token_estimate, c.text,
         1 - (c.embedding <=> query_embedding) as similarity,
         c.embedding::real[]
  from s c
  order by c.embedding <=> query_embedding
  limit match_count;
$$;

revoke execute on function public.match_chunks(vector, uuid, int) from public, anon, authenticated;
