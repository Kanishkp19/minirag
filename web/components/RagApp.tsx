"use client";

import { useCallback, useEffect, useState } from "react";
import { api, askStream, type AskResult, type Doc, type IngestResult } from "@/lib/api";
import Library from "./Library";
import AskPanel from "./AskPanel";

const SESSION_KEY = "mini-rag-session";
const DOCS_KEY = "mini-rag-docs";
const REPO_URL = "https://github.com/Kanishkp19/minirag";

export type ResultState = { data: AskResult; clientMs: number; streaming: boolean; id: number };

const EMPTY_USAGE = { embed_tokens: 0, rerank_searches: 0, llm_input_tokens: 0, llm_output_tokens: 0, est_cost_usd: 0 };

export type IngestInput = { text: string; title: string; source: string };

function readDocs(): Doc[] {
  try {
    return JSON.parse(localStorage.getItem(DOCS_KEY) ?? "[]") as Doc[];
  } catch {
    return [];
  }
}

/** Owns the per-browser session, the indexed-doc list, and the last answer. */
export default function RagApp() {
  const [sessionId, setSessionId] = useState("");
  const [docs, setDocs] = useState<Doc[]>([]);
  const [result, setResult] = useState<ResultState | null>(null);

  useEffect(() => {
    const id = localStorage.getItem(SESSION_KEY) ?? crypto.randomUUID();
    localStorage.setItem(SESSION_KEY, id);
    setSessionId(id);
    setDocs(readDocs());
  }, []);

  const saveDocs = (next: Doc[]) => {
    localStorage.setItem(DOCS_KEY, JSON.stringify(next));
    setDocs(next);
  };

  const ingest = useCallback(
    async ({ text, title, source }: IngestInput) => {
      const r = await api<IngestResult>("/api/ingest", "POST", { session_id: sessionId, text, title, source });
      saveDocs([...readDocs().filter((d) => d.id !== r.doc_id), { id: r.doc_id, title: r.title, chunks: r.chunks }]);
      return r;
    },
    [sessionId],
  );

  const clear = useCallback(async () => {
    await api(`/api/session/${sessionId}`, "DELETE");
    saveDocs([]);
    setResult(null);
  }, [sessionId]);

  const ask = useCallback(
    async (query: string) => {
      const t0 = performance.now();
      const id = Date.now();
      setResult(null);
      await askStream(sessionId, query, (e) => {
        const clientMs = performance.now() - t0;
        if (e.type === "sources") {
          const data: AskResult = {
            answer: "", no_answer: false, citations: [], sources: e.sources, retrieved: e.retrieved,
            timings_ms: {}, usage: EMPTY_USAGE, model: "",
          };
          setResult({ data, clientMs, streaming: true, id });
        } else if (e.type === "token") {
          setResult((r) => (r ? { ...r, data: { ...r.data, answer: r.data.answer + e.text } } : r));
        } else {
          setResult({ data: e.result, clientMs, streaming: false, id });
        }
      });
    },
    [sessionId],
  );

  return (
    <div className="flex min-h-full flex-1 flex-col">
      <header className="sticky top-0 z-10 border-b border-line bg-canvas/80 backdrop-blur-md">
        <div className="mx-auto flex h-14 max-w-[1240px] items-center gap-4 px-5 sm:px-8">
          <div className="flex items-center gap-2.5">
            <span className="grid h-7 w-7 place-items-center rounded-[7px] bg-ink font-mono text-[11px] font-semibold text-canvas">
              [1]
            </span>
            <span className="text-[15px] font-semibold tracking-[-0.01em]">Mini RAG</span>
          </div>
          <nav aria-label="Pipeline" className="ml-4 hidden items-center gap-1.5 font-mono text-[11px] text-ink-3 md:flex">
            {["chunk", "embed", "mmr", "rerank", "answer"].map((s, i) => (
              <span key={s} className="flex items-center gap-1.5">
                {i > 0 && <span aria-hidden>→</span>}
                <span>{s}</span>
              </span>
            ))}
          </nav>
          <div className="ml-auto flex items-center gap-3">
            {sessionId && (
              <span
                className="hidden rounded-full border border-line px-2.5 py-1 font-mono text-[11px] text-ink-3 sm:inline"
                title="Your documents are private to this browser session"
              >
                session {sessionId.slice(0, 8)}
              </span>
            )}
            <a
              href={REPO_URL}
              target="_blank"
              rel="noopener"
              aria-label="Source on GitHub"
              className="grid h-8 w-8 place-items-center rounded-lg text-ink-2 transition-colors duration-150 hover:bg-sunken hover:text-ink"
            >
              <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor" aria-hidden>
                <path d="M12 .5a11.5 11.5 0 0 0-3.64 22.41c.58.1.79-.25.79-.56v-2c-3.2.7-3.88-1.37-3.88-1.37-.52-1.33-1.28-1.69-1.28-1.69-1.04-.71.08-.7.08-.7 1.15.08 1.76 1.19 1.76 1.19 1.03 1.76 2.69 1.25 3.35.96.1-.75.4-1.25.73-1.54-2.55-.29-5.24-1.28-5.24-5.68 0-1.26.45-2.28 1.19-3.09-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.17 1.18a11 11 0 0 1 5.77 0c2.2-1.49 3.17-1.18 3.17-1.18.63 1.59.23 2.76.11 3.05.74.81 1.19 1.83 1.19 3.09 0 4.41-2.69 5.39-5.26 5.67.41.36.78 1.06.78 2.14v3.17c0 .31.21.67.8.56A11.5 11.5 0 0 0 12 .5Z" />
              </svg>
            </a>
          </div>
        </div>
      </header>

      <main className="mx-auto grid w-full max-w-[1240px] flex-1 gap-8 px-5 py-8 sm:px-8 lg:grid-cols-[380px_minmax(0,1fr)] lg:gap-12 lg:py-12">
        <Library docs={docs} ready={!!sessionId} onIngest={ingest} onClear={clear} />
        <AskPanel hasDocs={docs.length > 0} ready={!!sessionId} result={result} onAsk={ask} />
      </main>
    </div>
  );
}
