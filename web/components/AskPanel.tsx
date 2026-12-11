"use client";

import { useState, type FormEvent } from "react";
import { ArrowUp, LoaderCircle } from "lucide-react";
import { MIN_QUERY_CHARS } from "@/lib/api";
import type { ResultState } from "./RagApp";
import Answer from "./Answer";

const SUGGESTIONS = [
  "How many days of annual leave do I get?",
  "What is the yearly learning budget?",
  "What's the company stock ticker?",
];

const STEPS = [
  ["Add text", "Paste or upload. It's split into ~300-token chunks and stored in Supabase pgvector."],
  ["Ask", "The closest chunks are fetched with MMR, then a reranker picks the best five."],
  ["Check", "Every claim carries a [n] citation. Click one to see the exact passage."],
] as const;

type Props = {
  hasDocs: boolean;
  ready: boolean;
  result: ResultState | null;
  onAsk: (query: string) => Promise<void>;
};

/** Right column: the question box is the hero; the answer renders beneath it. */
export default function AskPanel({ hasDocs, ready, result, onAsk }: Props) {
  const [query, setQuery] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function ask(q: string) {
    if (q.trim().length < MIN_QUERY_CHARS) return setError("Type a question (3+ characters).");
    setQuery(q);
    setError("");
    setBusy(true);
    try {
      await onAsk(q.trim());
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const submit = (e: FormEvent) => {
    e.preventDefault();
    void ask(query);
  };

  return (
    <section aria-labelledby="ask-h" className="order-first min-w-0 lg:order-none">
      <h1 id="ask-h" className="max-w-[18ch] text-[clamp(2rem,4.2vw,3.25rem)] font-semibold leading-[1.04] tracking-[-0.035em]">
        Ask your documents. <span className="text-ink-3">Get answers with receipts.</span>
      </h1>

      <form onSubmit={submit} className="group mt-8 flex items-center gap-2 rounded-2xl border border-line-strong bg-surface p-2 pl-5 shadow-card transition-[border-color,box-shadow] duration-200 focus-within:border-accent focus-within:ring-4 focus-within:ring-accent-soft">
        <label htmlFor="query" className="sr-only">Question</label>
        <input
          id="query"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          maxLength={1000}
          autoComplete="off"
          placeholder={hasDocs ? "Ask a question about your library…" : "Index some text first, then ask…"}
          className="min-w-0 flex-1 bg-transparent py-2 text-[16px] placeholder:text-ink-3 focus:outline-none"
        />
        <button
          type="submit"
          disabled={!ready || busy}
          aria-label="Ask"
          className="grid h-10 w-10 shrink-0 place-items-center rounded-xl bg-accent text-accent-ink transition-[opacity,transform] duration-150 ease-out-quart hover:opacity-90 active:scale-95 disabled:opacity-40"
        >
          {busy ? <LoaderCircle size={18} className="animate-spin" /> : <ArrowUp size={18} />}
        </button>
      </form>

      {hasDocs && !result && !busy && (
        <div className="mt-4 flex flex-wrap gap-2">
          {SUGGESTIONS.map((s) => (
            <button
              key={s}
              onClick={() => void ask(s)}
              className="rounded-full border border-line px-3 py-1.5 text-[13px] text-ink-2 transition-colors duration-150 hover:border-line-strong hover:bg-surface hover:text-ink"
            >
              {s}
            </button>
          ))}
        </div>
      )}

      {error && (
        <p role="alert" className="mt-4 text-[14px] text-bad">
          {error}
        </p>
      )}

      <div className="mt-10">
        {busy && !result ? (
          <Loading />
        ) : result ? (
          <Answer key={result.id} data={result.data} clientMs={result.clientMs} streaming={result.streaming} />
        ) : (
          <ol className="grid gap-px overflow-hidden rounded-2xl border border-line bg-line sm:grid-cols-3">
            {STEPS.map(([t, d], i) => (
              <li key={t} className="bg-canvas p-5">
                <span className="font-mono text-[11px] text-ink-3">0{i + 1}</span>
                <h3 className="mt-3 text-[15px] font-medium">{t}</h3>
                <p className="mt-1.5 text-[13.5px] leading-relaxed text-ink-2">{d}</p>
              </li>
            ))}
          </ol>
        )}
      </div>
    </section>
  );
}

function Loading() {
  return (
    <div aria-label="Retrieving, reranking and answering" className="space-y-3">
      <p className="font-mono text-[12px] text-ink-3">retrieve → rerank → answer…</p>
      <div className="skeleton h-5 w-[92%] rounded" />
      <div className="skeleton h-5 w-[78%] rounded" />
      <div className="skeleton h-5 w-[55%] rounded" />
    </div>
  );
}
