"use client";

import { Fragment, useRef, useState } from "react";
import { SearchX } from "lucide-react";
import { fmtMs, fmtUsd, type AskResult, type Source } from "@/lib/api";

const STAGES = ["embed", "retrieve", "rerank", "llm"] as const;
const STAGE_LABEL: Record<(typeof STAGES)[number], string> = {
  embed: "embed",
  retrieve: "retrieve",
  rerank: "rerank",
  llm: "generate",
};
const FLASH_MS = 1200;

type Props = { data: AskResult; clientMs: number; streaming?: boolean };

/** Answer text with live citation chips, a timing breakdown, and the source passages. */
export default function Answer({ data, clientMs, streaming = false }: Props) {
  const list = useRef<HTMLOListElement>(null);
  const [open, setOpen] = useState<Set<number>>(new Set());
  const toggle = (n: number, force?: boolean) =>
    setOpen((prev) => {
      const next = new Set(prev);
      if (force ?? !next.has(n)) next.add(n);
      else next.delete(n);
      return next;
    });

  function jump(n: number) {
    toggle(n, true); // show the whole passage so the cited sentence is visible
    const el = list.current?.querySelector<HTMLElement>(`[data-n="${n}"]`);
    if (!el) return;
    el.scrollIntoView({ behavior: "smooth", block: "center" });
    el.classList.remove("flash");
    void el.offsetWidth; // restart the animation on repeated clicks
    el.classList.add("flash");
    setTimeout(() => el.classList.remove("flash"), FLASH_MS);
  }

  return (
    <article className="rise">
      {data.no_answer ? (
        <div className="flex gap-3 rounded-2xl border border-line bg-surface p-5">
          <SearchX size={18} className="mt-0.5 shrink-0 text-ink-3" />
          <p className="text-[16px] leading-relaxed text-ink-2">{data.answer}</p>
        </div>
      ) : (
        <p className="max-w-[68ch] whitespace-pre-line text-[18px] leading-[1.7] tracking-[-0.005em]">
          {data.answer.split(/(\[\d+\]|\*\*[^*]+\*\*)/).map((part, i) => {
            const m = /^\[(\d+)\]$/.exec(part);
            if (!m) {
              const bold = /^\*\*([^*]+)\*\*$/.exec(part);
              return bold ? <strong key={i} className="font-semibold">{bold[1]}</strong> : <Fragment key={i}>{part}</Fragment>;
            }
            const n = Number(m[1]);
            return (
              <button
                key={i}
                onClick={() => jump(n)}
                aria-label={`Show source ${n}`}
                className="mx-[1px] inline-grid h-[1.35em] min-w-[1.35em] -translate-y-[0.12em] place-items-center rounded-[5px] bg-accent-soft px-1 align-middle font-mono text-[0.62em] font-semibold text-accent transition-colors duration-150 hover:bg-accent hover:text-accent-ink"
              >
                {n}
              </button>
            );
          })}
          {streaming && <span aria-hidden className="ml-0.5 inline-block h-[1.1em] w-[2px] translate-y-[0.2em] animate-pulse bg-ink-3" />}
        </p>
      )}

      {!streaming && <Timing data={data} clientMs={clientMs} />}

      {data.sources.length > 0 && (
        <section aria-labelledby="src-h" className="mt-10">
          <h2 id="src-h" className="mb-3 text-[13px] font-medium uppercase tracking-[0.08em] text-ink-3">
            Sources <span className="font-mono normal-case tracking-normal">· {data.retrieved} retrieved → {data.sources.length} reranked</span>
          </h2>
          <ol ref={list} className="space-y-3">
            {data.sources.map((s) => (
              <SourceCard key={s.n} s={s} open={open.has(s.n)} onToggle={() => toggle(s.n)} streaming={streaming} />
            ))}
          </ol>
        </section>
      )}
    </article>
  );
}

function Timing({ data, clientMs }: Props) {
  const t = data.timings_ms;
  const present = STAGES.filter((k) => k in t);
  const total = present.reduce((sum, k) => sum + t[k], 0) || 1;
  const u = data.usage;
  const stats: [string, string][] = [
    ["round trip", fmtMs(clientMs)],
    ["tokens", `${u.embed_tokens + u.llm_input_tokens + u.llm_output_tokens}`],
    ["llm in / out", `${u.llm_input_tokens} / ${u.llm_output_tokens}`],
    ["est. cost", fmtUsd(u.est_cost_usd)],
  ];

  return (
    <div className="mt-8 rounded-2xl border border-line p-4">
      <div className="flex h-1.5 gap-0.5 overflow-hidden rounded-full" aria-hidden>
        {present.map((k, i) => (
          <div key={k} style={{ flexGrow: t[k], background: `var(--stage-${i + 1})` }} className="min-w-1" />
        ))}
      </div>
      <ul className="mt-3 flex flex-wrap gap-x-5 gap-y-1 font-mono text-[11.5px] text-ink-2">
        {present.map((k, i) => (
          <li key={k} className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-[2px]" style={{ background: `var(--stage-${i + 1})` }} />
            {STAGE_LABEL[k]} <span className="tabular-nums text-ink-3">{fmtMs(t[k])}</span>
            <span className="sr-only">({Math.round((t[k] / total) * 100)}%)</span>
          </li>
        ))}
      </ul>
      <dl className="mt-4 grid grid-cols-2 gap-px overflow-hidden rounded-xl border border-line bg-line sm:grid-cols-4">
        {stats.map(([k, v]) => (
          <div key={k} className="bg-canvas px-3 py-2.5">
            <dt className="text-[11px] text-ink-3">{k}</dt>
            <dd className="mt-0.5 font-mono text-[14px] tabular-nums">{v}</dd>
          </div>
        ))}
      </dl>
      <p className="mt-3 font-mono text-[11px] text-ink-3">
        {data.model} · cost at list prices; free tiers used
      </p>
    </div>
  );
}

function SourceCard({ s, open, onToggle, streaming }: { s: Source; open: boolean; onToggle: () => void; streaming: boolean }) {
  return (
    <li
      data-n={s.n}
      className={`rounded-xl border bg-surface p-4 transition-colors ${s.cited || streaming ? "border-line-strong" : "border-line opacity-80"}`}
    >
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-[13px]">
        <span
          className={`grid h-5 min-w-5 place-items-center rounded-[5px] px-1 font-mono text-[11px] font-semibold ${
            s.cited ? "bg-accent text-accent-ink" : "bg-sunken text-ink-2"
          }`}
        >
          {s.n}
        </span>
        <span className="font-medium">{s.title}</span>
        {s.section && <span className="truncate text-ink-3">{s.section}</span>}
        <span className="ml-auto flex items-center gap-2 font-mono text-[11px] tabular-nums text-ink-3" title="Cohere rerank relevance · cosine similarity">
          <span className="h-1 w-12 overflow-hidden rounded-full bg-sunken">
            <span className="block h-full rounded-full bg-accent" style={{ width: `${Math.round(s.rerank_score * 100)}%` }} />
          </span>
          {s.rerank_score.toFixed(2)} · cos {s.vector_score.toFixed(2)}
        </span>
      </div>
      <p className={`mt-2.5 whitespace-pre-line text-[13.5px] leading-relaxed text-ink-2 ${open ? "" : "line-clamp-4"}`}>{s.text}</p>
      <div className="mt-2 flex items-center gap-3 font-mono text-[11px] text-ink-3">
        <span>chunk #{s.position}</span>
        <button
          onClick={onToggle}
          aria-expanded={open}
          className="rounded px-1 text-accent transition-opacity duration-150 hover:opacity-80"
        >
          {open ? "Collapse" : "Show full passage"}
        </button>
      </div>
    </li>
  );
}
