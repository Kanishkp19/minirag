"use client";

import { useState, type ChangeEvent } from "react";
import { BookOpen, FileText, LoaderCircle, Trash, Upload } from "lucide-react";
import { extractFile, fmtMs, fmtUsd, MAX_TEXT_CHARS, type Doc, type IngestResult } from "@/lib/api";
import type { IngestInput } from "./RagApp";

const SAMPLE_TITLE = "Northwind Robotics Handbook";
const MAX_FILE_BYTES = 4_000_000; // matches the backend (Vercel's request body cap is 4.5 MB)
const BINARY_EXT = /\.(pdf|docx)$/i;

type Status = { kind: "idle" | "busy" | "ok" | "error"; msg: string };

type Props = {
  docs: Doc[];
  ready: boolean;
  onIngest: (input: IngestInput) => Promise<IngestResult>;
  onClear: () => Promise<void>;
};

/** Left column: what's indexed, plus the paste/upload composer. */
export default function Library({ docs, ready, onIngest, onClear }: Props) {
  const [title, setTitle] = useState("");
  const [text, setText] = useState("");
  const [source, setSource] = useState("pasted");
  const [status, setStatus] = useState<Status>({ kind: "idle", msg: "" });
  const busy = status.kind === "busy";
  const tooLong = text.length > MAX_TEXT_CHARS;

  async function run(input: IngestInput) {
    setStatus({ kind: "busy", msg: "Chunking, embedding, upserting…" });
    const t0 = performance.now();
    try {
      const r = await onIngest(input);
      setStatus({
        kind: "ok",
        msg: `"${r.title}" · ${r.chars.toLocaleString()} chars → ${r.chunks} chunk${r.chunks === 1 ? "" : "s"} in ${fmtMs(performance.now() - t0)} · ${r.usage.embed_tokens.toLocaleString()} tokens · ≈${fmtUsd(r.usage.est_cost_usd)}`,
      });
      setText("");
      setTitle("");
    } catch (e) {
      setStatus({ kind: "error", msg: e instanceof Error ? e.message : String(e) });
    }
  }

  function submit() {
    const body = text.trim();
    if (!body) return setStatus({ kind: "error", msg: "Paste or upload some text first." });
    if (tooLong) return setStatus({ kind: "error", msg: "Text is over 200,000 characters." });
    void run({ text: body, title: title.trim(), source }); // blank title: server uses the text's first line
  }

  async function loadSample() {
    try {
      const res = await fetch("/sample.md");
      if (!res.ok) throw new Error("Could not load the sample document.");
      await run({ text: await res.text(), title: SAMPLE_TITLE, source: "sample.md" });
    } catch (e) {
      setStatus({ kind: "error", msg: e instanceof Error ? e.message : String(e) });
    }
  }

  async function onFile(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    if (file.size > MAX_FILE_BYTES) return setStatus({ kind: "error", msg: "File is over 4 MB." });
    setStatus({ kind: "busy", msg: `Reading ${file.name}…` });
    try {
      const r = BINARY_EXT.test(file.name) ? await extractFile(file) : null;
      setText(r ? r.text : await file.text());
      if (r?.truncated) setStatus({ kind: "error", msg: `${file.name} has ${r.chars.toLocaleString()} chars; only the first ${MAX_TEXT_CHARS.toLocaleString()} are kept.` });
    } catch (err) {
      return setStatus({ kind: "error", msg: err instanceof Error ? err.message : String(err) });
    }
    setTitle(file.name.replace(/\.[^.]+$/, ""));
    setSource(file.name);
    setStatus((prev) => (prev.kind === "error" ? prev : { kind: "idle", msg: `Loaded ${file.name}. Review it, then index.` }));
  }

  async function clear() {
    if (!confirm("Remove every document you indexed in this session?")) return;
    try {
      await onClear();
      setStatus({ kind: "ok", msg: "Cleared." });
    } catch (e) {
      setStatus({ kind: "error", msg: e instanceof Error ? e.message : String(e) });
    }
  }

  return (
    <aside className="flex flex-col gap-6 lg:sticky lg:top-[88px] lg:self-start">
      <section aria-labelledby="lib-h">
        <div className="mb-3 flex items-baseline justify-between">
          <h2 id="lib-h" className="text-[13px] font-medium uppercase tracking-[0.08em] text-ink-3">
            Library
          </h2>
          {docs.length > 0 && (
            <button
              onClick={clear}
              className="flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[12px] text-ink-3 transition-colors duration-150 hover:text-bad"
            >
              <Trash size={12} /> Clear
            </button>
          )}
        </div>
        {docs.length === 0 ? (
          <div className="rounded-xl border border-dashed border-line-strong px-4 py-5 text-[13.5px] leading-relaxed text-ink-2">
            Nothing indexed yet. Paste text below, or{" "}
            <button
              onClick={loadSample}
              disabled={!ready || busy}
              className="font-medium text-accent underline decoration-accent/30 underline-offset-[3px] transition-colors hover:decoration-accent disabled:opacity-50"
            >
              load the sample handbook
            </button>{" "}
            to try it in one click.
          </div>
        ) : (
          <ul className="divide-y divide-line overflow-hidden rounded-xl border border-line bg-surface">
            {docs.map((d) => (
              <li key={d.id} className="rise flex items-center gap-3 px-4 py-3">
                <FileText size={15} className="shrink-0 text-ink-3" />
                <span className="min-w-0 flex-1 truncate text-[14px]">{d.title}</span>
                <span className="font-mono text-[11px] tabular-nums text-ink-3">{d.chunks} chunks</span>
              </li>
            ))}
          </ul>
        )}
      </section>

      <section aria-labelledby="add-h" className="rounded-2xl border border-line bg-surface p-4 shadow-card">
        <h2 id="add-h" className="sr-only">Add text</h2>
        <label htmlFor="title" className="sr-only">Title</label>
        <input
          id="title"
          value={title}
          onChange={(e) => setTitle(e.target.value)}
          maxLength={120}
          placeholder="Title (optional, defaults to first line)"
          className="w-full bg-transparent px-1 pb-2 text-[15px] font-medium placeholder:text-ink-3 focus:outline-none"
        />
        <label htmlFor="text" className="sr-only">Text</label>
        <textarea
          id="text"
          value={text}
          onChange={(e) => {
            setText(e.target.value);
            setSource("pasted");
          }}
          rows={9}
          placeholder="Paste any text: a policy, an article, your notes…"
          className="w-full resize-y rounded-lg border border-line bg-sunken px-3 py-2.5 text-[13.5px] leading-relaxed placeholder:text-ink-3 focus:border-accent focus:outline-none"
        />
        <div className="mt-3 flex items-center gap-2">
          <input type="file" accept=".txt,.md,.markdown,.pdf,.docx" onChange={onFile} className="sr-only" id="file" />
          <label
            htmlFor="file"
            className="flex cursor-pointer items-center gap-1.5 rounded-lg px-2 py-1.5 text-[13px] text-ink-2 transition-colors duration-150 hover:bg-sunken hover:text-ink"
          >
            <Upload size={14} /> PDF · DOCX · TXT · MD
          </label>
          <span className={`ml-auto font-mono text-[11px] tabular-nums ${tooLong ? "text-bad" : "text-ink-3"}`}>
            {text.length.toLocaleString()} chars
          </span>
          <button
            onClick={submit}
            disabled={!ready || busy}
            className="flex items-center gap-1.5 rounded-lg bg-ink px-3.5 py-2 text-[13px] font-medium text-canvas transition-[opacity,transform] duration-150 ease-out-quart hover:opacity-90 active:scale-[0.97] disabled:opacity-40"
          >
            {busy ? <LoaderCircle size={14} className="animate-spin" /> : <BookOpen size={14} />}
            Index
          </button>
        </div>
      </section>

      <p
        role="status"
        aria-live="polite"
        className={`-mt-2 min-h-5 px-1 font-mono text-[12px] leading-relaxed ${
          status.kind === "error" ? "text-bad" : status.kind === "ok" ? "text-good" : "text-ink-3"
        }`}
      >
        {status.msg}
      </p>
    </aside>
  );
}
