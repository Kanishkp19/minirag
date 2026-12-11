// Shapes mirror the Pydantic models in rag/pipeline.py.

export type Usage = {
  embed_tokens: number;
  rerank_searches: number;
  llm_input_tokens: number;
  llm_output_tokens: number;
  est_cost_usd: number;
};

export type IngestResult = {
  doc_id: string;
  title: string;
  chunks: number;
  chars: number;
  timings_ms: Record<string, number>;
  usage: Usage;
};

export type Source = {
  n: number;
  title: string;
  source: string;
  section: string;
  position: number;
  text: string;
  rerank_score: number;
  vector_score: number;
  cited: boolean;
  via: "vector" | "keyword" | "both";
};

export type AskResult = {
  answer: string;
  no_answer: boolean;
  citations: number[];
  sources: Source[];
  retrieved: number;
  timings_ms: Record<string, number>;
  usage: Usage;
  model: string;
};

export type Doc = { id: string; title: string; chunks: number };

export const MAX_TEXT_CHARS = 200_000;
export const MIN_QUERY_CHARS = 3;

/**
 * Call the backend and return parsed JSON.
 * @param path API path, e.g. "/api/query".
 * @param method HTTP method.
 * @param body Optional JSON body.
 * @returns The parsed response body.
 * @throws Error carrying the server's `error` message when the response is not 2xx.
 */
export async function api<T>(path: string, method: "POST" | "DELETE", body?: unknown): Promise<T> {
  const res = await fetch(path, {
    method,
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data: unknown = await res.json().catch(() => ({}));
  if (!res.ok) {
    const msg = (data as { error?: string }).error;
    throw new Error(msg ?? `The server didn't respond properly (${res.status}). Please try again in a moment.`);
  }
  return data as T;
}

export type StreamEvent =
  | { type: "sources"; sources: Source[]; retrieved: number }
  | { type: "token"; text: string }
  | { type: "done"; result: AskResult }
  | { type: "error"; error: string };

/**
 * Ask a question and receive the answer as newline-delimited JSON events.
 * @param sessionId Browser session UUID.
 * @param query The question.
 * @param onEvent Called for every event in order (sources, tokens, done).
 * @throws Error with the server's message on HTTP errors or an `error` event.
 */
export async function askStream(sessionId: string, query: string, onEvent: (e: Exclude<StreamEvent, { type: "error" }>) => void): Promise<void> {
  const res = await fetch("/api/query/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, query }),
  });
  if (!res.ok || !res.body) {
    const data: unknown = await res.json().catch(() => ({}));
    throw new Error((data as { error?: string }).error ?? `The server didn't respond properly (${res.status}). Please try again in a moment.`);
  }
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += value;
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";
    for (const line of lines) {
      if (!line.trim()) continue;
      const event = JSON.parse(line) as StreamEvent;
      if (event.type === "error") throw new Error(event.error);
      onEvent(event);
    }
  }
}

export type ExtractResult = { text: string; chars: number; truncated: boolean };

/**
 * Send a file to the backend and get its plain text back (PDF and DOCX are parsed server-side).
 * @param file The file the user picked.
 * @returns Extracted text and whether it was cut to MAX_TEXT_CHARS.
 * @throws Error with the server's message (unsupported, scanned, encrypted, too large...).
 */
export async function extractFile(file: File): Promise<ExtractResult> {
  const res = await fetch(`/api/extract?filename=${encodeURIComponent(file.name)}`, { method: "POST", body: file });
  const data: unknown = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error((data as { error?: string }).error ?? `Could not read the file (${res.status}).`);
  }
  return data as ExtractResult;
}

export const fmtMs = (ms: number) => (ms >= 1000 ? `${(ms / 1000).toFixed(2)}s` : `${Math.round(ms)}ms`);

export const fmtUsd = (v: number) => (v === 0 ? "$0" : v < 0.0001 ? "<$0.0001" : `$${v.toFixed(4)}`);
