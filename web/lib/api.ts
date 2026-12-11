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

export const fmtMs = (ms: number) => (ms >= 1000 ? `${(ms / 1000).toFixed(2)}s` : `${Math.round(ms)}ms`);

export const fmtUsd = (v: number) => (v === 0 ? "$0" : v < 0.0001 ? "<$0.0001" : `$${v.toFixed(4)}`);
