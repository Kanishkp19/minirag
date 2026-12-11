// Pure helpers for "which sentence of the source backs this claim" and the source-match confidence label.

const STOPWORDS = new Set(
  "the and for are was were with that this from have has had not but you your can will may all any per each than then them they their its our out who how what when where which into over under also more most only both such".split(" "),
);
const MIN_WORD_CHARS = 3;
const MIN_OVERLAP = 1;

export type Confidence = "High" | "Medium" | "Low";
// Cohere rerank scores of the best source. Calibrated on eval/results (see README): gold chunks score well above
// both unanswerable questions and weak matches.
export const CONFIDENCE_HIGH = 0.6;
export const CONFIDENCE_MEDIUM = 0.3;

/** Label for the best reranker score. It says how well the sources match the question, not that the answer is right. */
export function confidence(topScore: number): Confidence {
  return topScore >= CONFIDENCE_HIGH ? "High" : topScore >= CONFIDENCE_MEDIUM ? "Medium" : "Low";
}

const words = (s: string) =>
  new Set(
    (s.toLowerCase().match(/[\p{L}\p{N}][\p{L}\p{N}\-,.]*/gu) ?? [])
      .map((w) => w.replace(/[,.\-]+$/, ""))
      .filter((w) => w.length >= MIN_WORD_CHARS && !STOPWORDS.has(w)),
  );

/** Split text into sentences, each a verbatim substring of the input (so it can be found again with indexOf). */
export function sentences(text: string): string[] {
  return text.split(/(?<=[.!?])\s+|\n+/).map((s) => s.trim()).filter(Boolean);
}

/**
 * The claim a citation supports: the answer text from the previous sentence end up to the citation, minus markers.
 * @param answer Full answer text containing `[n]` markers.
 * @param upTo Index in `answer` where the clicked marker starts.
 */
export function claimBefore(answer: string, upTo: number): string {
  const head = answer.slice(0, upTo).replace(/\[\d+\]/g, "").replace(/\*\*/g, "");
  const parts = head.split(/(?<=[.!?])\s+|\n+/).map((s) => s.trim()).filter(Boolean);
  return parts[parts.length - 1] ?? "";
}

/**
 * Pick the source sentence sharing the most distinctive words with the claim. A best guess, not a proof.
 * @returns The sentence, or null when nothing overlaps.
 */
export function bestSentence(source: string, claim: string): string | null {
  const want = words(claim);
  let best: string | null = null;
  let bestScore = MIN_OVERLAP - 1;
  for (const s of sentences(source)) {
    let score = 0;
    for (const w of words(s)) if (want.has(w)) score++;
    if (score > bestScore) [best, bestScore] = [s, score];
  }
  return best;
}
