import { test } from "node:test";
import assert from "node:assert/strict";
import { bestSentence, claimBefore, confidence } from "./highlight.ts";

const SOURCE = "Leave Policy\nFull-time employees receive 24 days of paid annual leave. You can carry over up to 5 unused days. Sick leave is 12 days.";

test("picks the sentence that backs the claim", () => {
  assert.equal(bestSentence(SOURCE, "You can carry over 5 unused days into next year."), "You can carry over up to 5 unused days.");
  assert.equal(bestSentence(SOURCE, "Employees get 24 days of annual leave"), "Full-time employees receive 24 days of paid annual leave.");
});

test("returns null when nothing overlaps", () => {
  assert.equal(bestSentence(SOURCE, "Stock ticker symbol"), null);
});

test("claimBefore takes the sentence right before the marker and ignores other markers", () => {
  const answer = "Leave is 24 days [1]. Carry-over is 5 days [2][3]. Done.";
  assert.equal(claimBefore(answer, answer.indexOf("[3]")), "Carry-over is 5 days");
  assert.equal(claimBefore(answer, answer.indexOf("[1]")), "Leave is 24 days");
});

test("confidence thresholds", () => {
  assert.deepEqual([0.9, 0.3, 0.1].map(confidence), ["High", "Medium", "Low"]);
});
