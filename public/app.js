"use strict";

const MAX_TEXT_CHARS = 200000;
const SESSION_KEY = "mini-rag-session";
const DOCS_KEY = "mini-rag-docs";
const $ = (id) => document.getElementById(id);

const sessionId = localStorage.getItem(SESSION_KEY) || crypto.randomUUID();
localStorage.setItem(SESSION_KEY, sessionId);
let source = "pasted";

/** POST/DELETE JSON to the API; throws Error with the server's message on failure. */
async function api(path, method, body) {
  const res = await fetch(path, {
    method,
    headers: { "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
  return data;
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

const fmtMs = (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`);
const fmtUsd = (v) => (v === 0 ? "$0" : v < 0.0001 ? "<$0.0001" : `$${v.toFixed(4)}`);

function setStatus(id, msg, kind = "") {
  const el = $(id);
  el.textContent = msg;
  el.className = `status ${kind}`;
}

function busy(buttons, on) {
  buttons.forEach((b) => { b.disabled = on; });
}

function docs() {
  try { return JSON.parse(localStorage.getItem(DOCS_KEY)) || []; } catch { return []; }
}

function renderDocs() {
  const list = docs();
  $("docs").hidden = list.length === 0;
  $("doc-list").innerHTML = list.map((d) => `<li>${escapeHtml(d.title)} <span class="muted">· ${d.chunks} chunks</span></li>`).join("");
}

function updateCount() {
  const n = $("text").value.length;
  $("charcount").textContent = `${n.toLocaleString()} chars`;
  $("charcount").classList.toggle("error", n > MAX_TEXT_CHARS);
}

async function ingest() {
  const text = $("text").value.trim();
  const title = $("title").value.trim() || "Untitled";
  if (!text) return setStatus("ingest-status", "Paste or upload some text first.", "error");
  if (text.length > MAX_TEXT_CHARS) return setStatus("ingest-status", "Text is over 200,000 characters.", "error");
  const buttons = [$("ingest"), $("sample")];
  busy(buttons, true);
  setStatus("ingest-status", "Chunking, embedding and upserting…", "loading");
  const t0 = performance.now();
  try {
    const r = await api("/api/ingest", "POST", { session_id: sessionId, text, title, source });
    const t = r.timings_ms;
    setStatus("ingest-status",
      `Indexed “${title}”: ${r.chunks} chunk${r.chunks === 1 ? "" : "s"} in ${fmtMs(performance.now() - t0)} ` +
      `(embed ${fmtMs(t.embed)}, upsert ${fmtMs(t.upsert)}) · ${r.usage.embed_tokens.toLocaleString()} tokens · ≈${fmtUsd(r.usage.est_cost_usd)}`, "ok");
    const list = docs().filter((d) => d.id !== r.doc_id);
    list.push({ id: r.doc_id, title, chunks: r.chunks });
    localStorage.setItem(DOCS_KEY, JSON.stringify(list));
    renderDocs();
  } catch (e) {
    setStatus("ingest-status", e.message, "error");
  } finally {
    busy(buttons, false);
  }
}

function renderAnswer(r, clientMs) {
  const html = escapeHtml(r.answer).replace(/\[(\d+)\]/g, (_, n) => `<a class="cite" href="#src-${n}" data-n="${n}">${n}</a>`);
  $("answer").innerHTML = html;
  $("answer").classList.toggle("none", r.no_answer);

  const t = r.timings_ms;
  const u = r.usage;
  const rows = [
    ["Round trip", fmtMs(clientMs)],
    ["Server", ["embed", "retrieve", "rerank", "llm"].filter((k) => k in t).map((k) => `${k} ${fmtMs(t[k])}`).join(" · ")],
    ["Retrieved → reranked", `${r.retrieved} → ${r.sources.length}`],
    ["Tokens", `embed ${u.embed_tokens} · LLM in ${u.llm_input_tokens} / out ${u.llm_output_tokens}`],
    ["Est. cost", `${fmtUsd(u.est_cost_usd)} at list prices (free tiers used)`],
    ["Model", r.model],
  ];
  $("metrics").innerHTML = rows.map(([k, v]) => `<div><dt>${k}</dt><dd>${escapeHtml(String(v))}</dd></div>`).join("");

  $("sources").innerHTML = r.sources.map((s) => `
    <li id="src-${s.n}" class="${s.cited ? "cited" : ""}">
      <div class="src-head">
        <span class="badge">${s.n}</span>
        <strong>${escapeHtml(s.title)}</strong>
        ${s.section ? `<span class="muted">· ${escapeHtml(s.section)}</span>` : ""}
        <span class="muted">· chunk #${s.position}</span>
        ${s.cited ? '<span class="tag">cited</span>' : ""}
        <span class="scores" title="Cohere rerank relevance / cosine similarity">rerank ${s.rerank_score.toFixed(3)} · cos ${s.vector_score.toFixed(3)}</span>
      </div>
      <p>${escapeHtml(s.text)}</p>
    </li>`).join("") || '<li class="muted">No sources.</li>';
  $("answer-wrap").hidden = false;
}

async function ask(event) {
  event.preventDefault();
  const query = $("query").value.trim();
  if (query.length < 3) return setStatus("ask-status", "Type a question (3+ characters).", "error");
  busy([$("ask")], true);
  setStatus("ask-status", "Retrieving → reranking → answering…", "loading");
  const t0 = performance.now();
  try {
    const r = await api("/api/query", "POST", { session_id: sessionId, query });
    renderAnswer(r, performance.now() - t0);
    setStatus("ask-status", "");
  } catch (e) {
    setStatus("ask-status", e.message, "error");
  } finally {
    busy([$("ask")], false);
  }
}

async function loadFile() {
  const file = $("file").files[0];
  if (!file) return;
  if (file.size > MAX_TEXT_CHARS * 4) return setStatus("ingest-status", "File is too large.", "error");
  $("text").value = await file.text();
  $("title").value = file.name.replace(/\.[^.]+$/, "");
  source = file.name;
  updateCount();
  setStatus("ingest-status", `Loaded ${file.name}. Click “Index text”.`);
}

async function loadSample() {
  try {
    const res = await fetch("/sample.md");
    if (!res.ok) throw new Error("Could not load the sample document.");
    $("text").value = await res.text();
    $("title").value = "Northwind Robotics Handbook";
    source = "sample.md";
    updateCount();
    await ingest();
  } catch (e) {
    setStatus("ingest-status", e.message, "error");
  }
}

async function clearDocs() {
  if (!confirm("Remove all documents you indexed in this session?")) return;
  try {
    await api(`/api/session/${sessionId}`, "DELETE");
    localStorage.removeItem(DOCS_KEY);
    renderDocs();
    $("answer-wrap").hidden = true;
    setStatus("ingest-status", "Cleared.", "ok");
  } catch (e) {
    setStatus("ingest-status", e.message, "error");
  }
}

$("session").textContent = sessionId.slice(0, 8);
$("text").addEventListener("input", () => { source = "pasted"; updateCount(); });
$("file").addEventListener("change", loadFile);
$("ingest").addEventListener("click", ingest);
$("sample").addEventListener("click", loadSample);
$("clear").addEventListener("click", clearDocs);
$("ask-form").addEventListener("submit", ask);
$("answer").addEventListener("click", (e) => {
  const a = e.target.closest(".cite");
  if (!a) return;
  e.preventDefault();
  const li = $(`src-${a.dataset.n}`);
  li?.scrollIntoView({ behavior: "smooth", block: "center" });
  li?.classList.add("flash");
  setTimeout(() => li?.classList.remove("flash"), 1200);
});
renderDocs();
