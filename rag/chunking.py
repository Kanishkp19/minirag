"""Structure-aware chunking: headings -> paragraphs -> sentences, packed to a token budget with overlap."""
import math
import re
from dataclasses import dataclass

from rag.config import CHARS_PER_TOKEN, CHUNK_OVERLAP_TOKENS, CHUNK_TOKENS

HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")
# Plain-text headings, e.g. "SECTION 6: DATA RETENTION" or "Chapter 2 - Leave". Pasted docs rarely use markdown.
NUMBERED_HEADING_RE = re.compile(r"^\s*((?:section|chapter|part|article)\s+[\dIVXivx]+(?:\s*[:.\-\u2013\u2014].*)?)\s*$", re.I)
CAPS_HEADING_RE = re.compile(r"^\s*([A-Z0-9][A-Z0-9 &/,:()'.\-]*[A-Z][A-Z0-9 &/,:()'.\-]*)\s*$")
MAX_PLAIN_HEADING_CHARS = 80
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")  # ponytail: naive splitter; abbreviations like "e.g." split too, harmless for chunking
MAX_SECTIONS_IN_LABEL = 3


@dataclass(frozen=True)
class Unit:
    """Smallest piece of text the packer moves around (a heading, paragraph or sentence)."""
    text: str
    section: str
    char_start: int
    para: int  # units from the same paragraph are joined with a space


@dataclass(frozen=True)
class Chunk:
    text: str
    section: str
    position: int
    char_start: int
    token_estimate: int


def _heading(line: str) -> str | None:
    """Return the heading text if the line is a markdown or plain-text heading, else None."""
    if m := HEADING_RE.match(line):
        return m.group(1).strip()
    if len(line.strip()) > MAX_PLAIN_HEADING_CHARS:
        return None
    # ponytail: all-caps heuristic, so a short shouty line like "NOTE:" also counts; harmless, it only labels.
    m = NUMBERED_HEADING_RE.match(line) or CAPS_HEADING_RE.match(line)
    return m.group(1).strip() if m else None


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def _split_sentences(text: str, start: int, section: str, para: int, max_tokens: int) -> list[Unit]:
    """Split a paragraph into sentences (so overlap can be sentence-granular); hard-cut runaway sentences."""
    units: list[Unit] = []
    max_chars = max_tokens * CHARS_PER_TOKEN
    pos = 0
    for sentence in SENTENCE_SPLIT_RE.split(text):
        offset = text.index(sentence, pos)
        pos = offset + len(sentence)
        for i in range(0, len(sentence), max_chars):
            units.append(Unit(sentence[i:i + max_chars], section, start + offset + i, para))
    return units


def to_units(text: str, max_tokens: int = CHUNK_TOKENS) -> list[Unit]:
    """Walk the text line by line, tracking the current markdown heading and paragraph boundaries."""
    units: list[Unit] = []
    section, para, buf, buf_start, offset = "", 0, [], 0, 0

    def flush() -> None:
        nonlocal buf, para
        if buf:
            body = " ".join(line.strip() for line in buf)
            units.extend(_split_sentences(body, buf_start, section, para, max_tokens))
            para += 1
            buf = []

    for line in text.splitlines(keepends=True):
        heading = _heading(line)
        if heading or not line.strip():
            flush()
        if heading:
            section = heading
            units.append(Unit(line.strip(), section, offset, para))
            para += 1
        elif line.strip():
            if not buf:
                buf_start = offset + (len(line) - len(line.lstrip()))
            buf.append(line)
        offset += len(line)
    flush()
    return units


def _join(units: list[Unit]) -> str:
    out = units[0].text
    for prev, unit in zip(units, units[1:]):
        out += (" " if unit.para == prev.para else "\n\n") + unit.text
    return out


def _section_label(units: list[Unit]) -> str:
    seen = list(dict.fromkeys(u.section for u in units if u.section))
    return " / ".join(seen[:MAX_SECTIONS_IN_LABEL])


def _overlap_tail(units: list[Unit], budget: int) -> list[Unit]:
    tail: list[Unit] = []
    used = 0
    for unit in reversed(units):
        cost = estimate_tokens(unit.text)
        if used + cost > budget:
            break
        tail.insert(0, unit)
        used += cost
    return tail if len(tail) < len(units) else []  # never repeat a whole chunk


def chunk_text(text: str, max_tokens: int = CHUNK_TOKENS, overlap_tokens: int = CHUNK_OVERLAP_TOKENS) -> list[Chunk]:
    """Pack units greedily into chunks of at most ~max_tokens, carrying ~overlap_tokens of tail into the next.

    Args:
        text: raw document text (markdown headings are used as section labels).
        max_tokens: chunk budget in estimated tokens.
        overlap_tokens: how much trailing text to repeat at the start of the next chunk.

    Returns:
        Chunks in document order; empty list for blank input.
    """
    chunks: list[Chunk] = []
    current: list[Unit] = []
    used = 0

    def emit() -> None:
        body = _join(current)
        chunks.append(Chunk(body, _section_label(current), len(chunks), current[0].char_start, estimate_tokens(body)))

    for unit in to_units(text, max_tokens):
        cost = estimate_tokens(unit.text)
        if current and used + cost > max_tokens:
            emit()
            current = _overlap_tail(current, overlap_tokens)
            used = sum(estimate_tokens(u.text) for u in current)
            if used + cost > max_tokens:
                current, used = [], 0
        current.append(unit)
        used += cost
    if current:
        emit()
    return chunks
