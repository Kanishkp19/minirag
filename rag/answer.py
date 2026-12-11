"""Grounded-answer prompt and citation parsing."""
import re
import unicodedata
from dataclasses import dataclass

NO_ANSWER_TOKEN = "NO_ANSWER"
NO_ANSWER_MESSAGE = "I couldn't find an answer to that in the documents you've added."
# gpt-oss models sometimes cite as 【1】 or 【1†L3-L5】; accept those and normalise to [1].
# NFKC leaves U+2010/U+2012 (gpt-oss writes "payments‐ledger"); fold them so identifiers stay copy-pasteable.
UNICODE_DASHES = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-"})
CITATION_RE = re.compile(r"[\[【](\d+(?:\s*,\s*\d+)*)(?:†[^\]】]*)?[\]】]")

SYSTEM_PROMPT = f"""You answer questions using ONLY the numbered sources provided.
Rules:
- Every sentence that states a fact must end with its citation(s), like [1] or [2][3]. Use only plain square brackets with numbers; no other citation style.
- Cite only source numbers that exist. Never invent facts, numbers or sources.
- If the sources do not contain the answer, reply with exactly: {NO_ANSWER_TOKEN}
- If they answer only part of the question, answer that part and say what is missing.
- Be concise: at most 6 sentences or a short bulleted list. No preamble."""


@dataclass(frozen=True)
class SourceText:
    title: str
    section: str
    text: str


@dataclass(frozen=True)
class ParsedAnswer:
    text: str
    cited: list[int]   # 1-based source numbers actually cited
    no_answer: bool


def build_user_prompt(query: str, sources: list[SourceText]) -> str:
    blocks = []
    for n, src in enumerate(sources, start=1):
        where = f"{src.title} — {src.section}" if src.section else src.title
        blocks.append(f"[{n}] ({where})\n{src.text}")
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {query}"


def parse_answer(raw: str, source_count: int) -> ParsedAnswer:
    """Detect the no-answer sentinel, keep only in-range citations, and drop the rest from the text.

    Args:
        raw: model output.
        source_count: how many numbered sources were in the prompt.

    Returns:
        Cleaned answer text, sorted cited source numbers, and the no-answer flag.
    """
    # NFKC folds narrow no-break spaces, fullwidth commas etc. that gpt-oss emits into plain text.
    text = unicodedata.normalize("NFKC", raw).translate(UNICODE_DASHES).strip()
    if not text or text.startswith(NO_ANSWER_TOKEN) or text == f"{NO_ANSWER_TOKEN}.":
        return ParsedAnswer(NO_ANSWER_MESSAGE, [], True)
    cited: set[int] = set()

    def keep_valid(match: re.Match[str]) -> str:
        valid = [n for n in (int(x) for x in match.group(1).split(",")) if 1 <= n <= source_count]
        cited.update(valid)
        return "".join(f"[{n}]" for n in valid)

    cleaned = CITATION_RE.sub(keep_valid, text).replace(NO_ANSWER_TOKEN, "").strip()
    return ParsedAnswer(cleaned, sorted(cited), False)
