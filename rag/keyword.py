"""BM25 keyword search over one session's chunks, so exact terms (HR-204, EX-7731, names) are never missed.

Dense search blurs identifiers; BM25 matches them literally. The reranker then decides what is relevant.
"""
import math
import re
import unicodedata
from collections import Counter

K1 = 1.5
B = 0.75
TOKEN_RE = re.compile(r"\w[\w\-]*")
STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i if in is it of on or that the this to was what when "
    "where which who why will with you your my we our their they there than then so not no".split())


def tokenize(text: str) -> list[str]:
    """Lowercase terms; hyphenated ids like 'hr-204' are kept whole AND split ('hr', '204') so both forms match."""
    out: list[str] = []
    for tok in TOKEN_RE.findall(unicodedata.normalize("NFKC", text).lower()):
        tok = tok.strip("-_")
        if "-" in tok:
            out.append(tok)
            out.extend(p for p in tok.split("-") if p)
        elif tok:
            out.append(tok)
    return [t for t in out if t not in STOPWORDS]


def bm25_top(query: str, docs: list[str], k: int) -> list[tuple[int, float]]:
    """Rank `docs` against `query` with BM25.

    Args:
        query: the user's question.
        docs: texts to search (one per chunk).
        k: how many results to return.

    Returns:
        Up to k (doc index, score) pairs, best first; documents sharing no term with the query are omitted.
    """
    q_terms = set(tokenize(query))
    tokens = [tokenize(d) for d in docs]
    if not q_terms or not tokens:
        return []
    avg_len = (sum(len(t) for t in tokens) / len(tokens)) or 1.0
    df = Counter(term for t in tokens for term in q_terms.intersection(t))
    scored: list[tuple[int, float]] = []
    for i, toks in enumerate(tokens):
        tf = Counter(t for t in toks if t in q_terms)
        score = sum(
            math.log(1 + (len(docs) - df[term] + 0.5) / (df[term] + 0.5))
            * f * (K1 + 1) / (f + K1 * (1 - B + B * len(toks) / avg_len))
            for term, f in tf.items())
        if score > 0:
            scored.append((i, score))
    return sorted(scored, key=lambda x: -x[1])[:k]
