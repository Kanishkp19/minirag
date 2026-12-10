import re

from rag.chunking import chunk_text, estimate_tokens


def _doc(paragraphs: int, words: int = 60) -> str:
    parts = ["# Intro"]
    for p in range(paragraphs):
        if p == paragraphs // 2:
            parts.append("## Policies")
        parts.append(" ".join(f"w{p}_{i}." if i % 12 == 11 else f"w{p}_{i}" for i in range(words)))
    return "\n\n".join(parts)


def test_blank_input_gives_no_chunks():
    assert chunk_text("   \n\n ") == []


def test_short_text_is_one_chunk_with_position_zero():
    chunks = chunk_text("Hello world. This is short.")
    assert len(chunks) == 1
    assert chunks[0].position == 0 and chunks[0].char_start == 0


def test_chunks_respect_budget_and_overlap():
    chunks = chunk_text(_doc(40), max_tokens=200, overlap_tokens=40)
    assert len(chunks) > 3
    for chunk in chunks:
        assert chunk.token_estimate <= 200 + 40  # joiners can add a few chars
    for prev, nxt in zip(chunks, chunks[1:]):
        last_sentence = re.split(r"(?<=\.)\s+", prev.text)[-1]
        assert nxt.text.find(last_sentence) != -1, "tail sentence should be carried over as overlap"
        assert nxt.text.find(last_sentence) < 200


def test_sections_and_offsets_are_tracked():
    text = _doc(40)
    chunks = chunk_text(text, max_tokens=200, overlap_tokens=40)
    assert chunks[0].section.startswith("Intro")
    assert any("Policies" in c.section for c in chunks)
    for chunk in chunks:
        first_word = chunk.text.split()[0]
        assert text[chunk.char_start:].startswith(first_word)


def test_oversized_paragraph_is_split_by_sentence_and_hard_cut():
    long_sentence = "x" * 4000
    text = "First sentence here. " * 50 + long_sentence
    chunks = chunk_text(text, max_tokens=100, overlap_tokens=10)
    assert all(estimate_tokens(c.text) <= 110 for c in chunks)
    assert "".join(c.text for c in chunks).count("x") >= 4000
