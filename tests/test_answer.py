from rag.answer import NO_ANSWER_MESSAGE, SourceText, build_user_prompt, parse_answer


def test_valid_citations_are_kept_and_collected():
    parsed = parse_answer("Leave is 24 days [1]. Carry-over is 5 days [2, 3].", source_count=3)
    assert parsed.cited == [1, 2, 3]
    assert parsed.text == "Leave is 24 days [1]. Carry-over is 5 days [2][3]."
    assert not parsed.no_answer


def test_out_of_range_citations_are_dropped():
    parsed = parse_answer("Fact one [1]. Fact two [7].", source_count=2)
    assert parsed.cited == [1]
    assert "[7]" not in parsed.text


def test_no_answer_sentinel_and_empty_output():
    for raw in ("NO_ANSWER", "NO_ANSWER.", "", "   "):
        parsed = parse_answer(raw, source_count=5)
        assert parsed.no_answer and parsed.text == NO_ANSWER_MESSAGE and parsed.cited == []


def test_prompt_numbers_sources_with_titles_and_sections():
    prompt = build_user_prompt("q?", [SourceText("Doc", "Leave", "a"), SourceText("Doc", "", "b")])
    assert "[1] (Doc — Leave)\na" in prompt
    assert "[2] (Doc)\nb" in prompt
    assert prompt.endswith("Question: q?")


def test_fullwidth_brackets_are_normalised():
    parsed = parse_answer("Opens at 9:30\u202fam【1】 and lunch is at 1 pm【1，2】, carry up to 5【2†L31-L34】.", source_count=2)
    assert parsed.text == "Opens at 9:30 am[1] and lunch is at 1 pm[1][2], carry up to 5[2]." and parsed.cited == [1, 2]


def test_unicode_hyphens_are_folded():
    assert parse_answer("Not on payments‐ledger or kyc‑vault [1].", 1).text == "Not on payments-ledger or kyc-vault [1]."
