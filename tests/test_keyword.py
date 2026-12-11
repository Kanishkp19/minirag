from rag.keyword import bm25_top, tokenize

DOCS = [
    "HR-204 Annual Leave: full-time employees receive 21 days of paid leave.",
    "IT-402 Device Encryption: laptops lock after 10 minutes.",
    "Leave policies are described in the handbook. Leave leave leave.",
    "Cafeteria opens at noon.",
]


def test_hyphenated_ids_match_whole_and_in_parts():
    assert {"hr-204", "hr", "204"} <= set(tokenize("policy HR-204"))
    assert "the" not in tokenize("the leave")


def test_exact_identifier_ranks_its_document_first():
    assert bm25_top("What does HR-204 say?", DOCS, 3)[0][0] == 0
    assert bm25_top("laptop lock IT-402", DOCS, 3)[0][0] == 1


def test_no_shared_terms_returns_nothing():
    assert bm25_top("quantum entanglement", DOCS, 3) == []
    assert bm25_top("anything", [], 3) == []
