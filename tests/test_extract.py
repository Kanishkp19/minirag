"""Extraction tests with generated files (no fixtures on disk)."""
import io
import zipfile

import pytest
from reportlab.pdfgen import canvas

from rag.extract import MAX_FILE_BYTES, ExtractError, extract_text

DOCX_XML = (
    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
    '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Leave</w:t></w:r></w:p>'
    '<w:p><w:r><w:t>Annual leave is </w:t></w:r><w:r><w:t>24 days.</w:t></w:r></w:p></w:body></w:document>'
)


def make_pdf(lines: list[str]) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    for i, line in enumerate(lines):
        c.drawString(72, 750 - 20 * i, line)
    c.save()
    return buf.getvalue()


def make_docx(xml: str = DOCX_XML) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", xml)
    return buf.getvalue()


def test_pdf_text_is_extracted():
    assert "Annual leave is 24 days" in extract_text("a.pdf", make_pdf(["Annual leave is 24 days"]))


def test_docx_joins_runs_and_marks_headings():
    assert extract_text("a.docx", make_docx()) == "# Leave\n\nAnnual leave is 24 days."


def test_text_files_pass_through():
    assert extract_text("n.md", "héllo".encode()) == "héllo"


@pytest.mark.parametrize("name,data,msg", [
    ("a.pdf", b"not a pdf", "corrupt"),
    ("a.docx", b"not a zip", "corrupt"),
    ("a.exe", b"x", "Unsupported"),
    ("a.pdf", make_pdf([]), "No text"),
    ("a.txt", b"x" * (MAX_FILE_BYTES + 1), "MB"),
])
def test_bad_files_raise_readable_errors(name, data, msg):
    with pytest.raises(ExtractError, match=msg):
        extract_text(name, data)
