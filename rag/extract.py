"""Pull plain text out of uploaded PDF / DOCX / text files (no OCR)."""
import io
import re
import zipfile
from xml.etree import ElementTree

from pypdf import PdfReader
from pypdf.errors import PyPdfError

MAX_FILE_BYTES = 4_000_000          # Vercel rejects request bodies over 4.5 MB
MAX_DOCX_XML_BYTES = 20_000_000     # guards against zip bombs
MAX_PDF_PAGES = 300
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
HEADING_STYLE_RE = re.compile(r"^heading\s*(\d)$", re.I)
TEXT_EXTS = (".txt", ".md", ".markdown")


class ExtractError(ValueError):
    """The file can't be turned into text; the message is safe to show to the user."""


def _pdf(data: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ExtractError("This PDF is password-protected.")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise ExtractError(f"PDF has more than {MAX_PDF_PAGES} pages.")
        pages = [(p.extract_text() or "").strip() for p in reader.pages]
    except (PyPdfError, ValueError, KeyError, OSError) as exc:
        if isinstance(exc, ExtractError):
            raise
        raise ExtractError("Could not read this PDF; it may be corrupt.") from exc
    return "\n\n".join(p for p in pages if p)


def _docx(data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            info = z.getinfo("word/document.xml")
            if info.file_size > MAX_DOCX_XML_BYTES:
                raise ExtractError("DOCX content is too large.")
            root = ElementTree.fromstring(z.read(info))
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError) as exc:
        raise ExtractError("Could not read this DOCX; it may be corrupt.") from exc
    paragraphs = []
    for p in root.iter(f"{W}p"):
        text = "".join(t.text or "" for t in p.iter(f"{W}t")).strip()
        if not text:
            continue
        style = p.find(f"{W}pPr/{W}pStyle")
        m = HEADING_STYLE_RE.match(style.get(f"{W}val", "")) if style is not None else None
        paragraphs.append(f"{'#' * int(m.group(1))} {text}" if m else text)
    return "\n\n".join(paragraphs)


def extract_text(filename: str, data: bytes) -> str:
    """Return the text of a PDF, DOCX, TXT or MD file.

    Args:
        filename: original name; its extension picks the parser.
        data: raw file bytes.

    Returns:
        Extracted text, paragraphs separated by blank lines (DOCX headings become markdown '#').

    Raises:
        ExtractError: unsupported type, too large, encrypted, corrupt, or no text (e.g. a scanned PDF).
    """
    if len(data) > MAX_FILE_BYTES:
        raise ExtractError(f"File is over {MAX_FILE_BYTES // 1_000_000} MB.")
    name = filename.lower()
    if name.endswith(".pdf"):
        text = _pdf(data)
    elif name.endswith(".docx"):
        text = _docx(data)
    elif name.endswith(TEXT_EXTS):
        text = data.decode("utf-8", errors="replace")
    else:
        raise ExtractError("Unsupported file type. Use PDF, DOCX, TXT or MD.")
    if not text.strip():
        raise ExtractError("No text found. Scanned PDFs need OCR, which isn't supported.")
    return text
