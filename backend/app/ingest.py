"""Turn uploaded files into clean text and then into section-aware chunks.

Resumes and job descriptions are short, semi-structured documents. Their
structure (Experience / Skills / Requirements ...) carries most of the meaning,
so we chunk along section headings first and only fall back to paragraph
packing when a section is too long. Every chunk is prefixed with its document
and section name so that the embedding (and the LLM) know where it came from.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


class UnsupportedFileError(ValueError):
    pass


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    doc_title: str
    doc_kind: str  # "resume" | "job"
    section: str
    text: str  # raw chunk text
    index: int

    @property
    def embedding_text(self) -> str:
        """Text used for embedding / keyword search: contextual header + body."""
        return f"{self.doc_title} | {self.section}\n{self.text}"


def extract_text(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    elif name.endswith((".txt", ".md")):
        text = data.decode("utf-8", errors="replace")
    else:
        raise UnsupportedFileError(f"Unsupported file type: {filename}. Use one of {sorted(SUPPORTED_EXTENSIONS)}")
    return normalize_whitespace(text)


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\t", " ")
    text = re.sub(r"[  ]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_HEADING_RE = re.compile(
    r"""^(
        \#{1,6}\s+.+            # markdown heading
      | [A-Z][A-Z &/\-]{2,40}:? # ALL CAPS heading, e.g. EXPERIENCE
      | [A-Z][A-Za-z &/\-]{2,40}:  # Title case heading with a colon, e.g. "Requirements:"
    )$""",
    re.VERBOSE,
)


def _is_heading(line: str) -> bool:
    return bool(_HEADING_RE.match(line.strip()))


def _clean_heading(line: str) -> str:
    return line.strip().lstrip("#").strip().rstrip(":").strip()


def split_sections(text: str) -> list[tuple[str, str]]:
    """Return [(section_name, body)] in document order."""
    sections: list[tuple[str, list[str]]] = [("Overview", [])]
    for line in text.split("\n"):
        if line.strip() and _is_heading(line):
            sections.append((_clean_heading(line), []))
        else:
            sections[-1][1].append(line)
    result = [(name, "\n".join(lines).strip()) for name, lines in sections]
    return [(name, body) for name, body in result if body]


def _pack_paragraphs(body: str, max_chars: int) -> list[str]:
    """Greedily pack paragraphs/lines into pieces no longer than max_chars."""
    units = [u.strip() for u in re.split(r"\n\s*\n|\n(?=[-*•] )", body) if u.strip()]
    pieces: list[str] = []
    current = ""
    for unit in units:
        while len(unit) > max_chars:  # a single giant paragraph: hard split on sentence-ish boundary
            cut = unit.rfind(". ", 0, max_chars)
            cut = cut + 1 if cut > max_chars // 2 else max_chars
            if current:
                pieces.append(current)
                current = ""
            pieces.append(unit[:cut].strip())
            unit = unit[cut:].strip()
        if current and len(current) + len(unit) + 1 > max_chars:
            pieces.append(current)
            current = unit
        else:
            current = f"{current}\n{unit}" if current else unit
    if current:
        pieces.append(current)
    return pieces


def chunk_document(doc_id: str, title: str, kind: str, text: str, max_chars: int = 900) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section, body in split_sections(text):
        for piece in _pack_paragraphs(body, max_chars):
            chunks.append(Chunk(doc_id=doc_id, doc_title=title, doc_kind=kind, section=section, text=piece, index=len(chunks)))
    return chunks


def guess_title(text: str, fallback: str) -> str:
    """First non-empty line, trimmed, is usually the name / job title."""
    for line in text.split("\n"):
        line = _clean_heading(line)
        if 3 <= len(line) <= 90:
            return line
    return fallback
