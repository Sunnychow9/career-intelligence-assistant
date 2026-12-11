import pytest

from app.ingest import UnsupportedFileError, chunk_document, extract_text, guess_title, split_sections


def test_split_sections_detects_markdown_caps_and_colon_headings():
    text = "Jane Doe\n## Experience\nDid things\nSKILLS\nPython\nRequirements:\n- Go"
    names = [n for n, _ in split_sections(text)]
    assert names == ["Overview", "Experience", "SKILLS", "Requirements"]


def test_chunks_carry_document_and_section_context(resume_text):
    chunks = chunk_document("d1", "Alex Morgan", "resume", resume_text, max_chars=400)
    assert chunks, "resume should produce chunks"
    assert all(len(c.text) <= 400 for c in chunks)
    skills = next(c for c in chunks if c.section == "Skills")
    assert skills.embedding_text.startswith("Alex Morgan | Skills")


def test_long_paragraph_is_hard_split():
    text = "## Summary\n" + ("word " * 500)
    chunks = chunk_document("d", "t", "resume", text, max_chars=300)
    assert len(chunks) > 1
    assert all(len(c.text) <= 300 for c in chunks)


def test_extract_text_rejects_unknown_types():
    with pytest.raises(UnsupportedFileError):
        extract_text("photo.png", b"...")


def test_extract_text_normalizes_whitespace():
    assert extract_text("a.txt", b"a  \r\n\r\n\r\n\r\nb") == "a \n\nb"


def test_guess_title_uses_first_meaningful_line():
    assert guess_title("\n# Senior Engineer - Acme\nbody", "file.md") == "Senior Engineer - Acme"
