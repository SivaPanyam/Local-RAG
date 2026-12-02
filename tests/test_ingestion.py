"""Unit tests for production document ingestion, validation, and incremental scanning."""

import zipfile
from pathlib import Path

import pytest

from app.core.exceptions import IngestionError, ValidationError
from app.ingestion import load_documents, scan_and_load_documents, validate_file
from app.registry import DocumentRegistry


def _create_minimal_docx(path: Path, text: str) -> None:
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body>"
        "</w:document>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", xml)


def test_load_documents_supports_txt_md_csv_html_docx(tmp_path):
    (tmp_path / "notes.txt").write_text("Plain text content", encoding="utf-8")
    (tmp_path / "guide.md").write_text("# Markdown Title\nDetails", encoding="utf-8")
    (tmp_path / "data.csv").write_text("name,role\nAlice,Engineer\n", encoding="utf-8")
    (tmp_path / "page.html").write_text(
        "<html><script>bad()</script><body><p>Visible HTML</p></body></html>",
        encoding="utf-8",
    )
    _create_minimal_docx(tmp_path / "doc.docx", "Hello from DOCX")
    (tmp_path / "ignored.exe").write_bytes(b"binary")

    docs = load_documents(tmp_path)
    joined = "\n".join(d.page_content for d in docs)

    assert len(docs) == 5
    assert "Plain text content" in joined
    assert "# Markdown Title" in joined
    assert "| name | role |" in joined
    assert "| Alice | Engineer |" in joined
    assert "Visible HTML" in joined
    assert "bad()" not in joined
    assert "Hello from DOCX" in joined


def test_validate_file_blocks_path_traversal_and_bad_pdf(tmp_path):
    base = tmp_path / "watch"
    base.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")

    with pytest.raises(ValidationError, match="Path traversal"):
        validate_file(outside, base)

    bad_pdf = base / "fake.pdf"
    bad_pdf.write_bytes(b"NOT_A_PDF_HEADER")
    with pytest.raises(ValidationError, match="Invalid PDF signature"):
        validate_file(bad_pdf, base)


def test_scan_isolates_corrupted_files_and_tracks_incremental_lifecycle(tmp_path):
    watch = tmp_path / "watch"
    watch.mkdir()
    reg = DocumentRegistry(tmp_path / "registry.sqlite")

    (watch / "a.txt").write_text("Version 1", encoding="utf-8")
    (watch / "bad.pdf").write_bytes(b"corrupted")

    docs, reports = scan_and_load_documents(watch, registry=reg, incremental=True)
    by_key = {r.source_key: r for r in reports}
    assert by_key["a.txt"].status == "new"
    assert by_key["bad.pdf"].status == "failed"
    assert len(docs) == 1

    # Record a.txt as active
    reg.upsert_record(
        source_key="a.txt",
        doc_id=by_key["a.txt"].doc_id,
        content_hash=by_key["a.txt"].content_hash,
        version=1,
        file_size_bytes=9,
        chunk_count=1,
    )

    # Duplicate content under a new name
    (watch / "a_copy.txt").write_text("Version 1", encoding="utf-8")
    docs2, reports2 = scan_and_load_documents(watch, registry=reg, incremental=True)
    by_key2 = {r.source_key: r for r in reports2}
    assert by_key2["a.txt"].status == "unchanged"
    assert by_key2["a_copy.txt"].status == "duplicate"
    assert len(docs2) == 0

    # Modify a.txt and remove a_copy.txt
    (watch / "a.txt").write_text("Version 2 updated", encoding="utf-8")
    (watch / "a_copy.txt").unlink()
    docs3, reports3 = scan_and_load_documents(watch, registry=reg, incremental=True)
    by_key3 = {r.source_key: r for r in reports3}
    assert by_key3["a.txt"].status == "changed"
    assert by_key3["a.txt"].version == 2
    assert len(docs3) == 1

    # Delete a.txt -> detected as deleted
    (watch / "a.txt").unlink()
    _, reports4 = scan_and_load_documents(watch, registry=reg, incremental=True)
    assert any(r.source_key == "a.txt" and r.status == "deleted" for r in reports4)


def test_load_documents_missing_folder_raises(tmp_path):
    with pytest.raises(IngestionError):
        load_documents(tmp_path / "does_not_exist")
