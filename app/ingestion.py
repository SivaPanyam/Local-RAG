"""Production document validation, hashing, parsing, and incremental scanning."""

import csv
import hashlib
import xml.etree.ElementTree as ET
import zipfile
from html.parser import HTMLParser
from pathlib import Path

from pypdf import PdfReader

from .core.config import get_settings
from .core.exceptions import IngestionError, ValidationError
from .core.models import DocumentRecord, IngestionFileReport
from .core.observability import get_logger
from .registry import DocumentRegistry

logger = get_logger("rag.ingestion")

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv", ".html", ".htm", ".docx"}


class _TextHTMLParser(HTMLParser):
    """Extract visible text from HTML while ignoring script/style blocks."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag.lower() in {"script", "style", "noscript"}:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript"} and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            text = data.strip()
            if text:
                self._parts.append(text)

    def get_text(self) -> str:
        return "\n".join(self._parts)


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file in 64 KiB chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def derive_doc_id(source_key: str) -> str:
    """Derive a stable 16-char document ID from the normalized relative source key."""
    return hashlib.sha256(source_key.encode("utf-8")).hexdigest()[:16]


def validate_file(
    file_path: Path,
    base_folder: Path,
    max_file_size_mb: int | None = None,
    allowed_extensions: set[str] | None = None,
) -> int:
    """Validate path safety, extension, size, and basic file/MIME signature."""
    settings = get_settings()
    max_bytes = (max_file_size_mb or settings.max_file_size_mb) * 1024 * 1024
    extensions = allowed_extensions or set(settings.supported_extensions)

    resolved_base = base_folder.resolve()
    resolved_file = file_path.resolve()

    try:
        resolved_file.relative_to(resolved_base)
    except ValueError as exc:
        raise ValidationError(
            f"Path traversal blocked: '{file_path}' escapes '{base_folder}'",
            details={"file_path": str(file_path)},
        ) from exc

    if not resolved_file.is_file():
        raise ValidationError(f"Not a regular file: '{file_path}'")

    ext = resolved_file.suffix.lower()
    if ext not in extensions:
        raise ValidationError(
            f"Unsupported extension '{ext}'",
            details={"extension": ext, "file_path": str(file_path)},
        )

    size_bytes = resolved_file.stat().st_size
    if size_bytes == 0:
        raise ValidationError(f"Empty file: '{file_path.name}'")
    if size_bytes > max_bytes:
        raise ValidationError(
            f"File '{file_path.name}' exceeds size limit ({size_bytes} > {max_bytes} bytes)",
            details={"size_bytes": size_bytes, "max_bytes": max_bytes},
        )

    with resolved_file.open("rb") as fh:
        header = fh.read(4096)

    if ext == ".pdf":
        if not header.lstrip().startswith(b"%PDF-"):
            raise ValidationError(f"Invalid PDF signature in '{file_path.name}'")
    elif ext == ".docx":
        if not header.startswith(b"PK\x03\x04"):
            raise ValidationError(f"Invalid DOCX/ZIP signature in '{file_path.name}'")
        try:
            with zipfile.ZipFile(resolved_file) as zf:
                if "word/document.xml" not in zf.namelist():
                    raise ValidationError(f"Missing word/document.xml in '{file_path.name}'")
        except zipfile.BadZipFile as exc:
            raise ValidationError(f"Corrupted DOCX archive '{file_path.name}'") from exc
    else:
        if b"\x00" in header:
            raise ValidationError(f"Binary null bytes detected in text file '{file_path.name}'")

    return size_bytes


def _parse_pdf(file_path: Path) -> list[tuple[int | None, str]]:
    reader = PdfReader(str(file_path))
    pages: list[tuple[int | None, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((idx, text))
    return pages


def _parse_text(file_path: Path) -> list[tuple[int | None, str]]:
    text = file_path.read_text(encoding="utf-8").strip()
    return [(None, text)] if text else []


def _parse_csv(file_path: Path) -> list[tuple[int | None, str]]:
    rows: list[str] = []
    with file_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        headers = next(reader, None)
        if headers is None:
            return []
        for row in reader:
            pairs = [f"{h}: {v}" for h, v in zip(headers, row, strict=False) if v.strip()]
            if pairs:
                rows.append(" | ".join(pairs))
    text = "\n".join(rows).strip()
    return [(None, text)] if text else []


def _parse_html(file_path: Path) -> list[tuple[int | None, str]]:
    parser = _TextHTMLParser()
    parser.feed(file_path.read_text(encoding="utf-8"))
    text = parser.get_text().strip()
    return [(None, text)] if text else []


def _parse_docx(file_path: Path) -> list[tuple[int | None, str]]:
    with zipfile.ZipFile(file_path) as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for p_elem in root.iter():
        if p_elem.tag.endswith("}p"):
            texts = [t.text for t in p_elem.iter() if t.tag.endswith("}t") and t.text]
            line = "".join(texts).strip()
            if line:
                paragraphs.append(line)
    text = "\n".join(paragraphs).strip()
    return [(None, text)] if text else []


def parse_file(file_path: Path) -> list[tuple[int | None, str]]:
    """Parse a validated file into (page_number_or_None, text) tuples."""
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        return _parse_pdf(file_path)
    if ext in {".txt", ".md"}:
        return _parse_text(file_path)
    if ext == ".csv":
        return _parse_csv(file_path)
    if ext in {".html", ".htm"}:
        return _parse_html(file_path)
    if ext == ".docx":
        return _parse_docx(file_path)
    raise IngestionError(f"No parser registered for extension '{ext}'")


def scan_and_load_documents(
    folder_path: str | Path | None = None,
    registry: DocumentRegistry | None = None,
    incremental: bool = True,
) -> tuple[list[DocumentRecord], list[IngestionFileReport]]:
    """Scan folder, validate & parse new/changed files with failure isolation."""
    settings = get_settings()
    folder = Path(folder_path) if folder_path is not None else settings.watch_folder

    if not folder.exists():
        raise IngestionError(
            f"Folder not found: {folder}",
            details={"folder_path": str(folder)},
        )

    records: list[DocumentRecord] = []
    reports: list[IngestionFileReport] = []
    seen_sources: set[str] = set()
    allowed_exts = set(settings.supported_extensions)

    candidate_files = sorted(
        p for p in folder.rglob("*") if p.is_file() and not p.name.startswith(".")
    )

    for file_path in candidate_files:
        if file_path.suffix.lower() not in allowed_exts:
            continue

        source_key = file_path.relative_to(folder).as_posix()
        seen_sources.add(source_key)
        doc_id = derive_doc_id(source_key)

        try:
            size_bytes = validate_file(file_path, folder)
            content_hash = compute_sha256(file_path)

            existing = registry.get_by_source(source_key) if (registry and incremental) else None
            if (
                existing
                and existing["status"] == "active"
                and existing["content_hash"] == content_hash
            ):
                reports.append(
                    IngestionFileReport(
                        source_key=source_key,
                        status="unchanged",
                        doc_id=existing["doc_id"],
                        content_hash=content_hash,
                        version=existing["version"],
                    )
                )
                continue

            if registry and incremental:
                dup = registry.find_active_by_hash(content_hash)
                if dup and dup["source_key"] != source_key:
                    reports.append(
                        IngestionFileReport(
                            source_key=source_key,
                            status="duplicate",
                            doc_id=dup["doc_id"],
                            content_hash=content_hash,
                            version=dup["version"],
                            error=f"Duplicate content of '{dup['source_key']}'",
                        )
                    )
                    continue

            version = (existing["version"] + 1) if existing else 1
            status_label = "changed" if existing and existing["status"] == "active" else "new"

            parsed_pages = parse_file(file_path)
            if not parsed_pages:
                raise IngestionError(f"No extractable text found in '{source_key}'")

            for page_num, text in parsed_pages:
                meta = {
                    "source": str(file_path),
                    "source_key": source_key,
                    "filename": file_path.name,
                    "extension": file_path.suffix.lower(),
                    "doc_id": doc_id,
                    "content_hash": content_hash,
                    "version": version,
                }
                if page_num is not None:
                    meta["page"] = page_num

                records.append(
                    DocumentRecord(
                        doc_id=doc_id,
                        source_key=source_key,
                        source=str(file_path),
                        filename=file_path.name,
                        extension=file_path.suffix.lower(),
                        content_hash=content_hash,
                        version=version,
                        file_size_bytes=size_bytes,
                        page=page_num,
                        page_content=text,
                        metadata=meta,
                    )
                )

            reports.append(
                IngestionFileReport(
                    source_key=source_key,
                    status=status_label,
                    doc_id=doc_id,
                    content_hash=content_hash,
                    version=version,
                    pages_loaded=len(parsed_pages),
                )
            )
        except Exception as exc:
            logger.warning(
                "File ingestion failed; isolating failure",
                extra={"extra_data": {"source_key": source_key, "error": str(exc)}},
            )
            reports.append(
                IngestionFileReport(
                    source_key=source_key,
                    status="failed",
                    doc_id=doc_id,
                    error=str(exc),
                )
            )

    if registry and incremental:
        for active in registry.list_active_sources():
            if active["source_key"] not in seen_sources:
                reports.append(
                    IngestionFileReport(
                        source_key=active["source_key"],
                        status="deleted",
                        doc_id=active["doc_id"],
                        content_hash=active["content_hash"],
                        version=active["version"],
                    )
                )

    return records, reports


def load_documents(folder_path: str | Path | None = None) -> list[DocumentRecord]:
    """Load all supported valid documents from the target folder."""
    records, _ = scan_and_load_documents(folder_path=folder_path, registry=None, incremental=False)
    logger.info(
        "Documents loaded",
        extra={"extra_data": {"document_count": len(records)}},
    )
    return records
