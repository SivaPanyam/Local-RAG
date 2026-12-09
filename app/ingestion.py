"""Production document validation, hashing, table-aware parsing, and incremental scanning."""

import csv
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from html.parser import HTMLParser
from pathlib import Path

from openpyxl import load_workbook
from pypdf import PdfReader

from .core.config import get_settings
from .core.exceptions import IngestionError, ValidationError
from .core.models import DocumentRecord, IngestionFileReport
from .core.observability import get_logger
from .registry import DocumentRegistry
from .vision import IMAGE_EXTENSIONS, describe_image

logger = get_logger("rag.ingestion")

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".md",
    ".csv",
    ".html",
    ".htm",
    ".docx",
    ".xlsx",
    ".pptx",
    ".json",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
}


def _format_markdown_table(rows: list[list[str]]) -> str:
    """Format a 2D list of cells into a clean Markdown table."""
    cleaned_rows = [[c.replace("\n", " ").replace("|", "/").strip() for c in row] for row in rows if any(c.strip() for c in row)]
    if not cleaned_rows:
        return ""
    width = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (width - len(r)) for r in cleaned_rows]
    lines = ["| " + " | ".join(padded[0]) + " |", "| " + " | ".join(["---"] * width) + " |"]
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


class _TableAwareHTMLParser(HTMLParser):
    """Extract visible text and Markdown-formatted tables from HTML."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_table = False
        self._current_row: list[str] = []
        self._current_cell: list[str] = []
        self._in_cell = False
        self._table_rows: list[list[str]] = []
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        t = tag.lower()
        if t in {"script", "style", "noscript"}:
            self._skip_depth += 1
        elif t == "table":
            self._in_table = True
            self._table_rows = []
        elif self._in_table and t == "tr":
            self._current_row = []
        elif self._in_table and t in {"td", "th"}:
            self._in_cell = True
            self._current_cell = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"script", "style", "noscript"} and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._in_table and t in {"td", "th"}:
            self._in_cell = False
            self._current_row.append(" ".join(self._current_cell).strip())
        elif self._in_table and t == "tr":
            if self._current_row:
                self._table_rows.append(self._current_row)
            self._current_row = []
        elif t == "table" and self._in_table:
            self._in_table = False
            md = _format_markdown_table(self._table_rows)
            if md:
                self._parts.append(md)
            self._table_rows = []

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        text = data.strip()
        if not text:
            return
        if self._in_table and self._in_cell:
            self._current_cell.append(text)
        elif not self._in_table:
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
    elif ext in {".docx", ".xlsx", ".pptx"}:
        if not header.startswith(b"PK\x03\x04"):
            raise ValidationError(f"Invalid Office/ZIP signature in '{file_path.name}'")
        try:
            with zipfile.ZipFile(resolved_file) as zf:
                names = set(zf.namelist())
                if ext == ".docx" and "word/document.xml" not in names:
                    raise ValidationError(f"Missing word/document.xml in '{file_path.name}'")
                if ext == ".xlsx" and not any(n.startswith("xl/worksheets/") for n in names):
                    raise ValidationError(f"Missing xl/worksheets in '{file_path.name}'")
                if ext == ".pptx" and not any(n.startswith("ppt/slides/slide") for n in names):
                    raise ValidationError(f"Missing ppt/slides in '{file_path.name}'")
        except zipfile.BadZipFile as exc:
            raise ValidationError(f"Corrupted Office archive '{file_path.name}'") from exc
    elif ext in IMAGE_EXTENSIONS:
        if ext == ".png" and not header.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValidationError(f"Invalid PNG signature in '{file_path.name}'")
        if ext in {".jpg", ".jpeg"} and not header.startswith(b"\xff\xd8\xff"):
            raise ValidationError(f"Invalid JPEG signature in '{file_path.name}'")
        if ext == ".webp" and not (header.startswith(b"RIFF") and header[8:12] == b"WEBP"):
            raise ValidationError(f"Invalid WEBP signature in '{file_path.name}'")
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
    with file_path.open("r", encoding="utf-8", newline="") as fh:
        rows = [list(r) for r in csv.reader(fh)]
    md = _format_markdown_table(rows)
    return [(None, md)] if md else []


def _parse_html(file_path: Path) -> list[tuple[int | None, str]]:
    parser = _TableAwareHTMLParser()
    parser.feed(file_path.read_text(encoding="utf-8"))
    text = parser.get_text().strip()
    return [(None, text)] if text else []


def _parse_docx(file_path: Path) -> list[tuple[int | None, str]]:
    with zipfile.ZipFile(file_path) as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    parts: list[str] = []

    body = next((el for el in root.iter() if el.tag.endswith("}body")), root)
    for child in body:
        if child.tag.endswith("}p"):
            texts = [t.text for t in child.iter() if t.tag.endswith("}t") and t.text]
            line = "".join(texts).strip()
            if line:
                parts.append(line)
        elif child.tag.endswith("}tbl"):
            table_rows: list[list[str]] = []
            for tr in child:
                if tr.tag.endswith("}tr"):
                    row_cells: list[str] = []
                    for tc in tr:
                        if tc.tag.endswith("}tc"):
                            cell_txt = " ".join(
                                t.text for t in tc.iter() if t.tag.endswith("}t") and t.text
                            ).strip()
                            row_cells.append(cell_txt)
                    if row_cells:
                        table_rows.append(row_cells)
            md = _format_markdown_table(table_rows)
            if md:
                parts.append(md)

    text = "\n".join(parts).strip()
    return [(None, text)] if text else []


def _parse_xlsx(file_path: Path) -> list[tuple[int | None, str]]:
    wb = load_workbook(filename=file_path, read_only=True, data_only=True)
    sections: list[tuple[int | None, str]] = []
    try:
        for sheet_idx, sheet_name in enumerate(wb.sheetnames, start=1):
            ws = wb[sheet_name]
            rows = [
                ["" if cell is None else str(cell) for cell in row]
                for row in ws.iter_rows(values_only=True)
            ]
            md = _format_markdown_table(rows)
            if md:
                sections.append((sheet_idx, f"## Sheet: {sheet_name}\n{md}"))
    finally:
        wb.close()
    return sections


def _parse_pptx(file_path: Path) -> list[tuple[int | None, str]]:
    slides: list[tuple[int | None, str]] = []
    with zipfile.ZipFile(file_path) as zf:
        slide_names = sorted(
            (n for n in zf.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
            key=lambda n: int(re.search(r"(\d+)", Path(n).stem).group(1)),
        )
        for idx, sname in enumerate(slide_names, start=1):
            root = ET.fromstring(zf.read(sname))
            texts = [t.text.strip() for t in root.iter() if t.tag.endswith("}t") and t.text and t.text.strip()]
            if texts:
                slides.append((idx, "\n".join(texts)))
    return slides


def _parse_json(file_path: Path) -> list[tuple[int | None, str]]:
    data = json.loads(file_path.read_text(encoding="utf-8"))
    if isinstance(data, list) and data and all(isinstance(x, dict) for x in data):
        headers = list(dict.fromkeys(k for row in data for k in row))
        rows = [headers] + [[str(row.get(h, "")) for h in headers] for row in data]
        md = _format_markdown_table(rows)
        return [(None, md)] if md else []
    formatted = json.dumps(data, indent=2, ensure_ascii=False)
    return [(None, formatted)] if formatted.strip() else []


def _parse_image(file_path: Path) -> list[tuple[int | None, str]]:
    desc = describe_image(file_path)
    if not desc:
        return []
    return [(None, f"[Image: {file_path.name}]\n{desc}")]


def parse_file(file_path: Path) -> list[tuple[int | None, str]]:
    """Parse a validated file into (page_or_section_number, text) tuples."""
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
    if ext == ".xlsx":
        return _parse_xlsx(file_path)
    if ext == ".pptx":
        return _parse_pptx(file_path)
    if ext == ".json":
        return _parse_json(file_path)
    if ext in IMAGE_EXTENSIONS:
        return _parse_image(file_path)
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
                    "modality": "image" if file_path.suffix.lower() in IMAGE_EXTENSIONS else "text",
                }
                if file_path.suffix.lower() in IMAGE_EXTENSIONS:
                    meta["image_path"] = str(file_path)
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
