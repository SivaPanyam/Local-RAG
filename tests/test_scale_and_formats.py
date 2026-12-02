"""Unit tests for 1,000+ document FTS5 scaling, table-aware loaders (XLSX/PPTX/JSON/HTML/DOCX), and neighbor expansion."""

import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

from openpyxl import Workbook

from app.context import expand_neighbor_chunks
from app.ingestion import load_documents
from app.sparse_index import FTS5SparseIndex


def _create_docx_with_table(path: Path) -> None:
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>"
        "<w:p><w:r><w:t>Project Budget Summary</w:t></w:r></w:p>"
        "<w:tbl>"
        "<w:tr><w:tc><w:p><w:r><w:t>Phase</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Cost</w:t></w:r></w:p></w:tc></w:tr>"
        "<w:tr><w:tc><w:p><w:r><w:t>Alpha</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>$1200</w:t></w:r></w:p></w:tc></w:tr>"
        "</w:tbl>"
        "</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", xml)


def _create_pptx(path: Path) -> None:
    slide1 = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        "<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Slide 1 Architecture</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld>"
        "</p:sld>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("ppt/slides/slide1.xml", slide1)


def _create_xlsx(path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Metrics"
    ws.append(["Model", "NDCG"])
    ws.append(["HybridRRF", 1.0])
    wb.save(path)


def test_table_aware_ingestion_for_xlsx_pptx_json_html_docx(tmp_path):
    _create_xlsx(tmp_path / "metrics.xlsx")
    _create_pptx(tmp_path / "deck.pptx")
    _create_docx_with_table(tmp_path / "budget.docx")
    (tmp_path / "records.json").write_text('[{"id": 1, "topic": "BM25"}]', encoding="utf-8")
    (tmp_path / "table.html").write_text(
        "<html><body><table><tr><th>Term</th><th>Score</th></tr><tr><td>RRF</td><td>0.97</td></tr></table></body></html>",
        encoding="utf-8",
    )

    docs = load_documents(tmp_path)
    joined = "\n".join(d.page_content for d in docs)

    assert len(docs) == 5
    assert "## Sheet: Metrics" in joined
    assert "| HybridRRF | 1 |" in joined
    assert "Slide 1 Architecture" in joined
    assert "| Phase | Cost |" in joined
    assert "| Alpha | $1200 |" in joined
    assert "| id | topic |" in joined
    assert "| Term | Score |" in joined


def test_fts5_sparse_index_scales_to_2500_chunks(tmp_path):
    fts = FTS5SparseIndex(tmp_path / "fts_scale.sqlite")
    chunks = []
    vids = []
    for i in range(2500):
        content = (
            f"Document {i} discusses software engineering metrics and sprint velocity."
            if i != 1777
            else "Document 1777 defines the Quantum-Phoenix-99 protocol for distributed caching."
        )
        chunks.append(
            SimpleNamespace(
                page_content=content,
                metadata={"source": f"doc_{i}.txt", "source_key": f"doc_{i}.txt", "doc_id": f"d{i}", "chunk_id": 0},
            )
        )
        vids.append(f"d{i}_v1_chunk_0")

    fts.upsert_chunks(chunks, vids)
    assert fts.count() == 2500

    t0 = time.perf_counter()
    hits = fts.search("Quantum-Phoenix-99 distributed caching", top_k=3)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    assert len(hits) >= 1
    assert hits[0]["metadata"]["source_key"] == "doc_1777.txt"
    assert elapsed_ms < 250.0

    fts.delete_by_source("doc_1777.txt")
    assert fts.count() == 2499


def test_expand_neighbor_chunks_adds_adjacent_context():
    class _FakeCollection:
        def get(self, where=None, include=None):
            return {
                "documents": ["Previous neighbor chunk.", "Next neighbor chunk."],
                "metadatas": [
                    {"doc_id": "d1", "chunk_id": "0", "source": "a.pdf"},
                    {"doc_id": "d1", "chunk_id": "2", "source": "a.pdf"},
                ],
            }

    base = [{"chunk": "Middle matched chunk.", "metadata": {"doc_id": "d1", "chunk_id": "1", "source": "a.pdf"}, "distance": 0.2}]
    expanded = expand_neighbor_chunks(base, _FakeCollection(), max_neighbors=2)
    assert len(expanded) == 3
    assert any("Previous neighbor chunk." in d["chunk"] for d in expanded)
