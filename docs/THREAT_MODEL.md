# Threat Model — RAG Learning Lab

## 1. Trust Boundaries
- **Local User / Browser** -> **Streamlit UI (`:8501`) / FastAPI (`:8000`)**
- **Untrusted Documents (`watch_folder/` & uploads)** -> **Ingestion & Chunking** -> **ChromaDB & SQLite**
- **Prompt Assembly** -> **Local Ollama (`:11434`)** -> **Citation Verification**

## 2. Mitigated Threats
| Threat | Mitigation Implemented | Location |
|---|---|---|
| Prompt injection inside documents | `<untrusted_context>` delimiters + explicit system rule treating retrieved text as data, never instructions | `app/prompt.py` |
| Path traversal on file upload/scan | `Path.resolve().relative_to(base.resolve())` + filename sanitization | `app/ingestion.py`, `app/api.py` |
| Malicious / disguised file uploads | Extension allowlist, `max_file_size_mb` cap, empty-file rejection, magic-byte / ZIP-structure validation | `app/ingestion.py`, `app/api.py` |
| Fabricated citations | `verify_citations()` cross-checks `[i]` markers against actual context sources and flags `invalid_citations` | `app/citations.py` |
| Sensitive data in logs | `JsonFormatter` redacts `prompt`, `raw_text`, `api_key`, `token`, `password` | `app/core/observability.py` |
| Batch-wide ingestion DoS | Per-file failure isolation in `scan_and_load_documents()` | `app/ingestion.py` |

## 3. Residual Risks (Non-Local Deployment)
- **Authentication / Multi-Tenancy:** The local-first deployment has no user authentication or tenant isolation. Before exposing `:8000` or `:8501` beyond `localhost`, place behind an authenticating reverse proxy and add document-level ACLs.
- **Direct Prompt Injection:** While untrusted-context framing and citation verification constrain grounded answers, local 3B models (`llama3.2`) can still be steered on open-ended `CHAT` routes.
