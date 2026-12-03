# 01 — Ingestion & Chunking (Riverside University)

**Purpose of this notebook**

This notebook converts 27 corpus files (Markdown, PDF, CSV, TXT) into
clean LangChain `Document` objects with full metadata, then chooses the
best chunk configuration using retrieval evidence — not opinion.

**What we build**

1. Load `metadata.csv` (source, category, version, effective_date,
   access_role, file_format, injection_flag, restricted_flag).
2. Clean extracted text (remove stamps, page counters, triple spaces).
3. Load each format with a specific loader:
   - `.md` / `.txt` via `read_text`
   - `.pdf` via `pypdf`, one Document per page
   - `.csv` via `DictReader`, header repeated for each row
4. Ingest only trusted files; preview (but do not index) `data/untrusted/`.
5. Save parsed Documents to `data/processed/documents.json`.
6. Compare chunk configurations A (300/50), B (600/100), C (1000/150)
   using 3 probes and local `LabEmbeddings` — record Hit@3, MRR@3,
   median chunk length.
7. Pick the winning config and save `chunks_final.json`.
8. Show RBAC previews (student / staff / examiner) — the same rule the
   API will apply in Notebook 06.

**Artifacts**

- `data/processed/documents.json`
- `data/processed/chunks_final.json`
- `data/processed/chunk_comparison.csv`
- `figures/chunk_comparison.png`