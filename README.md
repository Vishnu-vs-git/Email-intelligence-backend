# Email & Document Intelligence — Backend API & Pipeline

TypeScript, Express, PostgreSQL (`pgvector`), BullMQ/Redis, and Python (`PyMuPDF`, `Tesseract OCR`, `OpenCV`) backend for multi-`.eml` ingestion, attachment malware scanning, hybrid PDF table/chart extraction, semantic vector indexing, deterministic financial verification, and cited RAG question answering.

---

## 1. Project Overview

The backend ingests raw `.eml` emails, quarantines and scans email bodies and extracted attachments with ClamAV, validates PDF structure before approval, processes complex multi-page PDFs through a modular Python pipeline, indexes semantic chunks as 768-dimensional vectors in PostgreSQL (`pgvector`), and serves citation-grounded answers over HTTP.

By default (`REQUIRE_AUTH=false`), the API operates in a deterministic single-user local operator mode (`tenantId: "local:org"`, `ownerId: "local:operator"`), while database models, composite foreign keys, and bearer-token verification support tenant/owner isolation when `REQUIRE_AUTH=true` is enabled.

---

## 2. Problem Statement

Financial and operational documents frequently arrive inside `.eml` attachments containing mixed native PDF pages, rotated scans, multi-column financial tables, missing/blank/dash accounting cells, and embedded charts. Standard LLM document pipelines often break in three places:

1. **Unsafe Ingestion & Lost Provenance:** Treating attachments blindly without malware gating, losing duplicate MIME occurrence metadata, or failing mid-pipeline without idempotent recovery.
2. **Table & OCR Corruption:** Flattening accounting blanks (`[EMPTY]`), OCR failures (`[MISSING]`), numeric `0`, dashes (`-`), and negative accounting parentheses `(181,784)` so downstream answers silently invert signs or invent values.
3. **Unverified Arithmetic:** Letting an LLM add or subtract financial numbers without verifying operand signs, currencies (`£`, `$`, `€`), units (`m`, `bn`, `k`, `'000`, `%`), reporting periods, or citations.

This backend separates deterministic extraction, vector storage, arithmetic computation, and citation grounding from natural-language generation.

---

## 3. Key Features

- **Multi-EML Batch Ingestion & Deduplication:** Accepts 1–20 `.eml` files per request (max 60 MB each), records canonical `Email` entities plus per-upload `EmailUploadOccurrence` audit rows, and deduplicates identical `.eml` and PDF SHA-256 hashes per tenant/owner scope.
- **Multi-Stage Security Gating:** Validates RFC822 headers/extensions, scans both EML containers and extracted attachments with ClamAV (`clamscan.exe`), runs separate PyMuPDF structural/encryption checks, isolates quarantined vs. approved storage (`resolveSafePath()`), and blocks path traversal.
- **Hybrid Python PDF Pipeline:** Classifies digital, scanned, mixed, blank, and decorative pages; corrects rotation/skew; extracts narrative blocks, digital and scanned/financial tables (with targeted note-column and OCR recovery), charts, and embedded images.
- **Deterministic Semantic Chunking:** Sentence-aware prose splitting with abbreviation/decimal/parenthesis protection, bounded table chunks (max 20 rows, 4,200 chars, 1,600 estimated tokens) repeating headers across slices, and `validate_chunks()` provenance checks.
- **768-D Vector Storage & Hybrid RAG:** Generates 768-dimensional embeddings via local Ollama (`nomic-embed-text`, default active `.env` configuration) or Google Gemini (`gemini-embedding-001`), combines pgvector cosine similarity (`<=>`) and dual (`english` + `simple`) PostgreSQL full-text search with Reciprocal Rank Fusion (`RRF_K = 60`), and expands complementary sibling table slices for multi-metric queries.
- **Deterministic Financial Calculator & Citation Verification:** Validates `[S#]` inline citations against context sources, distinguishes direct vs. deterministically computed vs. ungrounded numbers, and surfaces Gemini quota exhaustion honestly (`generationUnavailable: true`, `isVerified: false`) without fabricating answers.
- **Resilient BullMQ Processing:** Four dedicated Redis-backed queues (`email-processing`, `attachment-security`, `pdf-extraction`, `embedding-generation`) backed by PostgreSQL `ProcessingJob` idempotency and automatic synchronous fallback when Redis is unavailable.

---

## 4. Technology Stack

| Component | Technologies / Versions |
| --- | --- |
| **API Server** | Node.js (TypeScript `^5.9.3`), Express `^5.3.0`, Zod `^4.6.7`, Multer `^2.5.0`, Helmet `^8.3.1`, CORS |
| **Database & Vector Store** | PostgreSQL with `pgvector` (`vector(768)`), Prisma ORM `^6.19.0`, `pg` `^8.16.3` |
| **Queues & Workers** | BullMQ `^5.0.0`, `ioredis` `^5.0.0` (Redis) |
| **Email & Security** | `mailparser` `^3.15.4`, `file-type` `^21.0.0`, ClamAV (`clamscan.exe`) |
| **PDF / OCR / Vision (Python)** | Python (`venv`), `pymupdf>=1.24.0`, `pytesseract>=0.3.13` (Tesseract OCR), `opencv-python>=4.10.0`, `pillow>=10.4.0`, `numpy>=1.26.0` |
| **Embeddings & AI Models** | Ollama (`/api/embed` with `nomic-embed-text`, optional experimental `qwen2.5:3b` / `qwen3.5:4b`), Google GenAI SDK (`@google/genai` `^3.9.0`, default `gemini-3.8-flash`) |

---

## 5. System Architecture

```mermaid
flowchart LR
    Client["Client / Vite Frontend"] -->|HTTP /api/*| Express["Express API + Auth Scope Middleware"]

    subgraph Storage["PostgreSQL + Local Filesystem"]
        PG["PostgreSQL + pgvector(768) + tsvector"]
        Quarantine["Quarantine Storage (EML + Raw Attachments)"]
        Approved["Approved Storage (Clean PDFs + Chart/Image Assets)"]
    end

    subgraph Queues["Redis + BullMQ Workers (concurrency=1)"]
        Q1["email-processing"]
        Q2["attachment-security"]
        Q3["pdf-extraction"]
        Q4["embedding-generation"]
    end

    Express --> PG
    Express --> Quarantine
    Express -->|Redis up| Q1
    Express -->|sync=true or Redis down| Sync["Synchronous Pipeline Fallback"]

    Q1 --> Q2 --> Q3 --> Q4
    Q2 --> ClamAV["ClamAV (clamscan.exe)"]
    Q2 -->|CLEAN + Valid PDF| Approved
    Q3 --> Python["Python Extraction CLI (main.py)"]
    Python --> PG
    Q4 --> Ollama["Ollama (/api/embed) or Gemini"]
    Ollama --> PG

    Express -->|POST /api/questions/ask| RAG["Hybrid Search + Reranking + Calculator + Verification"]
    RAG --> PG
    RAG --> Gemini["Google Gemini API (Rerank / Generate / Verify)"]
```

---

## 6. Backend Folder Structure

```text
backend/
├── package.json
├── tsconfig.json
├── prisma.config.ts
├── .env.example
├── Dockerfile
├── prisma/
│   ├── schema.prisma                  # Email, EmailUploadOccurrence, Attachment, Document, Pages, Chunks, Tables, Charts, Images, Jobs
│   └── migrations/                    # 11 Prisma SQL migrations
├── local-reranker/                    # Standalone Python FastAPI FastEmbed CPU reranker sidecar (port 8001)
│   ├── app/                           # main.py, reranker.py, config.py, schemas.py
│   ├── scripts/                       # test_reranker.py
│   └── requirements.txt
├── scripts/                           # Operational, migration, backup, benchmark, and isolated E2E scripts
│   ├── backup-gemini-embeddings.ts
│   ├── migrate-gemini-to-ollama.ts
│   ├── rollback-gemini-embeddings.ts
│   ├── verify-ollama-migration.ts
│   ├── test-gemini-connection.ts
│   └── test-phase4-e2e-complete.ts
├── tests/
│   ├── unit/                          # 14 TypeScript node:test suites + 5 Python unit test files
│   ├── integration/                   # test_api_and_security.ts, test_bullmq_redis.ts
│   └── e2e/                           # test_e2e_hmt_workflow.ts
└── src/
    ├── app.ts                         # Express app, Helmet/CORS/JSON middleware, /api routes & /api/health
    ├── server.ts                      # DB connect, BullMQ worker startup, HTTP listen, graceful shutdown
    ├── config/                        # env.ts, database.ts, redis.ts, gemini.ts, storage.ts, cloudinary.ts
    ├── controllers/                   # email.controller.ts, document.controller.ts, question.controller.ts
    ├── middlewares/                   # auth.middleware.ts, upload.middleware.ts, error.middleware.ts, validation.middleware.ts
    ├── queues/                        # queue.ts, email.queue.ts, security.queue.ts, document.queue.ts, embedding.queue.ts, indexing.queue.ts
    ├── repositories/                  # document.repository.ts, email.repository.ts, attachment.repository.ts, chunk.repository.ts, processing.repository.ts
    ├── routes/                        # email.routes.ts, document.routes.ts, question.routes.ts
    ├── services/
    │   ├── ai/                        # question-answering, context-builder, answer-generation, answer-verification, financial-calculator, experimental Ollama Q&A/rerank
    │   ├── attachment/                # attachment-integrity.service.ts
    │   ├── document/                  # document-processing.service.ts, document-inventory.service.ts
    │   ├── email/                     # email-upload.service.ts, email-parser.service.ts, attachment-extraction.service.ts
    │   ├── embedding/                 # embedding.service.ts, ollama-embedding.service.ts, vector.service.ts, migration & guard services
    │   ├── retrieval/                 # vector-search, keyword-search, hybrid-search, fastembed-reranking, reranking, fallback-reranking
    │   ├── security/                  # attachment-security.service.ts, clamav.service.ts, file-hash.service.ts, file-validation.service.ts
    │   └── storage/                   # quarantine.service.ts, attachment-quarantine.service.ts, approved-storage.service.ts
    ├── validators/                    # question.validator.ts (Zod schema)
    ├── utils/                         # api-error.ts, eml-validator.ts
    ├── workers/                       # BullMQ workers/processors + Python child-process bridge
    └── python/document-processing/    # main.py, pdf_validate.py, extraction/, ocr/, tables/, charts/, reconstruction/
```

---

## 7. Application Execution Workflow

1. **Startup (`src/server.ts`):** Loads `.env`, connects Prisma to PostgreSQL, starts the four BullMQ workers if Redis responds (`startBullMQWorkersIfAvailable()`), and binds Express on `PORT` (default `3000`).
2. **Email Upload (`POST /api/emails/upload`):** Accepts `.eml` file(s) in memory, checks extension/size/RFC822 structure, writes EML bytes to quarantine, scans the EML via ClamAV, creates canonical `Email` + `EmailUploadOccurrence` rows (recovering safely on concurrent duplicate SHA-256 uploads), and optionally enqueues `email-processing` jobs (`autoProcess=true` when Redis is up).
3. **Attachment & Document Processing:** Either BullMQ chains `email-processing` → `attachment-security` → `pdf-extraction` (`Document` extraction + embedding generation), or `POST /api/emails/:id/process?sync=true` (or Redis unavailable fallback) runs `processEmailEndToEnd()` synchronously.
4. **Question Answering (`POST /api/questions/ask`):** Enforces tenant/owner access, verifies vector provider consistency (`assertVectorRetrievalReady`), retrieves top candidates via hybrid pgvector + PostgreSQL full-text search, reranks candidates, builds bounded `[S#]` source context, runs Gemini generation + verification + deterministic calculator checks, and returns grounded answers and citations.

---

## 8. Email Ingestion Pipeline

```mermaid
flowchart TD
    Upload["POST /api/emails/upload (.eml multipart)"] --> Validate["validateEmlFile(): extension, non-empty, RFC headers"]
    Validate --> Hash["Compute SHA-256 & store temp EML in quarantine"]
    Hash --> ScanEML["ClamAV scanFileWithClamAV()"]
    ScanEML -->|INFECTED / ERROR| RejectEML["Unlink temp EML -> Reject item (HTTP 422 / 207)"]
    ScanEML -->|CLEAN| UpsertEmail["Upsert canonical Email (tenantId, ownerId, fileHash) + EmailUploadOccurrence"]
    UpsertEmail -->|autoProcess=true & Redis up| EnqueueEmail["Enqueue email-processing job"]
    EnqueueEmail --> Parse["email.processor.ts -> parseEmlFile() + extractAttachmentsFromEmail()"]
    Parse --> FanOut["Assign sequential attachmentIndex -> Enqueue attachment-security jobs"]
```

- Canonical email deduplication is scoped to `(tenantId, ownerId, fileHash)` while every submission records a distinct `EmailUploadOccurrence` referencing an optional `batchId`.
- Concurrency conflicts (`P2002`) during simultaneous duplicate uploads retry up to 3 attempts and link cleanly to the existing canonical `Email`.
- Attachment occurrence extraction preserves identical PDF payloads appearing multiple times in one email via unique `(emailId, attachmentIndex)` indexes.

---

## 9. Attachment Validation and Security

Every extracted attachment enters `quarantine/attachments/` first and passes three sequential gates in `src/services/security/attachment-security.service.ts`:

1. **SHA-256 & File Type Signature Integrity:** Verifies bytes, size, and true magic-byte signature (`file-type`) rather than trusting declared email headers.
2. **ClamAV Malware Scan (`src/services/security/clamav.service.ts`):** Invokes `CLAMSCAN_PATH --no-summary` (`C:\Program Files\ClamAV\clamscan.exe` by default) on **all** attachments (PDF and non-PDF). Exit `0` = `CLEAN`, exit `1` = `INFECTED`, non-0/1 = `ERROR`. Infected or errored attachments stay out of approved storage and receive `approvalStatus: "REJECTED"`.
3. **Separate Structural PDF Validation (`pdf_validate.py`):** Distinguishes valid PDFs, encrypted PDFs (`ENCRYPTED_PDF`), corrupted PDFs (`CORRUPTED_PDF`), and benign non-PDF attachments (`notes.txt` gets `scanStatus: "CLEAN"` and `approvalStatus: "REJECTED"` for PDF extraction).

Approved PDFs are promoted into `approved/documents/` and linked via composite foreign keys `(documentId, documentTenantId, documentOwnerId)` referencing `Document(id, tenantId, ownerId)` so cross-tenant/owner document linking is impossible at both application and SQL constraint levels.

---

## 10. PDF Processing Pipeline

Node.js invokes `src/python/document-processing/main.py` via `python-runner.service.ts` (`bridge.worker.ts`) using `PYTHON_BIN`:

```mermaid
flowchart TD
    PDF["Approved PDF File"] --> Inspect["pdf_inspector.py: dynamic page tree, text blocks, images, drawings"]
    Inspect --> Classify["page_classifier.py: digital / scanned / mixed / blank / decorative + financial signal"]
    Classify --> Route{"Routing Mode"}
    Route -->|Digital| Native["PyMuPDF text, digital_table_extractor (find_tables), charts, images"]
    Route -->|Scanned / Rotated| ScanOCR["render_page (300 DPI) + normalize orientation/skew + Tesseract OCR"]
    Route -->|Mixed / Hybrid| Hybrid["Native digital text + region-level OCR avoiding duplicate extraction"]
    ScanOCR --> Tables["financial_table_pipeline.py + scanned general tables"]
    Hybrid --> Tables
    Native --> Reconstruct["document_reconstructor.py -> ordered Page JSON"]
    Tables --> Reconstruct
    Reconstruct --> Chunk["semantic_chunker.py -> chunk_reconstructed_document() + validate_chunks()"]
    Chunk --> Persist["document.repository.ts -> persistDocumentExtraction()"]
```

- Supports partial or selective page reprocessing (`--pages 1,5,143-145`) and cleans up stale extracted tables, rows, charts, images, and chunks idempotently on re-runs.
- Extracted chart PNGs and embedded images are saved under `approved/extracted/` and persisted as `ExtractedChart` / `ExtractedImage` rows with bounding boxes and SHA-256 hashes.

---

## 11. OCR and Table Extraction

Python modules under `src/python/document-processing/` handle complex financial and general layouts:

- **Rotation & Preprocessing (`ocr/`):** Orientation/skew detection, grayscale preprocessing, adaptive scaling, and targeted Tesseract PSM (`3`, `6`, `7`, `8`, `10`).
- **Financial Table Reconstruction (`tables/`):**
  - `column_detection.py` and `row_grouping.py`: Dynamic column boundary and visual/logical row clustering with override support.
  - `note_column_detection.py` & `note_row_association.py`: Automatic note-column band detection, dotted numeric references (e.g., `12.2`), textual references (e.g., `SoCTE`), and Y-coordinate row association with provenance metadata.
  - `dash_detection.py`: OpenCV dash placeholder detection mapped dynamically to row/column coordinates.
  - `financial_ocr_recovery.py`: Targeted secondary OCR recovery for empty cells and unbalanced accounting parentheses while preserving all original OCR evidence and `[MISSING]` flags when evidence is insufficient.
  - `table_validation.py`: Preserves explicit distinctions among `[EMPTY]`, `[MISSING]`, numeric `0`, and `-`.
- **Non-Financial Tables (`digital_table_extractor.py`):** Extracts multiple independent digital tables per page using PyMuPDF `find_tables()` and scanned general tables while keeping general and financial validation distinct.

---

## 12. Semantic Chunking and Provenance

Implemented in `src/python/document-processing/reconstruction/semantic_chunker.py`:

- **Narrative Chunking:** `split_sentences_deterministic()` splits prose while protecting abbreviations (`e.g.`, `ltd.`, `h.m.`, months, refs), decimals, and parenthetical clauses. Small fragments are coalesced within the same page/section up to `DEFAULT_MAX_NARRATIVE_CHARS = 1100` (without merging unrelated sections or crossing pages).
- **Table Chunking:** Caps table chunks to `DEFAULT_MAX_TABLE_ROWS_PER_CHUNK = 20`, `DEFAULT_MAX_TABLE_CHARS = 4200`, and `DEFAULT_MAX_CHUNK_TOKEN_BUDGET = 1600` (using conservative character/word multipliers to avoid embedding context overflow). Repeats headers across multi-slice tables and preserves `table_id`, `table_type`, `[EMPTY]`, `[MISSING]`, `0`, and `-`.
- **Charts & Images:** Produces dedicated `CHART` / `IMAGE` chunks with `chartKey`/`imageKey`, title/axes/legends/labels, and page bounding boxes.
- **Validation (`validate_chunks()`):** Checks empty content, duplicate SHA-256 `content_hash`, document/page provenance, missing `table_id`, coordinates, and token budgets. Empty chunks are dropped cleanly before persistence.

---

## 13. Embedding Generation

```mermaid
flowchart LR
    Chunks["DocumentChunk (PENDING / FAILED / stale PROCESSING)"] --> Worker["embedding-generation Worker or generatePendingEmbeddingsForDocument()"]
    Worker --> Provider{"EMBEDDING_PROVIDER"}
    Provider -->|ollama| Ollama["POST /api/embed (nomic-embed-text, batch=5, prefix='search_document: ', truncate=false)"]
    Provider -->|gemini| Gemini["Gemini gemini-embedding-001 (768-D)"]
    Ollama --> Validate["validateVector(): finite floats, len=768"]
    Gemini --> Validate
    Validate --> Persist["storeEmbeddingsBatch(): atomic SQL update -> embedding::vector + COMPLETED + metadata provenance"]
```

- **Local Ollama Implementation (`src/services/embedding/ollama-embedding.service.ts`):** Adds `search_document:` for document chunks and `search_query:` for RAG queries without duplicating prefixes, sets `truncate: false`, validates exact batch count and `768` dimensions, retries HTTP `5xx` and transient network failures, and isolates HTTP `400` context-length overflow items per chunk instead of losing an entire batch (`document-processing.service.ts`).
- **Extraction Preservation:** If embedding fails after Python extraction finishes, extraction status stays `COMPLETED` so retries re-run only pending/failed chunk embeddings rather than re-running expensive OCR.
- **Migration & Backup Tooling:** Includes verified PostgreSQL backup (`DocumentChunkEmbeddingBackup`), corpus locking in Redis, and rollback scripts (`scripts/backup-gemini-embeddings.ts`, `migrate-gemini-to-ollama.ts`, `rollback-gemini-embeddings.ts`, `verify-ollama-migration.ts`).

---

## 14. Vector Database and pgvector

- `DocumentChunk.embedding` is stored as `Unsupported("vector(768)")?` in Prisma (`prisma/schema.prisma`).
- Cosine distance queries execute in `src/services/retrieval/vector-search.service.ts` via `dc."embedding" <=> ${vectorString}::vector`.
- **Retrieval Consistency Guard (`assertVectorRetrievalReady`):** Blocks vector retrieval with `HTTP 503` if `RETRIEVAL_PAUSED` / Redis migration locks are active, if mixed embedding providers exist within the queried scope, or if `EMBEDDING_PROVIDER` does not match the stored vector metadata provider (`"ollama"` vs. `"gemini"`).

---

## 15. RAG Architecture

```mermaid
flowchart TD
    Q["POST /api/questions/ask"] --> Auth["Enforce actor tenantId/ownerId & verify documentId scope (HTTP 403 on mismatch)"]
    Auth --> Hybrid["hybridSearch()"]
    Hybrid --> Vec["pgvector Cosine Similarity (top 20)"]
    Hybrid --> Kw["PostgreSQL Dual tsvector: english + simple (top 20)"]
    Vec --> RRF["Reciprocal Rank Fusion (RRF_K = 60) + quantitative/chart boosts"]
    Kw --> RRF
    RRF --> Sibling["Multi-metric detection & sibling table slice expansion"]
    Sibling --> Rerank{"Gemini Rerank (gemini-2.5/3.8)"}
    Rerank -->|Success| Context["buildContext(): format [S1]..[Sn]"]
    Rerank -->|HTTP 429 / 503| FallbackRerank["fallbackRerankChunks(): preserve hybrid RRF order"]
    FallbackRerank --> Context
    Context --> Gen["AI Answer Generation & Deterministic Verification"]
```

- **Dual Keyword Search (`keyword-search.service.ts`):** Combines `'english'` stemming and `'simple'` exact matching (`0.5` weight) so dotted notes (`12.2`), accounting codes (`SoCTE`), and fiscal strings (`2024-25`) match reliably.
- **Multi-Metric Table Expansion (`hybrid-search.service.ts`):** Detects compound questions asking for multiple financial metrics (e.g., total assets + current liabilities + taxpayers' equity) and pulls missing sibling `FINANCIAL_TABLE` / non-financial table slices from the same table so multi-chunk tables aren't truncated at candidate recall time.

---

## 16. AI Answer Generation

Implemented in `src/services/ai/question-answering.service.ts` and `answer-generation.service.ts`:

- Primary generation uses `@google/genai` (`DEFAULT_GENERATION_MODEL`, defaulting to `gemini-3.8-flash` unless overridden via `GEMINI_GENERATION_MODEL`).
- When Gemini returns `429` (quota exhausted) or `503` (unavailable):
  - If `QA_ALLOW_OLLAMA_FALLBACK=true` (or `allowOllamaFallback: true`), it falls back to local Ollama (`ollama-answer-generation.test-service.ts`).
  - Otherwise (default production-safe behavior), it returns `HTTP 200` with `generationUnavailable: true`, `answerProvider: "unavailable"`, `isVerified: false`, `isCitationValid: false`, and all retrieved `[S#]` source snippets intact so evidence remains inspectable.
- Experimental standalone Ollama (`qwen2.5:3b` and `qwen3.5:4b`) and deterministic table-answering test services also exist under `src/services/ai/*test-service.ts` and `scripts/test-*` for offline benchmarking.

---

## 17. Financial Data Extraction and Calculation Verification

`src/services/ai/financial-calculator.service.ts` and `src/services/ai/answer-verification.service.ts` implement precision accounting verification:

- **Scaled-Decimal Fixed-Point Arithmetic:** Avoids IEEE-754 floating-point drift using `BigInt` scaled decimals and accounting parenthesis formatting (e.g., `-192343` → `£(192,343)m`).
- **Sign, Currency, Unit & Metadata Enforcement:** Parses negative signs, `(181,784)` accounting parentheses, symbols (`£`, `$`, `€`), units (`m`, `bn`, `k`, `'000`, `%`), reporting periods, and entities. Sign inversions, mismatched currencies/units/periods/entities, missing rows, `[EMPTY]`/`[MISSING]` operands, and ambiguous columns are rejected cleanly.
- **Numerical Grounding Audit (`numericalGrounding`):** Classifies every figure in a generated answer as:
  - `directFigures`: Directly matched in retrieved `[S#]` chunks.
  - `derivedFigures`: Verified through deterministic calculator operations (`verifiedCalculations`).
  - `ungroundedFigures`: Any figure lacking direct or calculated provenance (automatically fails `isVerified`).

---

## 18. Citation Validation

`answer-verification.service.ts` enforces strict citation integrity:

- Parses inline `[S1]`, `[S2]` markers from generated answers (`validateCitations()`).
- Rejects fabricated source tags such as `[S99]` that do not map to `context.sources`.
- Pairs LLM/evidence verification with `isCitationValid`, `isVerified`, and `insufficientEvidence` flags, refusing to verify answers when citations are missing, invalid, or numerically ungrounded.

---

## 19. Background Processing with BullMQ

Configured across `src/queues/` and `src/workers/`:

| Queue Name | Worker File | Concurrency | Lock Duration | Retries / Backoff |
| --- | --- | --- | --- | --- |
| `email-processing` | `email.worker.ts` | `1` | `120,000 ms` | `3` attempts, `2000 ms` exponential |
| `attachment-security` | `security.worker.ts` | `1` | `180,000 ms` | `3` attempts, `2000 ms` exponential |
| `pdf-extraction` | `bridge.worker.ts` | `1` | `180,000 ms` | `3` attempts, `2000 ms` exponential |
| `embedding-generation` | `embedding.worker.ts` | `1` | `300,000 ms` | `3` attempts, `2000 ms` exponential |

- Every job tracks idempotency and state in PostgreSQL `ProcessingJob` (`QUEUED`, `RUNNING`, `COMPLETED`, `FAILED`) keyed by `idempotencyKey`.
- Intermediate BullMQ failures use `isFinalJobAttempt()` + `markJobRetryPending()` (preserving `QUEUED` during retries and avoiding premature `FAILED` states); terminal failures call `markJobFailed()`.
- Duplicate enqueues never downgrade `COMPLETED` or `RUNNING` jobs back to `QUEUED`.

---

## 20. Database Architecture

Core Prisma models in `prisma/schema.prisma` (across 11 migrations):

- **Ingestion & Ownership:** `Email`, `EmailUploadOccurrence`, `Attachment`, `Document` — enforced by composite unique keys `([id, tenantId, ownerId])` and composite foreign keys ensuring attachments and originating documents share identical `(tenantId, ownerId)`.
- **Extraction & Search:** `DocumentPage`, `DocumentChunk` (`vector(768)` column + metadata provenance), `ExtractedTable`, `ExtractedTableRow`, `ExtractedChart`, `ExtractedImage`.
- **Execution Tracking:** `ProcessingJob` (`ProcessingJobType`, `ProcessingJobStatus`).
- **Deletion Safety:** `deleteEmailSafely()` in `document.repository.ts` checks remaining attachment references before deleting canonical shared `Document` rows so removing one duplicate email does not break documents referenced by another email.

---

## 21. API Documentation

Mounted in `src/app.ts` (`http://localhost:3000` by default). All `/api/emails`, `/api/documents`, and `/api/questions` routes attach `attachAuthenticatedActor`.

### System Health

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Returns `{ success: true, message, environment }`. |

### Emails (`/api/emails`)

| Method | Route | Purpose |
| --- | --- | --- |
| `POST` | `/api/emails/upload` | Upload single (`email` field) or batch (`emails` field, up to 20 `.eml` files, 60 MB each). Optional `?autoProcess=true`. Returns `201`, `207` (partial failure), or `422` (all failed). |
| `GET` | `/api/emails` | List emails scoped to actor `(tenantId, ownerId)` with attachments and upload occurrences. |
| `GET` | `/api/emails/:id` | Fetch single scoped email with headers, body text, upload occurrences, attachments, and linked documents. |
| `POST` | `/api/emails/:id/process` | Trigger processing. Uses BullMQ (`202`) when Redis is up unless `?sync=true` (`200`). Optional JSON body `{ "pages": "1,143-144" }`. |
| `DELETE` | `/api/emails/:id` | Delete scoped email and unreferenced canonical documents safely. |

### Documents (`/api/documents`)

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/api/documents` | List canonical documents scoped to actor (`legacy:unscoped` excluded in local operator mode) with page/table/chart/image/chunk counts. |
| `GET` | `/api/documents/:id` | Document metadata, originating attachment, and page summaries. (`404` outside actor scope.) |
| `GET` | `/api/documents/:id/status` | Document status plus grouped `pageStats`, `chunkStats`, and recent `ProcessingJob` history. |
| `GET` | `/api/documents/:id/extraction` | Structured extraction for all pages or `?page=N` (pages, tables + rows, charts, images). |
| `GET` | `/api/documents/:id/file` | Streams approved PDF inline with `Accept-Ranges: bytes` (`200` / `206` / `416`), `X-Content-Type-Options: nosniff`, and root containment check. |
| `GET` | `/api/documents/:id/assets/:assetType/:key` | Streams extracted `chart` or `image` PNG/JPEG verified against the document ID and `STORAGE_ROOT` bounds. |
| `POST` | `/api/documents/:id/retry` | Re-queues extraction (`202` BullMQ) or runs synchronously (`?sync=true`). Optional `{ "pages": "..." }`. |

### Question Answering (`/api/questions`)

| Method | Route | Purpose |
| --- | --- | --- |
| `POST` | `/api/questions/ask` | Executes hybrid search, reranking, answer generation, financial calculation checks, and citation validation. |

**Example Request (`POST /api/questions/ask`):**

```json
{
  "question": "What were total assets and cash reserve in 2025?",
  "documentId": "3a36b180-1005-4108-8c82-96bbd3afe264",
  "contentType": "FINANCIAL_TABLE",
  "pageNumber": 2,
  "maxContextChunks": 5
}
```

- `documentId` (UUID), `contentType` (`NARRATIVE | FINANCIAL_TABLE | CHART | IMAGE`), `pageNumber` (`1..2000`), and `maxContextChunks` (`1..20`) are all optional (`src/validators/question.validator.ts`).
- Supplying a `documentId` outside the caller's `(tenantId, ownerId)` scope returns `HTTP 403`.

*(Note: Empty placeholder files `src/routes/query.routes.ts` and `src/controllers/query.controller.ts` exist in the repository but are not mounted in `src/app.ts`.)*

---

## 22. Environment Variables

Configure via `.env` (never commit secrets). Example placeholders:

```dotenv
# Database
DATABASE_URL="postgresql://postgres:your_password@localhost:5432/email_answer_intelligence?schema=public"

# Server & CORS
PORT=3000
NODE_ENV=development
FRONTEND_ORIGIN="http://localhost:5173"
# FRONTEND_URL="http://localhost:5173"

# Auth / Operator Mode (false = single-user local:org / local:operator)
REQUIRE_AUTH=false
# AUTH_TOKEN_SECRET="replace-with-strong-hmac-secret-when-REQUIRE_AUTH-is-true"

# Storage & External Binaries
# STORAGE_ROOT="./storage"
# CLAMSCAN_PATH="C:\\Program Files\\ClamAV\\clamscan.exe"
# PYTHON_BIN="./src/python/document-processing/venv/Scripts/python.exe"
# PYTHON_EXTRACTION_TIMEOUT_MS=600000

# Redis / BullMQ
REDIS_URL="redis://127.0.0.1:6379/0"
# Or REDIS_HOST / REDIS_PORT / REDIS_DB / REDIS_USERNAME / REDIS_PASSWORD

# Embeddings
EMBEDDING_PROVIDER=ollama
OLLAMA_URL="http://localhost:11434"
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
OLLAMA_EMBEDDING_DIMENSIONS=768
OLLAMA_EMBEDDING_BATCH_SIZE=5
OLLAMA_EMBEDDING_TIMEOUT_MS=60000

# Gemini API (Reranking, Answer Generation & Evidence Verification)
GEMINI_API_KEY="your-gemini-api-key"
GEMINI_GENERATION_MODEL=gemini-3.8-flash
# GEMINI_RERANK_MODEL=gemini-3.8-flash
# GEMINI_VERIFICATION_MODEL=gemini-3.8-flash
# GEMINI_EMBEDDING_MODEL=gemini-embedding-001
# GEMINI_EMBEDDING_DIMENSIONS=768

# Local FastEmbed Reranker Sidecar (Primary Reranking)
RERANK_PROVIDER=fastembed
LOCAL_RERANKER_URL=http://127.0.0.1:8001
LOCAL_RERANKER_TIMEOUT_MS=15000

# Optional Answer Generation & Experimental Ollama Overrides
# QA_ALLOW_OLLAMA_FALLBACK=false
# RETRIEVAL_PAUSED=false
```

*(Note: `src/config/env.ts` parses `REDIS_URL` before standalone `REDIS_DB`; always update the DB suffix inside `REDIS_URL` when targeting a non-zero Redis DB.)*

---

## 23. Installation and Setup

### 1. System Prerequisites

- **Node.js** v20+ (verified on v24) & **npm**
- **Python** 3.11+
- **PostgreSQL** with **`pgvector`** extension installed
- **Redis** (local Linux/WSL2 Ubuntu or Docker)
- **Tesseract OCR** (`tesseract` binary in `PATH`)
- **ClamAV** (`clamscan.exe`, default `C:\Program Files\ClamAV\clamscan.exe`) with up-to-date virus definitions
- **Ollama** (if `EMBEDDING_PROVIDER=ollama`)

### 2. Node.js Dependencies & Prisma

```bash
cd backend
npm install
npm run db:generate
```

### 3. Database & `pgvector` Extension

Ensure the `vector` extension is enabled in your target PostgreSQL database, then apply migrations:

```bash
npm run db:deploy
```

### 4. Python Virtual Environments

Document processing worker environment:

```powershell
cd src/python/document-processing
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Local FastEmbed reranker sidecar environment (`backend/local-reranker/`):

```powershell
cd backend/local-reranker
py -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 5. Ollama Model

```bash
ollama pull nomic-embed-text
```

---

## 24. Running the Backend Locally

1. Start PostgreSQL, Redis, and Ollama.
2. Ensure `.env` is configured (with `REQUIRE_AUTH=false` for local operator mode with the frontend, and `RERANK_PROVIDER=fastembed`, `LOCAL_RERANKER_URL=http://127.0.0.1:8001`).
3. Start the standalone FastEmbed Python sidecar (separate process on port `8001`; if stopped, the backend automatically uses `fallbackRerankChunks()`):

```powershell
cd backend/local-reranker
.\venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8001
```

4. Start the Node.js API server (which automatically starts all four BullMQ workers when Redis is reachable):

```bash
cd backend
npm run dev
```

For production execution:

```bash
npm run build
npm start
```

---

## 25. Running Workers

`src/server.ts` calls `startBullMQWorkersIfAvailable()`, running `email-processing`, `attachment-security`, `pdf-extraction`, and `embedding-generation` workers in-process alongside Express (concurrency `1` per queue).

- If Redis is temporarily unavailable, the API logs a warning and continues running; `POST /api/emails/:id/process` automatically falls back to synchronous processing.
- Queue workers close cleanly on `SIGINT` / `SIGTERM`.

---

## 26. Testing

Existing test suites live in `tests/unit/`, `tests/integration/`, `tests/e2e/`, and `scripts/`:

| Check / Suite | Scope | Latest Verified Result |
| --- | --- | --- |
| `npm run build` | TypeScript compilation (`tsc -p tsconfig.json`) | **PASS** (exit `0`) |
| `tests/unit/test_*.ts` (`14` suites) | Validators, security/path containment, multi-EML parsing, batch embeddings, Ollama/Qwen3.5 mocks, calculator, citations, RAG integration, BullMQ retry logic, Document APIs | **PASS (`67/67` tests, `0` failed)** |
| `node --import tsx scripts/test-phase4-e2e-complete.ts` | Isolated E2E Scenarios **A–N** (Postgres `email_intelligence_phase4_test`, Redis DB `5`, temp storage, live BullMQ, live ClamAV + EICAR, Python extraction, Ollama 768-D vectors, Q&A, scope isolation) | **PASS (`14/14` scenarios)** |
| Production Vector Integrity (Phase 4 PostgreSQL digest audit) | `Financial.pdf` (`254` pages, `1,059` chunks) + `test-document.pdf` (`1` chunk) | **PASS (`1,060` active + `1,060` backup vectors byte-identical)** |

Run backend build and all 14 TypeScript unit suites locally (PowerShell):

```powershell
npm run build
Get-ChildItem tests/unit/test_*.ts | Sort-Object Name | ForEach-Object { node --import tsx $_.FullName; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } }
```

*(Other isolated scripts include Python unit tests in `tests/unit/test_*.py`, `npm run test:gemini`, and `scripts/test-phase25-e2e-isolated.ts`.)*

---

## 27. Security Considerations

- **Authoritative Server Identity:** `auth.middleware.ts` never trusts client-supplied `tenantId` or `ownerId` headers/body fields. Signed HMAC bearer tokens are required when `REQUIRE_AUTH=true`.
- **Legacy Corpus Isolation:** Documents imported earlier under `legacy:unscoped` are blocked from local operator endpoints (`/api/documents` returns `404` / omits them; `/api/questions/ask` returns `403`).
- **Path Containment & Safe Streaming:** `resolveSafePath()` and `resolveVerifiedFileWithinRoot()` strictly confine PDF and asset streaming to `STORAGE_ROOT` subdirectories and set `X-Content-Type-Options: nosniff`.
- **Fail-Closed Malware Gate:** ClamAV runs on every `.eml` upload and every extracted attachment; errors fail closed (`REJECTED`) rather than promoting unverified files.

---

## 28. Current Limitations and Future Improvements

- **Browser E2E Not Yet Executed:** Full frontend-to-backend interactive Chrome E2E verification was skipped during Phase 4 because Chrome remote debugging (`DevToolsActivePort`) was unavailable; backend API contracts covering those workflows passed all `14/14` backend E2E scenarios.
- **Orphan Physical Cleanup on Email Delete:** `deleteEmailSafely()` deletes database rows cleanly when references reach zero, while physical attachment/extracted files on disk are not yet garbage-collected synchronously.
- **Gemini Free-Tier Quota Limits:** Reranking and answer generation default to Gemini (`gemini-3.8-flash`); under quota exhaustion, reranking falls back automatically while answer generation returns `generationUnavailable: true` unless `QA_ALLOW_OLLAMA_FALLBACK=true` is enabled.
- **CPU-Bound Local Inference & Concurrency:** Workers intentionally run at concurrency `1` for local CPU Ollama (`nomic-embed-text`) and Python OCR memory predictability; horizontal worker scaling and dedicated worker processes are straightforward future steps.
- **Placeholder Query Module & Root Scripts:** `src/routes/query.routes.ts`, `src/controllers/query.controller.ts`, and root-level prototype `.py` scripts (`crop_note_area.py`, `test_note_ocr.py`, `test_note_rows.py`) remain unmounted/legacy artifacts.
