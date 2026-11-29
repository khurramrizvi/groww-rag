# Architecture: Mutual Fund FAQ Assistant (RAG Demo)

Based on [PRD.md](PRD.md). Last revised 2026-11-29.

---

## 1. System at a Glance

There are two pipelines. The **offline ingestion pipeline** (Phases 1–3) builds the vector index once. The **online query pipeline** (Phase 4 + generation) serves each user question.

```mermaid
flowchart LR
  subgraph OFFLINE["Offline ingestion (run once / on refresh)"]
    S[sources.yaml<br/>approved URLs] --> L[Phase 1<br/>Loading]
    L --> RAW[(data/raw<br/>HTML · PDF · JSON)]
    RAW --> C[Phase 2<br/>Chunking]
    C --> CH[(data/chunks.jsonl)]
    CH --> E[Phase 3<br/>Embedding<br/>all-MiniLM-L6-v2]
    E --> DB[(ChromaDB<br/>persistent)]
  end

  subgraph ONLINE["Online query (per request)"]
    UI[Chat UI] --> API[FastAPI /api/ask]
    API --> G[Guardrails<br/>PII · intent]
    G -- advice / PII --> REF[Refusal template<br/>+ educational link]
    G -- factual --> R[Phase 4<br/>Retrieval]
    R --> DB
    R --> LLM[Groq<br/>qwen/qwen3.8-27b]
    LLM --> P[Post-processor<br/>≤3 sentences · citation · date]
    P --> UI
    REF --> UI
  end
```

## 2. Tech Stack

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.11+ | One language for all RAG phases |
| Loading | `httpx` + `BeautifulSoup`; `pypdf` for PDFs | Fetches static pages and factsheets / KIM / SID PDFs |
| Embedding | `sentence-transformers` / `all-MiniLM-L6-v2` (384-dim) | Required by PRD; runs locally on CPU |
| Vector DB | ChromaDB (`PersistentClient`, cosine distance) | Required by PRD; no server needed |
| LLM | Groq API, `qwen/qwen3.8-27b` | Required by PRD |
| Backend | FastAPI | Small JSON API; also serves the frontend |
| Frontend | Single-page HTML / CSS / JS (no framework) | Claude/ChatGPT-style chat layout; nothing to build |
| Config | `.env` (`GROQ_API_KEY`), `sources.yaml` | Keeps secrets and source list out of code |

## 3. Project Layout

Each RAG phase lives in its own module and has its own CLI command, so the demo can run and show phases one at a time.

```
RAG/
├── sources.yaml              # Approved URLs + metadata (scheme, doc type, publisher)
├── .env                      # GROQ_API_KEY (never committed)
├── data/
│   ├── raw/                  # Phase 1 output: fetched files + manifest.json
│   ├── chunks.jsonl          # Phase 2 output
│   └── chroma/               # Phase 3 output: persistent vector store
├── rag/
│   ├── phase1_loading.py
│   ├── phase2_chunking.py
│   ├── phase3_embedding.py
│   ├── phase4_retrieval.py
│   ├── generation.py         # Prompt + Groq call + post-processing
│   ├── guardrails.py         # PII detection, intent classification, refusals
│   └── config.py
├── app/
│   ├── main.py               # FastAPI: /api/ask, /api/health, static files
│   └── static/               # index.html, styles.css, app.js
└── scripts/
    └── ingest.py             # Runs phases 1→3: `python -m scripts.ingest --phase all|1|2|3`
```

## 4. Offline Pipeline

### Phase 1: Loading

**Input:** `sources.yaml`. **Output:** `data/raw/` + `manifest.json`.

```yaml
# sources.yaml (one entry per page)
- id: hdfc-elss
  url: https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth
  scheme: HDFC ELSS Tax Saver Fund
  category: ELSS
  publisher: groww
  doc_type: scheme_page
```

- Fetches **only** the URLs in `sources.yaml`. There is no crawler and no link following (PRD §4.1 crawl rule).
- Groww pages are rendered with Next.js. The loader first reads the embedded `__NEXT_DATA__` JSON, which holds the structured scheme facts (expense ratio, exit load, min SIP, benchmark, riskometer). If that is missing, it falls back to visible HTML text.
- PDFs (factsheets, KIM, SID) are saved as-is and parsed with `pypdf`.
- `manifest.json` records `id → {url, fetched_at, content_hash, status}` for each page. `fetched_at` supplies the "Last updated from sources" date.
- Rate limit: one request at a time with a short delay and a plain, generic User-Agent.

### Phase 2: Chunking

**Input:** `data/raw/`. **Output:** `data/chunks.jsonl`.

The strategy has two parts because the corpus has two kinds of content:

| Content | Strategy | Example chunk |
|---|---|---|
| **Structured facts** (scheme pages) | One **fact chunk** per field, written as a full sentence | "HDFC ELSS Tax Saver Fund Direct Plan Growth has an expense ratio of 0.xx%." |
| **Prose / PDFs** (KIM, SID, FAQs, guides) | Split on headings, then recursively into ~200-token chunks with ~40-token overlap | A section of the SID on exit load |

Why: `all-MiniLM-L6-v2` truncates input at 256 word-pieces, so chunks must stay short. Fact chunks also make the most common queries (expense ratio, exit load, min SIP) match very precisely.

Each chunk record:

```json
{
  "chunk_id": "hdfc-elss::expense_ratio",
  "text": "…",
  "source_id": "hdfc-elss",
  "source_url": "https://groww.in/…",
  "scheme": "HDFC ELSS Tax Saver Fund",
  "category": "ELSS",
  "doc_type": "scheme_page",
  "field": "expense_ratio",
  "fetched_at": "2026-11-29"
}
```

### Phase 3: Embedding

**Input:** `chunks.jsonl`. **Output:** ChromaDB collection `hdfc_mf_faq`.

- Encodes chunks in batches with `normalize_embeddings=True`.
- Upserts into Chroma using `chunk_id` as the ID, so re-running is idempotent.
- Stores all chunk fields (minus `text`) as Chroma metadata, which allows filtering by `scheme`, `doc_type`, and `field`.
- Prints a summary (chunks per source, vector count) for the demo.

## 5. Online Pipeline

### 5.1 Request flow

```
POST /api/ask {question}
   │
   ├─ 1. PII guard ──────────── match? → reject, store nothing, ask user to remove it
   ├─ 2. Intent classifier ──── advice?      → refusal + educational link
   │                            performance? → factsheet link, no numbers
   │                            factual      → continue
   ├─ 3. Scheme detection ───── alias match ("elss", "mid cap", "flexi") → metadata filter
   ├─ 4. Phase 4 Retrieval ──── top-k from Chroma (with filter if scheme found)
   ├─ 5. Relevance gate ─────── best score below threshold → "I couldn't find that in my sources" + AMC link
   ├─ 6. Generation (Groq) ──── grounded answer + chosen chunk_id
   └─ 7. Post-processor ─────── enforce rules → response
```

### 5.2 Guardrails (`guardrails.py`)

| Check | Method | Outcome |
|---|---|---|
| PII | Regex for PAN (`[A-Z]{5}[0-9]{4}[A-Z]`), Aadhaar (12 digits), phone (10 digits, optional +91), email, OTP-like codes near "OTP", account numbers (9–18 digits) | Request rejected **before** logging, retrieval, or the LLM call. Nothing is persisted. |
| Advice intent | Keyword rules ("should I", "buy", "sell", "better", "recommend", "best fund") + short LLM classification as a fallback | Polite refusal + AMFI investor-education link |
| Performance intent | Keywords ("returns", "CAGR", "performance", "compare returns") | Answer is a link to the official factsheet; no figures computed |

Refusal and performance responses use **fixed templates**, not the LLM, so they are always compliant.

### 5.3 Phase 4: Retrieval (`phase4_retrieval.py`)

- Embeds the query with the same MiniLM model.
- Queries Chroma for `k = 5`, adding `where={"scheme": …}` when a scheme was detected.
- If filtered results are weak, retries without the filter.
- Returns chunks with their scores and metadata. These are printed in debug mode to show the phase working in the demo.

### 5.4 Generation (`generation.py`)

The system prompt tells the model to:
- Answer **only** from the provided context, in at most 3 sentences.
- Give no advice, opinions, or return figures.
- Return JSON: `{"answer": "...", "source_chunk_id": "..."}`.
- Return `"answer": null` if the context doesn't contain the answer.

Settings: `temperature=0`. Any `<think>…</think>` reasoning text from the Qwen model is stripped before parsing.

### 5.5 Post-processor

The **code** attaches the citation and date, not the LLM. This means links can never be invented.

1. Look up `source_chunk_id` among the retrieved chunks. If it's not found, use the top-ranked chunk.
2. Cut the answer to its first 3 sentences.
3. Attach `source_url` from that chunk's metadata as the single citation.
4. Append `Last updated from sources: <fetched_at>`.

### 5.6 API contract

```json
// POST /api/ask
{ "question": "What is the exit load of HDFC Mid Cap Fund?" }

// 200 OK
{
  "type": "answer",            // answer | refusal | pii_rejected | not_found
  "answer": "…",
  "citation": { "title": "HDFC Mid Cap Fund Direct Growth", "url": "https://groww.in/…" },
  "last_updated": "2026-11-29"
}
```

The API is stateless. Conversation history stays in the browser only, so no question text is stored on the server.

## 6. Frontend

```
┌──────────────────────────────────────────────┐
│  HDFC MF FAQ Assistant     Facts-only. No    │  header
│                            investment advice.│
├──────────────────────────────────────────────┤
│                                              │
│   Welcome line                               │  conversation area
│   [Expense ratio of HDFC Large Cap?]         │  (scrolls; example
│   [ELSS lock-in period?]                     │   chips on first load)
│   [How do I download a capital-gains         │
│    statement?]                               │
│                                              │
│   Answer bubble                              │
│   Source: HDFC Mid Cap Fund ↗                │
│   Last updated from sources: 2026-11-29      │
│                                              │
├──────────────────────────────────────────────┤
│  [ Ask a question about HDFC MF…      ] (➤)  │  fixed input
│  Disclaimer: facts from public sources only… │
└──────────────────────────────────────────────┘
```

- Example chips send their question when clicked.
- Client-side PII check warns the user before sending (the server still enforces it).
- Shows a typing indicator while waiting; refusals use a calmer, distinct style.
- Fully keyboard-accessible; works on mobile widths.

## 7. Implementation Phases

| Phase | Deliverable | Done when |
|---|---|---|
| 0 | Repo skeleton, `config.py`, `sources.yaml` | `.env` loads; source list approved |
| 1 | Loading | `ingest --phase 1` fills `data/raw/` and the manifest |
| 2 | Chunking | `chunks.jsonl` has fact chunks for all 5 schemes + prose chunks |
| 3 | Embedding | Chroma collection count equals chunk count |
| 4 | Retrieval | CLI query returns the right chunk for each PRD sample question |
| 5 | Generation + guardrails | All PRD acceptance criteria pass from the CLI |
| 6 | API + UI | End-to-end chat in the browser |
| 7 | Evaluation | Test set of ~20 questions (factual, advice, performance, PII) passes |

## 8. Assumptions (from PRD open questions)

1. Groww scheme pages are an approved source alongside AMC / SEBI / AMFI pages.
2. The 15–25 supplementary pages are added to `sources.yaml` by hand. The crawl rule means nothing is discovered automatically.
3. "Last updated from sources" uses the page's fetch date.
4. The Groq model ID `qwen/qwen3.8-27b` is set in `.env` (`GROQ_MODEL`) so it can be changed without code edits.
