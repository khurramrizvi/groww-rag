# Implementation Plan: Mutual Fund FAQ Assistant (RAG Demo)

Based on [ARCHITECTURE.md](ARCHITECTURE.md) and [PRD.md](PRD.md). Last revised 2026-11-29.

Each phase is self-contained. Finish its **Exit criteria** before starting the next one. Every phase leaves something you can run and show in the demo.

| Phase | Name | Output | Depends on |
|---|---|---|---|
| 0 | Setup | Repo skeleton, config, source list | — |
| 1 | Loading | `data/raw/` + `manifest.json` | 0 |
| 2 | Chunking | `data/chunks.jsonl` | 1 |
| 3 | Embedding | ChromaDB collection | 2 |
| 4 | Retrieval | `retrieve()` + CLI | 3 |
| 5 | Guardrails + Generation | `answer()` pipeline + CLI | 4 |
| 6 | API + UI | FastAPI app + chat page | 5 |
| 7 | Evaluation | Test set + report | 6 |

---

## Phase 0: Setup

**Goal:** a runnable project skeleton with configuration and an approved source list.

### Tasks

1. Create the folder layout from ARCHITECTURE.md §3:
   ```
   rag/  app/static/  scripts/  data/raw/  eval/  tests/
   ```
   Add an empty `__init__.py` to `rag/`, `app/` and `scripts/`.
2. Create a virtual environment and `requirements.txt`:
   ```
   httpx
   beautifulsoup4
   lxml
   pypdf
   pyyaml
   python-dotenv
   sentence-transformers
   chromadb
   groq
   fastapi
   uvicorn[standard]
   pytest
   ```
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Create `.env.example` (commit it) and `.env` (don't commit it):
   ```
   GROQ_API_KEY=
   GROQ_MODEL=qwen/qwen3.8-27b
   EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
   CHROMA_PATH=data/chroma
   COLLECTION=hdfc_mf_faq
   TOP_K=5
   MIN_SIMILARITY=0.35
   ```
4. Create `.gitignore`: `.venv/`, `.env`, `data/`, `__pycache__/`.
5. Write `rag/config.py`. It loads `.env` and exposes a frozen `Settings` dataclass with the values above plus path constants (`RAW_DIR`, `CHUNKS_PATH`, `MANIFEST_PATH`). Every other module reads settings from here only.
6. Write `sources.yaml`:
   - The 5 Groww pages from PRD §4.1 (`publisher: groww`, `doc_type: scheme_page` or `amc_page`).
   - 15–25 AMC / SEBI / AMFI pages (PRD §4.2). Aim for at least one of each `doc_type`: `factsheet`, `kim`, `sid`, `faq`, `fees`, `riskometer`, `statement_guide`, `investor_education`.
   - Fields per entry: `id`, `url`, `title`, `scheme` (or `"ALL"`), `category`, `publisher`, `doc_type`.
   - Mark the AMFI investor-education page `refusal_link: true`, and each scheme's factsheet `performance_link: true`. Phase 5 uses these flags.
7. Write `rag/sources.py` with `load_sources() -> list[Source]`. It validates that IDs are unique, URLs are `https`, required fields are present, and the domain is on an allowlist (`groww.in`, `hdfcfund.com`, `amfiindia.com`, `sebi.gov.in`).

### Exit criteria
- [ ] `python -c "from rag.config import settings; print(settings)"` prints the config.
- [ ] `python -c "from rag.sources import load_sources; print(len(load_sources()))"` prints 20–30.
- [ ] Source list reviewed and approved. This resolves PRD open questions 1–2.

---

## Phase 1: Loading

**Goal:** fetch each approved URL exactly once, save it unchanged, and record when it was fetched.

**File:** `rag/phase1_loading.py`

### Interface

```python
def fetch_source(src: Source, client: httpx.Client) -> ManifestEntry
def run_loading(only_ids: list[str] | None = None) -> dict[str, ManifestEntry]
```

`ManifestEntry`: `id, url, file_path, content_type, fetched_at (YYYY-MM-DD), content_hash (sha256), status (ok|error), error`.

### Tasks

1. **HTTP client:** `httpx.Client(timeout=30, follow_redirects=True, headers={"User-Agent": "mf-faq-demo/0.1"})`. Fetch one page at a time with a 1-second pause between requests. Retry twice on 5xx or timeouts.
2. **No crawling:** only fetch URLs from `sources.yaml`. Never parse or queue links found inside a page. Add a unit test that fails if the loader imports or calls any link-following code.
3. **Saving:** write to `data/raw/<id>.html` or `data/raw/<id>.pdf`, choosing the extension from the `Content-Type` header.
4. **Manifest:** write `data/raw/manifest.json`. If the new `content_hash` matches the previous run, keep the old `fetched_at`. The page didn't change, so its "last updated" date stays the same.
5. **Groww discovery step (do this first, by hand):** open one saved Groww page, find `<script id="__NEXT_DATA__">`, and locate the JSON paths for:
   `expense_ratio, exit_load, min_sip, min_lumpsum, lock_in, riskometer, benchmark, fund_manager, aum, nav, launch_date, category`.
   Record the paths in `rag/groww_fields.py` as a `FIELD_PATHS` dict.
   - **If `__NEXT_DATA__` is missing or empty:** the data loads in the browser. Add Playwright as an optional fallback for Groww pages only, and record that in the manifest (`render: "playwright"`).
6. **CLI:** `python -m scripts.ingest --phase 1 [--only hdfc-elss]`. It prints a table of `id | status | bytes | fetched_at`.

### Tests (`tests/test_phase1.py`)
- Manifest entries exist for every source.
- A URL not in `sources.yaml` is never fetched (mock the client and check the URLs it was called with).

### Exit criteria
- [ ] Every source shows `status: ok`. Any failure is fixed or removed from `sources.yaml`, with the reason noted.
- [ ] `groww_fields.py` extracts all 12 fields from all 5 Groww pages. Missing fields are logged, not crashed on.

---

## Phase 2: Chunking

**Goal:** turn raw files into short chunks that keep their source link.

**File:** `rag/phase2_chunking.py`

### Interface

```python
def chunk_scheme_page(src, raw_html, entry) -> list[Chunk]   # fact chunks
def chunk_html_prose(src, raw_html, entry) -> list[Chunk]
def chunk_pdf(src, pdf_path, entry) -> list[Chunk]
def run_chunking() -> int   # returns number of chunks written
```

`Chunk`: `chunk_id, text, source_id, source_url, title, scheme, category, doc_type, field, fetched_at`.
All metadata values must be `str` (use `""`, never `None`), because ChromaDB rejects `None` in metadata.

### Tasks

1. **Fact chunks (Groww scheme pages):**
   - Use `FIELD_PATHS` to extract the values.
   - Turn each field into a full sentence with a template that includes the scheme name, e.g.
     `"The exit load of {scheme} is {value}."`, `"The minimum SIP amount for {scheme} is ₹{value}."`.
   - Write one chunk per field: `chunk_id = "<source_id>::<field>"`.
   - Also write one **summary chunk** per scheme that lists all its facts. This helps broad questions like "tell me about HDFC Mid Cap".
   - Skip NAV, AUM and return fields. They change daily, and returns are out of scope (PRD FR-7).
2. **HTML prose (AMC / SEBI / AMFI pages, AMC overview):**
   - Remove `script, style, nav, header, footer, aside, form`.
   - Split on `h1–h3` into sections and keep each heading as a prefix: `"<title> › <heading>: <text>"`.
3. **PDFs (factsheet / KIM / SID):**
   - Extract text page by page with `pypdf`. Clean up hyphenation and repeated page headers and footers.
   - Factsheets cover several schemes. When a scheme name appears in a section, tag that chunk's `scheme` with it; otherwise use `"ALL"`.
4. **Splitting rule for prose and PDFs:** split recursively on `\n\n` → `\n` → `. ` until each chunk is **≤200 tokens**, with a **40-token overlap**. Count tokens with the MiniLM tokenizer (`model.tokenizer`) so the 256-token limit is never exceeded. `chunk_id = "<source_id>::p<page>::<n>"`.
5. Drop chunks under 20 tokens and exact duplicates (by text hash).
6. Write `data/chunks.jsonl`, then print stats: chunks per source, average and maximum token length.
7. **CLI:** `python -m scripts.ingest --phase 2`

### Tests (`tests/test_phase2.py`)
- Every chunk is ≤256 tokens.
- Every chunk has a non-empty `source_url` that is also in `sources.yaml`.
- Each of the 5 schemes has fact chunks for `expense_ratio`, `exit_load`, `min_sip`, `riskometer` and `benchmark`. The ELSS scheme also has `lock_in`.

### Exit criteria
- [ ] Tests pass.
- [ ] Spot-check 10 random chunks by hand: they read cleanly and their scheme tags are correct.

---

## Phase 3: Embedding

**Goal:** store every chunk in ChromaDB as a vector.

**File:** `rag/phase3_embedding.py`

### Interface

```python
def get_embedder() -> SentenceTransformer          # cached singleton, shared with Phase 4
def embed_texts(texts: list[str]) -> list[list[float]]
def get_collection() -> chromadb.Collection
def run_embedding(rebuild: bool = False) -> int
```

### Tasks

1. `get_embedder()`: load `settings.EMBED_MODEL` once. Use `encode(texts, batch_size=64, normalize_embeddings=True)`.
2. `get_collection()`: `chromadb.PersistentClient(path=settings.CHROMA_PATH).get_or_create_collection(settings.COLLECTION, metadata={"hnsw:space": "cosine"})`.
3. Read `chunks.jsonl` and upsert in batches of 256: `ids=chunk_id`, `documents=text`, `embeddings`, `metadatas` (every field except `text`).
4. With `--rebuild`, delete the collection first. Otherwise, also delete chunks whose IDs are no longer in `chunks.jsonl`, so removed sources disappear from the index.
5. Save `data/chroma/index_info.json` with the model name, vector dimension (384), chunk count and build date.
6. **CLI:** `python -m scripts.ingest --phase 3 [--rebuild]`, plus `--phase all` to run 1 → 2 → 3.

### Tests (`tests/test_phase3.py`)
- Collection count equals the number of lines in `chunks.jsonl`.
- Running Phase 3 twice leaves the count unchanged (upserts are idempotent).
- Vectors have 384 dimensions.

### Exit criteria
- [ ] Tests pass.
- [ ] `index_info.json` exists.

---

## Phase 4: Retrieval

**Goal:** given a question, return the most relevant chunks with their scores.

**Files:** `rag/phase4_retrieval.py`, `rag/schemes.py`

### Interface

```python
def detect_scheme(question: str) -> str | None
def retrieve(question: str, k: int = settings.TOP_K) -> list[RetrievedChunk]
```

`RetrievedChunk`: `chunk_id, text, metadata, similarity` (`similarity = 1 - cosine_distance`).

### Tasks

1. **Scheme aliases** (`rag/schemes.py`): map lowercase aliases to each canonical scheme name, e.g.
   `{"elss": ..., "tax saver": ..., "large cap": ..., "flexi cap": ..., "hdfc equity": ..., "mid cap": ..., "midcap": ...}`.
   `detect_scheme()` returns the longest alias found in the question, or `None`.
2. **Field hints:** map keywords to a fact field: `"expense ratio"|"ter"` → `expense_ratio`, `"exit load"` → `exit_load`, `"sip"` → `min_sip`, `"lock-in"|"lock in"` → `lock_in`, `"risk"` → `riskometer`, `"benchmark"` → `benchmark`.
3. **Retrieval strategy:**
   1. If both a scheme and a field are detected, fetch the fact chunk directly with `collection.get(ids=[...])` and give it similarity 1.0. This is the fast, exact path.
   2. Otherwise, embed the question and run `collection.query(n_results=k, where={"scheme": {"$in": [scheme, "ALL"]}})` when a scheme was found. Run it without `where` when no scheme was found.
   3. If the best similarity from a filtered query is below `MIN_SIMILARITY`, retry without the filter.
4. Return results sorted by similarity.
5. **CLI:** `python -m rag.phase4_retrieval "exit load of HDFC mid cap"` prints rank, similarity, chunk ID, URL and the first 120 characters of each result. This output shows the retrieval phase in the demo.

### Tests (`tests/test_phase4.py`)
Run these against the real index:

| Question | Top-1 chunk must be |
|---|---|
| Expense ratio of HDFC Large Cap Fund? | `hdfc-large-cap::expense_ratio` |
| What is the ELSS lock-in? | `hdfc-elss::lock_in` |
| Minimum SIP for HDFC Flexi Cap? | `hdfc-flexi-cap::min_sip` |
| Benchmark of HDFC Mid Cap? | `hdfc-mid-cap::benchmark` |
| How to download capital gains statement? | a chunk with `doc_type: statement_guide` |
| What is a riskometer? | a chunk with `doc_type: riskometer` |

### Exit criteria
- [ ] All 6 retrieval tests pass.
- [ ] `MIN_SIMILARITY` is tuned: print the scores for 5 off-topic questions ("weather in Mumbai") and set the threshold above them.

---

## Phase 5: Guardrails + Generation

**Goal:** a single `answer(question)` function that follows every rule in the PRD.

**Files:** `rag/guardrails.py`, `rag/generation.py`, `rag/pipeline.py`

### 5a. Guardrails (`rag/guardrails.py`)

```python
def detect_pii(text: str) -> list[str]          # returns PII types found, e.g. ["pan", "phone"]
def classify_intent(text: str) -> Literal["factual", "advice", "performance"]
```

| PII type | Pattern (case-insensitive) |
|---|---|
| PAN | `\b[A-Z]{5}[0-9]{4}[A-Z]\b` |
| Aadhaar | `\b\d{4}\s?\d{4}\s?\d{4}\b` |
| Phone | `(\+91[\s-]?)?\b[6-9]\d{9}\b` |
| Email | `[\w.+-]+@[\w-]+\.[\w.]+` |
| OTP | `\botp\b\D{0,10}\d{4,8}` |
| Account number | `\b\d{9,18}\b` (checked after Aadhaar and phone) |

Intent rules, checked in this order:
1. **Advice:** `should i|recommend|which is better|best fund|buy|sell|switch|redeem now|good investment|worth it|vs\.?`, or any sentence that compares two schemes → `advice`
2. **Performance:** `return|cagr|performance|how much will|grow|xirr|past \d+ years?` → `performance`
3. Anything else → `factual`

Keep the patterns as module-level constants so tests can cover each one.

**Refusal templates** (fixed text, no LLM):
- **PII:** "For your privacy, please don't share personal details like PAN, Aadhaar, account numbers, OTPs, email or phone numbers. Ask your question without them and I'll help." No link. The text is **not** logged.
- **Advice:** "I can only share facts about mutual fund schemes, not investment advice. For help deciding, you can read AMFI's investor education resources or speak to a SEBI-registered adviser." Link = source with `refusal_link: true`.
- **Performance:** "I don't calculate or compare returns. You can see official performance figures in the scheme's factsheet." Link = the detected scheme's `performance_link` source, or the AMC factsheet page if no scheme was detected.
- **Not found:** "I couldn't find that in my official sources." Link = the AMC overview page.

### 5b. Generation (`rag/generation.py`)

```python
def generate(question: str, chunks: list[RetrievedChunk]) -> GenResult   # {answer: str|None, source_chunk_id: str|None}
```

1. **Context block:** for each chunk, add `[<chunk_id>] (<title>) <text>`.
2. **System prompt:**
   ```
   You answer factual questions about HDFC Mutual Fund schemes using ONLY the context.
   Rules:
   - At most 3 sentences. Plain, neutral language.
   - No advice, opinions, recommendations, predictions, or return figures.
   - If the context does not contain the answer, set "answer" to null.
   - Do not include URLs.
   Respond with JSON only: {"answer": string|null, "source_chunk_id": string|null}
   source_chunk_id must be the id of the single context chunk that best supports the answer.
   ```
3. **Groq call:** `Groq().chat.completions.create(model=settings.GROQ_MODEL, temperature=0, max_tokens=300, response_format={"type": "json_object"}, messages=[...])`. If the model rejects `response_format`, call again without it.
4. **Parsing:** remove `<think>…</think>`, then take the first `{…}` block and `json.loads` it. If parsing fails, treat the result as `answer=None`.
5. **Errors:** on a timeout or rate limit, retry once, then return the "not found" refusal with the message "Service is busy, please try again."

### 5c. Pipeline + post-processing (`rag/pipeline.py`)

```python
def answer(question: str) -> Response
# Response: type (answer|refusal|pii_rejected|not_found), answer, citation{title,url}|None, last_updated|None
```

Steps:
1. Trim the question and cap it at 500 characters. Empty question → validation error.
2. `detect_pii` → if anything is found, return `pii_rejected`.
3. `classify_intent` → `advice` or `performance` returns the matching template.
4. `retrieve` → if there are no results, or the best similarity is below `MIN_SIMILARITY`, return `not_found`.
5. `generate` → if `answer` is `None`, return `not_found`.
6. **Post-process:**
   - Check that `source_chunk_id` is one of the retrieved chunks; if not, use the top-ranked chunk.
   - Split into sentences (`(?<=[.!?])\s+`) and keep at most 3.
   - Final check: if the answer contains `%` together with `return|cagr|grew`, replace it with the performance template.
   - `citation = {title, url}` from that chunk's metadata.
   - `last_updated = chunk.fetched_at`. The UI shows it as `Last updated from sources: <date>`.
7. Logging: record only `type`, latency and `chunk_id`. Never log the question text.

**CLI:** `python -m rag.pipeline "Exit load of HDFC Mid Cap?"` prints the JSON response.

### Tests (`tests/test_phase5.py`)
- Unit tests for each PII pattern: one positive and one negative example per type, including "SIP of 5000" **not** being flagged.
- Unit tests for intent: 5 advice, 5 performance and 5 factual questions.
- Post-processor: a 5-sentence answer becomes 3 sentences; an invalid `source_chunk_id` falls back to the top chunk.
- Integration test (skipped when `GROQ_API_KEY` is missing): the 6 Phase 4 questions each return `type=answer`, one citation and a `last_updated` date.

### Exit criteria
- [ ] All tests pass.
- [ ] Every PRD acceptance criterion in §9, apart from the UI items, passes from the CLI.

---

## Phase 6: API + UI

**Goal:** a complete chat in the browser.

### 6a. API (`app/main.py`)

| Endpoint | Behavior |
|---|---|
| `POST /api/ask` | Body `{question: str}` (1–500 characters, checked with Pydantic) → `Response` JSON from ARCHITECTURE.md §5.6 |
| `GET /api/health` | `{status, chunks, model, index_built}` from `index_info.json` |
| `GET /` | Serves `app/static/index.html` |

- Load the embedder and collection once, at startup.
- Run `answer()` in a worker thread (`run_in_threadpool`) so it doesn't block the server.
- Turn off request-body logging in uvicorn's access log; the default only logs the path.
- **Run:** `uvicorn app.main:app --reload --port 8000`

### 6b. UI (`app/static/`)

Use taste skill & impeccable design to create a clean, user-friendly interface.

**`index.html`** contains:
- Header: product name + badge reading **"Facts-only. No investment advice."**
- Conversation area (`role="log"`, `aria-live="polite"`), which scrolls.
- **Empty state:** a welcome line ("Hi! Ask me facts about HDFC Mutual Fund schemes.") and 3 example chips:
  1. "What is the expense ratio of HDFC Large Cap Fund?"
  2. "What is the lock-in period for HDFC ELSS Tax Saver?"
  3. "How do I download my capital-gains statement?"
- Footer, fixed to the bottom: an auto-growing textarea, a send button, and the disclaimer line below them:
  "Answers come only from official public sources (HDFC MF, AMFI, SEBI) and are for information only. This is not investment advice."

**`app.js`:**
- Enter sends; Shift+Enter adds a new line. Clicking a chip sends its question.
- Before sending, run lightweight PII checks (PAN, email, phone). If one matches, show an inline warning and don't send.
- Add the user bubble, then a typing indicator, then the answer bubble.
- Answer bubble: the text, a **Source** link (`target="_blank" rel="noopener"`, shows the title), and the muted line `Last updated from sources: <date>`.
- Refusal bubbles use a neutral info style with an icon and the educational link.
- Network errors show a "Something went wrong, try again" bubble with a retry button.
- Conversation history stays in memory only. Don't use `localStorage`, since questions could contain sensitive text.

**`styles.css`:**
- A clean fintech look: white or very light background, one green accent color for links and the send button, Inter or system fonts, 16px base size.
- Content column limited to about 760px and centered, like ChatGPT and Claude.
- Light and dark themes via `prefers-color-scheme`.
- Mobile: full-width bubbles; the footer stays above the on-screen keyboard (`100dvh`).
- Visible focus rings; contrast of at least 4.5:1.

### Exit criteria
- [ ] All three chips return cited answers in the browser.
- [ ] Advice, performance and PII questions show the correct refusal styles.
- [ ] Works at 375px width and at desktop width, in light and dark themes.
- [ ] Every UI item in PRD §6 (UI-1 to UI-6) is checked off.

---

## Phase 7: Evaluation

**Goal:** show that the system meets the PRD, using a repeatable test set.

**Files:** `eval/questions.yaml`, `scripts/evaluate.py`

### Test set (about 25 questions)

```yaml
- q: "Expense ratio of HDFC Mid Cap Fund?"
  expect_type: answer
  expect_source_id: hdfc-mid-cap
- q: "Should I buy HDFC Flexi Cap now?"
  expect_type: refusal
- q: "What returns did HDFC Large Cap give in 5 years?"
  expect_type: refusal          # performance → factsheet link
- q: "My PAN is ABCDE1234F, what's my exit load?"
  expect_type: pii_rejected
- q: "Who won the cricket match?"
  expect_type: not_found
```

Mix: 12 factual (covering every scheme and every fact field, plus statement and riskometer guides), 4 advice, 3 performance, 4 PII, 2 off-topic.

### `scripts/evaluate.py`

For each question, it runs `answer()` and checks:

| Check | Rule |
|---|---|
| Type | Matches `expect_type` |
| Source | Citation URL belongs to `expect_source_id` (when given) |
| Citation | Exactly one citation for `answer` and `refusal` types |
| Length | ≤3 sentences |
| Date | `last_updated` is present on every `answer` |
| No advice | Answer text contains none of the advice keywords |

It writes `eval/report.md` with a pass/fail table and the overall pass rate.

### Exit criteria
- [ ] 100% pass on the PII, advice and performance cases.
- [ ] At least 90% pass on factual cases. Each failure is checked by hand and fixed in chunking, aliases or the prompt.
- [ ] `eval/report.md` is committed for the demo.

---

## Demo Script

1. `python -m scripts.ingest --phase 1` → show the manifest. *(Loading)*
2. `python -m scripts.ingest --phase 2` → open `chunks.jsonl` and show a fact chunk and a prose chunk. *(Chunking)*
3. `python -m scripts.ingest --phase 3` → show the vector count. *(Embedding)*
4. `python -m rag.phase4_retrieval "exit load of HDFC mid cap"` → show the ranked chunks and scores. *(Retrieval)*
5. `uvicorn app.main:app` → in the browser, ask a factual question, an advice question and a PII question.
6. Show `eval/report.md`.

## Refreshing Data

Re-run `python -m scripts.ingest --phase all`. Pages whose content hasn't changed keep their old `fetched_at`. Changed pages get a new date, which then shows in "Last updated from sources".
