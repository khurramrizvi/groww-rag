# HDFC Mutual Fund Facts: a facts-only FAQ assistant (RAG)

**Live app:** https://groww-rag-rho.vercel.app/

A small FAQ assistant that answers factual questions about HDFC Mutual Fund schemes using only official public sources. Every answer links to the page it came from and shows when that source was last fetched. It gives no investment advice.

It covers four Direct plans: **HDFC Large Cap**, **HDFC Flexi Cap**, **HDFC ELSS Tax Saver** and **HDFC Mid Cap**.

## What you can ask

| Kind of question | Example | What happens |
|---|---|---|
| Fund facts | "What is the expense ratio of HDFC Mid Cap?" | Answered instantly from the fund's fact sheet, with the source link |
| Several funds | "Which HDFC fund has the lowest expense ratio?" | One line per fund, one link per fund |
| Follow-ups | "What about its benchmark?" | Uses the fund from the previous answer; asks which fund if there wasn't one |
| General concepts | "How is exit load calculated?", "What is the tax benefit of ELSS?" | Answered from SEBI, AMFI and HDFC documents |
| Statements | "How do I download my capital-gains statement?" | Answered from registrar and AMFI pages |
| About the assistant | "What can you do?", "Where does your data come from?" | Fixed answers built from the source list |
| Advice or returns | "Should I buy HDFC ELSS?", "Has it beaten its benchmark?" | Polite refusal with an AMFI or factsheet link |
| Personal details | A question containing a PAN, Aadhaar, phone or email | Rejected; nothing is stored |

Answers are at most 3 sentences and end with "Last updated from sources: <date>".

## How it works

The pipeline has four explicit RAG phases, each a separate module you can run and inspect:

```
Phase 1 Loading → Phase 2 Chunking → Phase 3 Embedding → Phase 4 Retrieval → Groq LLM → answer + citation
```

| Phase | Module | What it does |
|---|---|---|
| 1. Loading | `rag/phase1_loading.py` | Fetches only the 22 URLs in `sources.yaml` (no crawling) and records fetch dates |
| 2. Chunking | `rag/phase2_chunking.py` | One sentence per fund fact, plus ≤200-token passages from PDFs and pages |
| 3. Embedding | `rag/phase3_embedding.py` | `all-MiniLM-L6-v2` (ONNX Runtime) into a ChromaDB collection |
| 4. Retrieval | `rag/phase4_retrieval.py` | Hybrid search: vector search + BM25 keyword search, merged with reciprocal rank fusion |
| Generation | `rag/generation.py` | Groq `qwen/qwen3.8-27b`, answering only from the retrieved passages |

Guardrails (`rag/guardrails.py`) handle personal data, advice and returns questions before any search. The citation link and date are attached by code from the chunk's metadata, never written by the model, so links can't be invented.

**Sources (22):** Groww fund pages, HDFC Mutual Fund KIMs, SID and factsheets, AMFI and SEBI investor FAQs, the SEBI riskometer circular, and CAMS/KFintech statement pages. See `sources.yaml`.

## Tech stack

Python 3.12 · FastAPI · ChromaDB · all-MiniLM-L6-v2 (ONNX) · Groq · plain HTML/CSS/JS frontend · Vercel

## Run it locally

```bash
git clone https://github.com/khurramrizvi/groww-rag.git
cd groww-rag
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env              # then add your GROQ_API_KEY
uvicorn app.main:app --port 8000  # open http://localhost:8000
```

The built index (`data/chroma/`), chunks and the embedding model (`models/`) are committed, so the app runs without re-ingesting.

## Rebuild the index

```bash
python -m scripts.ingest --phase 1    # Loading: fetch sources
python -m scripts.ingest --phase 2    # Chunking
python -m scripts.ingest --phase 3    # Embedding (add --rebuild to start fresh)
python -m scripts.ingest --phase all  # all three
```

Try retrieval on its own: `python -m rag.phase4_retrieval "exit load of HDFC mid cap"`.

## Tests and evaluation

```bash
pytest -q                     # unit and integration tests
python -m scripts.evaluate    # 47-question evaluation set -> eval/report.md
```

The evaluator paces its requests to stay within Groq's free-tier limits.

## Deploying to Vercel

The repo is set up to deploy as-is: `api/index.py` is the entry point and `vercel.json` routes every path to it. Add `GROQ_API_KEY` under the project's Settings → Environment Variables.

Things that matter on Vercel:

- **No PyTorch.** Embeddings run on ONNX Runtime so the bundle stays under the 500 MB Python limit (about 475 MB).
- **Read-only files.** On startup the index is copied to `/tmp` as writable files; the model ships in `models/` and is never downloaded at runtime.
- **Health check.** `GET /api/health` reports the index status, whether the Groq key is set, and any startup error.

## Limits

- **Groq free tier:** 8,000 tokens a minute and 200,000 a day, roughly 130 model-written answers a day. Fund-fact lookups, multi-fund answers and refusals don't use the model. Past the limit, questions that need the model get "The service is busy right now."
- **No daily figures.** NAV and AUM change every day and are not indexed; the assistant links the fund's page instead.
- **Four funds only.** Questions about other schemes or fund houses get a pointer to the AMC's website or AMFI.

## Project docs

- [Problem statement](Docs/problem_statement.md)
- [PRD](Docs/PRD.md)
- [Architecture](Docs/ARCHITECTURE.md)
- [Implementation plan](Docs/Implementation.md)

## Disclaimer

Facts-only. No investment advice. Answers come from official public sources and are for information only; check the linked source before acting on any figure.
