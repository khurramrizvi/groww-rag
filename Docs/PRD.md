# PRD: Mutual Fund FAQ Assistant (RAG Demo)

| Field | Value |
|---|---|
| Platform reference | Groww ([groww.in](https://groww.in/)) |
| AMC | HDFC Mutual Fund |
| Project type | Demo / working prototype |
| Last revised | 2026-11-29 |

---

## 1. Overview

We are building a small FAQ assistant that answers factual questions about mutual fund schemes, such as expense ratio, exit load, minimum SIP, ELSS lock-in, riskometer, benchmark, and how to download statements. It uses only official public pages. Every answer includes one source link. The assistant gives no investment advice.

## 2. Target Users

| User | Need |
|---|---|
| Retail investors | Compare schemes using quick, sourced facts |
| Support / content teams | Answer repetitive mutual fund questions consistently |

## 3. Goals and Non-Goals

### Goals
- Answer factual mutual fund queries accurately from a fixed corpus.
- Cite exactly one clear source link in every answer.
- Show each stage of the RAG pipeline (Loading, Chunking, Embedding, Retrieval) as a separate, visible part of the architecture.
- Ship a professional UI that Groww could plausibly use.

### Non-Goals
- Investment advice, recommendations, or buy/sell/hold opinions.
- Computing, comparing, or claiming returns or performance.
- Handling user accounts or personal data.

## 4. Scope: Corpus

### 4.1 Scheme pages (primary sources)

One AMC with the following pages:

| # | Page | URL |
|---|---|---|
| 1 | AMC overview: HDFC Mutual Fund | https://groww.in/mutual-funds/amc/hdfc-mutual-funds |
| 2 | Large Cap: HDFC Large Cap Fund Direct Growth | https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth |
| 3 | Flexi Cap: HDFC Flexi Cap Direct Plan Growth | https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth |
| 4 | ELSS: HDFC ELSS Tax Saver Fund Direct Plan Growth | https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth |
| 5 | Mid Cap: HDFC Mid Cap Fund Direct Growth | https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth |

> **Crawl rule:** Do not scrape internal pages or follow links from these pages. Ingest only the pages listed above.

### 4.2 Supplementary public sources

Collect 15–25 public pages from AMC / SEBI / AMFI, for example:
- Factsheets
- KIM / SID (Key Information Memorandum / Scheme Information Document)
- Scheme FAQs
- Fee / charges pages
- Riskometer and benchmark notes
- Statement and tax-document guides

## 5. Functional Requirements

### 5.1 Answering factual queries

| ID | Requirement |
|---|---|
| FR-1 | Answer factual queries only. Example query types: "Expense ratio of \<scheme\>?", "ELSS lock-in?", "Minimum SIP?", "Exit load?", "Riskometer / benchmark?", "How to download capital-gains statement?" |
| FR-2 | Every answer shows exactly **one** clear citation link. |
| FR-3 | Answers are **3 sentences or fewer**. |
| FR-4 | Every answer ends with `Last updated from sources: <date>`. |

### 5.2 Refusals

| ID | Requirement |
|---|---|
| FR-5 | Refuse opinion and portfolio questions (e.g., "Should I buy/sell?") with a polite, facts-only message. |
| FR-6 | Every refusal includes a relevant educational link. |
| FR-7 | For performance or returns questions, do not compute or compare. Link to the official factsheet instead. |

### 5.3 Privacy

| ID | Requirement |
|---|---|
| FR-8 | Do not accept or store PII: PAN, Aadhaar, account numbers, OTPs, email addresses, or phone numbers. |

## 6. UI / UX Requirements

| ID | Requirement |
|---|---|
| UI-1 | Chat layout like Claude / ChatGPT: answers stream in the conversation area above, question input fixed at the bottom. |
| UI-2 | Welcome line on first load. |
| UI-3 | Three example questions the user can click. |
| UI-4 | Visible note: **"Facts-only. No investment advice."** |
| UI-5 | A disclaimer snippet (facts-only, no advice) shown in the UI. |
| UI-6 | Professional, polished visual quality suitable for Groww. |

## 7. Constraints

| Constraint | Detail |
|---|---|
| Public sources only | No screenshots of app back-ends. No third-party blogs as sources. |
| No PII | See FR-8. |
| No performance claims | See FR-7. |
| Clarity and transparency | ≤3 sentences per answer, plus the "Last updated from sources" line. |

## 8. Technical Architecture

The architecture makes every RAG stage explicit. Each stage is its own implementation phase.

```
[Phase 1] Loading  →  [Phase 2] Chunking  →  [Phase 3] Embedding  →  [Phase 4] Retrieval  →  LLM answer + citation  →  UI
```

| Phase | Stage | Specification |
|---|---|---|
| 1 | Loading | Fetch and parse the pages in §4. No link following. |
| 2 | Chunking | Strategy left to the coding agent. Each chunk keeps its source URL and fetch date as metadata so answers can cite them. |
| 3 | Embedding | `all-MiniLM-L6-v2` (sentence-transformers) |
| 4 | Retrieval | ChromaDB vector store |
| — | Generation | Groq API ([console.groq.com/keys](https://console.groq.com/keys)), model `qwen/qwen3.8-27b` |

## 9. Acceptance Criteria

- [ ] Corpus contains the 5 scheme pages plus 15–25 AMC / SEBI / AMFI public pages, with no crawled internal links.
- [ ] Each sample factual query (FR-1) returns a correct answer of ≤3 sentences with one citation and a "Last updated from sources" line.
- [ ] "Should I buy/sell X?" returns a polite refusal with an educational link.
- [ ] A returns or performance question returns a factsheet link with no computed figures.
- [ ] Input containing PAN, Aadhaar, account number, OTP, email, or phone number is rejected and not stored.
- [ ] UI matches §6: bottom input, welcome line, 3 example questions, facts-only note, disclaimer.
- [ ] Code is organized so Loading, Chunking, Embedding, and Retrieval are separate, identifiable phases.

## 10. Open Questions

1. **Source policy conflict:** the scheme pages are on Groww, but the constraints say sources should be AMC / SEBI / AMFI and "no third-party" sources. Confirm that Groww pages are an approved exception.
2. **Crawl rule vs. corpus size:** "only these pages" (§4.1) and "collect 15–25 public pages" (§4.2) need reconciling. Which specific AMC / SEBI / AMFI URLs should be added?
3. **Model ID:** confirm `qwen/qwen3.8-27b` is available on Groq under that exact ID.
4. **"Last updated" date:** should it be the page fetch date or a date published on the source page?
