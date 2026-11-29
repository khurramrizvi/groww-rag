"""Phase 2 — Chunking.

Turns raw files from Phase 1 into short chunks that each keep their source link.

Strategy:
- Groww scheme pages -> one *fact chunk* per field (a full sentence), plus one summary chunk.
- Groww AMC page     -> fact chunks for key AMC info + prose chunks for its description.
- Other HTML / PDFs  -> prose chunks: split into sections, then recursively into
                        <=200-token pieces with 40-token overlap.
Token counts use the embedding model's own tokenizer (all-MiniLM-L6-v2 truncates at 256).
"""

import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from bs4 import BeautifulSoup
from pypdf import PdfReader

from rag.config import CHUNKS_PATH, FACTS_PATH, ROOT, load_chunks  # noqa: F401  (load_chunks re-exported)
from rag.embedder import count_tokens, tokenizer
from rag.groww_fields import extract_amc_info, extract_scheme_fields
from rag.phase1_loading import load_manifest
from rag.sources import Source, load_sources

MAX_TOKENS = 200
OVERLAP_TOKENS = 40
MIN_PROSE_TOKENS = 20

# Names (and former names) used to find our schemes inside multi-scheme documents.
SCHEME_NAME_PATTERNS = {
    "HDFC Large Cap Fund": r"HDFC Large Cap Fund|HDFC Top 100 Fund",
    "HDFC Flexi Cap Fund": r"HDFC Flexi Cap Fund|HDFC Equity Fund",
    "HDFC ELSS Tax Saver Fund": r"HDFC ELSS Tax ?saver|HDFC Tax ?saver|HDFC Long Term Advantage",
    "HDFC Mid Cap Fund": r"HDFC Mid[- ]?Cap (?:Opportunities )?Fund",
}

# Return/performance tables are excluded from the index (PRD FR-7: no performance claims).
_PERF_WORDS = re.compile(r"\bCAGR\b|since inception|returns? \(%\)|scheme returns|benchmark returns|"
                         r"value of rs\.? ?10,?000|\b[135] years?\b.*\b[135] years?\b", re.I)
_PERCENT = re.compile(r"-?\d+\.\d+\s?%?")


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source_id: str
    source_url: str
    title: str
    scheme: str
    category: str
    doc_type: str
    field: str
    page: str
    fetched_at: str


def _chunk(src: Source, entry: dict, chunk_id: str, text: str, field="", page="", scheme=None) -> Chunk:
    return Chunk(chunk_id, text, src.id, src.url, src.title, scheme or src.scheme,
                 src.category, src.doc_type, field, str(page), entry["fetched_at"])


# ---------- splitting ----------

_SEPARATORS = ["\n\n", "\n", ". ", "; ", " "]


def _atomize(text: str, max_tokens: int, seps=_SEPARATORS) -> list[str]:
    """Break text into pieces that each fit max_tokens, preferring larger separators."""
    if count_tokens(text) <= max_tokens:
        return [text]
    if not seps:  # one huge unbroken token run: hard cut
        ids = tokenizer().encode(text, add_special_tokens=False).ids
        return [tokenizer().decode(ids[i:i + max_tokens]) for i in range(0, len(ids), max_tokens)]
    sep, rest = seps[0], seps[1:]
    parts = text.split(sep)
    out = []
    for i, part in enumerate(parts):
        piece = part + (sep if i < len(parts) - 1 else "")
        if piece.strip():
            out.extend(_atomize(piece, max_tokens, rest))
    return out


def split_text(text: str, max_tokens=MAX_TOKENS, overlap=OVERLAP_TOKENS) -> list[str]:
    pieces = [(p, count_tokens(p)) for p in _atomize(text, max_tokens)]
    chunks, window, size = [], [], 0
    for piece, n in pieces:
        if window and size + n > max_tokens:
            chunks.append("".join(p for p, _ in window).strip())
            # Keep a tail as overlap, but never so much that the next chunk overflows.
            while window and (size > overlap or size + n > max_tokens):
                size -= window.pop(0)[1]
        window.append((piece, n))
        size += n
    if window:
        chunks.append("".join(p for p, _ in window).strip())
    # Drop a final chunk that is only overlap from the previous one.
    return [c for i, c in enumerate(chunks) if c and not (i and chunks[i - 1].endswith(c))]


def looks_like_menu(text: str) -> bool:
    """Site navigation / footers: many lines of one to three words and no real sentence."""
    lines = [l for l in text.splitlines() if l.strip()]
    short = sum(1 for l in lines if len(l.split()) <= 3)
    has_sentence = any(len(l.split()) >= 12 for l in lines)
    return len(lines) >= 8 and short / len(lines) > 0.6 and not has_sentence


def _prose_chunks(src, entry, base_id, prefix, body, page="", scheme=None, html=False) -> list[Chunk]:
    budget = MAX_TOKENS - count_tokens(prefix)
    out = []
    for n, part in enumerate(split_text(body, budget)):
        if count_tokens(part) < MIN_PROSE_TOKENS or looks_like_performance(part):
            continue
        if html and looks_like_menu(part):
            continue
        out.append(_chunk(src, entry, f"{base_id}::{n}", prefix + part, page=page, scheme=scheme))
    return out


def looks_like_performance(text: str) -> bool:
    return bool(_PERF_WORDS.search(text)) and len(_PERCENT.findall(text)) >= 4


# ---------- cleaning ----------

def _clean_line(line: str) -> str:
    line = line.replace("­", "").replace("ﬀ", "ff").replace("ﬁ", "fi").replace("ﬂ", "fl")
    odd = sum(1 for c in line if ord(c) > 127 and c not in "₹–—‘’“”•…")
    return "" if line and odd / len(line) > 0.3 else line  # mis-encoded Hindi headers etc.


def _clean_text(text: str) -> str:
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join hyphenated line breaks
    lines = [_clean_line(l).strip() for l in text.splitlines()]
    text = "\n".join(l for l in lines if l)
    return re.sub(r"[ \t]+", " ", text)


# ---------- Groww pages ----------

def _sentence(field: str, name: str, v: str) -> str:
    v = v.rstrip(".")
    return {
        "expense_ratio": f"The expense ratio of {name} is {v}%.",
        "exit_load": (f"{name} has no exit load (Nil)." if v.lower() == "nil"
                      else f"The exit load of {name} is: {v}."),
        "min_sip": f"The minimum SIP amount for {name} is ₹{v}.",
        "min_lumpsum": f"The minimum lump sum (one-time) investment for {name} is ₹{v}.",
        "lock_in": (f"{name} has no lock-in period." if v == "No lock-in"
                    else f"{name} has a lock-in period of {v}."),
        "riskometer": f"The riskometer rating of {name} is {v}.",
        "benchmark": f"The benchmark index of {name} is the {v}.",
        "fund_manager": f"{name} is managed by {v}.",
        "launch_date": f"{name} was launched on {v}.",
        "category": f"{name} is a {v} mutual fund scheme.",
        "objective": f"Investment objective of {name}: {v}.",
        "registrar": f"The registrar and transfer agent (RTA) for {name} is {v.upper() if len(v) <= 5 else v}.",
        "stamp_duty": f"Stamp duty on purchases of {name}: {v}.",
    }.get(field, "")


def chunk_scheme_page(src: Source, html: str, entry: dict) -> list[Chunk]:
    fields, missing = extract_scheme_fields(html)
    if missing:
        print(f"  ! {src.id}: missing fields {missing}")
    name = fields.get("scheme_name", src.scheme)
    out = []
    for field, value in fields.items():
        text = _sentence(field, name, value)
        if text:
            out.append(_chunk(src, entry, f"{src.id}::{field}", text, field=field))
    facts = "; ".join(f"{label} {fields[f].rstrip('.')}" for f, label in _SUMMARY_LABELS.items() if f in fields)
    out.append(_chunk(src, entry, f"{src.id}::summary", f"Key facts about {name}: {facts}.", field="summary"))
    return out


_SUMMARY_LABELS = {
    "category": "category", "expense_ratio": "expense ratio (%)", "exit_load": "exit load",
    "min_sip": "minimum SIP ₹", "min_lumpsum": "minimum lump sum ₹", "lock_in": "lock-in",
    "riskometer": "riskometer", "benchmark": "benchmark", "fund_manager": "fund managers",
    "launch_date": "launched",
}


_AMC_INFO_LABELS = {
    "fund_house": "The fund house is {v}.",
    "amc_incorporation_date": "HDFC Mutual Fund (the AMC) was incorporated on {v}.",
    "sponsor_name": "The sponsors of HDFC Mutual Fund are {v}.",
    "trustee_organisation": "The trustee of HDFC Mutual Fund is {v}.",
    "ceo": "The CEO of HDFC Mutual Fund is {v}.",
    "md": "The Managing Director of HDFC Mutual Fund is {v}.",
    "cio": "Chief investment roles at HDFC Mutual Fund: {v}.",
    "compliance_officer": "The compliance officer of HDFC Mutual Fund is {v}.",
    "investor_service_officer": "The investor service officer of HDFC Mutual Fund is {v}.",
    "address": "The registered office address of HDFC Mutual Fund is {v}.",
}


def chunk_amc_page(src: Source, html: str, entry: dict) -> list[Chunk]:
    info, sections = extract_amc_info(html)
    out = []
    for key, tmpl in _AMC_INFO_LABELS.items():
        if key in info:
            v = info[key]
            v = "; ".join(v) if isinstance(v, list) else str(v).split("T")[0] if key.endswith("date") else str(v)
            out.append(_chunk(src, entry, f"{src.id}::info::{key}", tmpl.format(v=v.strip('"')), field=key))
    for i, sec in enumerate(sections):
        body = _clean_text(BeautifulSoup(sec.get("content") or "", "lxml").get_text("\n"))
        prefix = f"{src.title} › {sec.get('title', '')}: "
        out += _prose_chunks(src, entry, f"{src.id}::s{i}", prefix, body)
    return out


# ---------- generic HTML ----------

_HEADING_MARK = "⁣HEADING⁣"


def chunk_html_prose(src: Source, html: str, entry: dict) -> list[Chunk]:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript", "svg"]):
        tag.decompose()
    for h in soup.find_all(["h1", "h2", "h3", "h4"]):
        h.replace_with(f"\n{_HEADING_MARK}{h.get_text(' ', strip=True)}\n")
    text = soup.body.get_text("\n") if soup.body else soup.get_text("\n")
    out = []
    for i, section in enumerate(text.split(_HEADING_MARK)):
        heading, _, body = section.partition("\n")
        body = _clean_text(body)
        if not body:
            continue
        prefix = f"{src.title} › {heading.strip()}: " if heading.strip() and i else f"{src.title}: "
        out += _prose_chunks(src, entry, f"{src.id}::s{i}", prefix, body, html=True)
    return out


# ---------- PDFs ----------

def _repeated_lines(pages: list[str]) -> set[str]:
    """Lines that appear on most pages are headers/footers."""
    if len(pages) < 4:
        return set()
    counts = Counter(l.strip() for p in pages for l in set(p.splitlines()) if l.strip())
    return {l for l, c in counts.items() if c >= 0.5 * len(pages)}


def _page_scheme(text: str) -> str | None:
    hits = {s: len(re.findall(p, text, re.I)) for s, p in SCHEME_NAME_PATTERNS.items()}
    best = max(hits, key=hits.get)
    return best if hits[best] else None


def chunk_pdf(src: Source, path, entry: dict) -> list[Chunk]:
    pages = [p.extract_text() or "" for p in PdfReader(path).pages]
    drop = _repeated_lines(pages)
    out = []
    for n, raw in enumerate(pages, start=1):
        text = _clean_text("\n".join(l for l in raw.splitlines() if l.strip() not in drop))
        if not text:
            continue
        scheme = None
        if src.scheme == "ALL" and src.doc_type in ("kim", "sid", "factsheet"):
            # Multi-scheme HDFC document: keep only pages about our schemes.
            scheme = _page_scheme(text)
            if not scheme:
                continue
        prefix = f"{src.title} (page {n}): "
        out += _prose_chunks(src, entry, f"{src.id}::p{n}", prefix, text, page=n, scheme=scheme)
    return out


# ---------- driver ----------

def chunk_source(src: Source, entry: dict) -> list[Chunk]:
    path = ROOT / entry["file_path"]
    if path.suffix == ".pdf":
        return chunk_pdf(src, path, entry)
    html = path.read_text(errors="ignore")
    if src.publisher == "groww" and src.doc_type == "scheme_page":
        return chunk_scheme_page(src, html, entry)
    if src.publisher == "groww" and src.doc_type == "amc_page":
        return chunk_amc_page(src, html, entry)
    return chunk_html_prose(src, html, entry)


def run_chunking() -> list[Chunk]:
    manifest = load_manifest()
    chunks, seen = [], set()
    for src in load_sources():
        entry = manifest.get(src.id)
        if not src.index:
            print(f"{src.id:28} skipped (link-only)")
            continue
        if not entry or entry["status"] != "ok":
            print(f"{src.id:28} skipped (not loaded)")
            continue
        made = 0
        for c in chunk_source(src, entry):
            key = hashlib.sha1(c.text.encode()).hexdigest()
            if key not in seen:
                seen.add(key)
                chunks.append(c)
                made += 1
        print(f"{src.id:28} {made:5} chunks")
    with CHUNKS_PATH.open("w") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    lengths = [count_tokens(c.text) for c in chunks]
    print(f"\n{len(chunks)} chunks -> {CHUNKS_PATH.relative_to(ROOT)} | "
          f"tokens avg {sum(lengths) / len(lengths):.0f}, max {max(lengths)}")
    write_facts(manifest)
    return chunks


def write_facts(manifest: dict) -> None:
    """Raw per-fund values (data/facts.json) for answers that list several funds at once."""
    facts = {}
    for src in load_sources():
        entry = manifest.get(src.id)
        if src.doc_type != "scheme_page" or not entry or entry["status"] != "ok":
            continue
        fields, _ = extract_scheme_fields((ROOT / entry["file_path"]).read_text(errors="ignore"))
        facts[src.scheme] = {"name": fields.get("scheme_name", src.scheme), "source_id": src.id,
                             "title": src.title, "url": src.url, "fetched_at": entry["fetched_at"],
                             "fields": fields}
    FACTS_PATH.write_text(json.dumps(facts, indent=2, ensure_ascii=False))
    print(f"facts for {len(facts)} funds -> {FACTS_PATH.relative_to(ROOT)}")
