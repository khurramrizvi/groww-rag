"""Keyword (BM25) search over the chunks, used alongside vector search.

Vector search finds passages with similar meaning; it misses exact terms such as
"nominee" (the SEBI FAQ answer ranked below 30th). BM25 catches those.
Pure Python over data/chunks.jsonl: no extra dependency, ~1,200 chunks.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from rag.config import load_chunks

K1, B = 1.5, 0.75
STOPWORDS = set("""
a an the and or of to in on for with by at from as is are was were be been being do does did can could
will would shall should may might must i me my we our you your it its this that these those what which
who whom whose when where why how about into than then there here if not no yes so such any all each
please tell know get give want need mf fund funds scheme schemes hdfc mutual
""".split())


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for w in words:
        if w in STOPWORDS or len(w) < 2:
            continue
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]  # gains -> gain, nominees -> nominee
        out.append(w)
    return out


@dataclass
class KeywordHit:
    chunk: dict
    score: float
    coverage: float  # idf-weighted share of the query's terms found in the chunk (0-1)


# Fund names repeat in hundreds of chunks ("HDFC ELSS Tax Saver Fund Direct Plan Growth"), so their words
# ("tax", "cap") would match everything. They are left out of the keyword index; vector search and the
# scheme filter already handle which fund a chunk is about.
FUND_NAMES = re.compile(
    r"HDFC\s+(ELSS\s*-?\s*Tax\s*saver|Tax\s*saver|Large\s+Cap|Top\s+100|Flexi\s+Cap|Equity|Mid[- ]?Cap"
    r"(\s+Opportunities)?)(\s+Fund)?(\s+Direct(\s+Plan)?(\s+Growth)?)?", re.I)


def _index_text(chunk: dict) -> str:
    text = chunk["text"]
    if text.startswith(chunk["title"]):  # drop the "<title> (page n): " prefix
        text = text.split(": ", 1)[-1]
    return FUND_NAMES.sub(" ", text)


@lru_cache(maxsize=1)
def _index():
    chunks = load_chunks()
    docs = [Counter(tokenize(_index_text(c))) for c in chunks]
    df = Counter(t for d in docs for t in d)
    n = len(docs)
    avg_len = sum(sum(d.values()) for d in docs) / n
    idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
    max_idf = math.log(1 + (n + 0.5) / 0.5)  # for words never seen in the corpus
    return chunks, docs, idf, avg_len, max_idf


def search(question: str, k: int = 10, schemes: set[str] | None = None,
           exclude_facts: bool = False) -> list[KeywordHit]:
    """exclude_facts: skip per-fund fact sentences (for general questions that name no fund)."""
    chunks, docs, idf, avg_len, max_idf = _index()
    terms = list(dict.fromkeys(tokenize(question)))
    if not terms:
        return []
    weights = {t: idf.get(t, max_idf) for t in terms}
    total = sum(weights.values())
    hits = []
    for chunk, doc in zip(chunks, docs):
        if schemes and chunk["scheme"] not in schemes:
            continue
        if exclude_facts and chunk.get("field"):
            continue
        length = sum(doc.values())
        score, found = 0.0, 0.0
        for t in terms:
            tf = doc.get(t, 0)
            if tf:
                found += weights[t]
                score += weights[t] * tf * (K1 + 1) / (tf + K1 * (1 - B + B * length / avg_len))
        if score:
            hits.append(KeywordHit(chunk, score, found / total))
    hits.sort(key=lambda h: h.score, reverse=True)
    return hits[:k]
