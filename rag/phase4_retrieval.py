"""Phase 4 — Retrieval (hybrid).

1. Scheme + field both recognised -> fetch that fact chunk directly (exact path).
2. Otherwise two searches, merged by reciprocal rank fusion (RRF):
   - vector search in ChromaDB (meaning), filtered to the scheme when one is named,
     falling back to an unfiltered search if the filtered results are weak;
   - keyword search (BM25) for exact terms that vector search misses.

    python -m rag.phase4_retrieval "how do I change my nominee"
"""

import sys
from dataclasses import dataclass

from rag import keyword
from rag.config import settings
from rag.phase3_embedding import embed_texts, get_collection
from rag.schemes import SCHEMES, detect_field, detect_scheme

CANDIDATES = 10        # per search, before fusion
RRF_K = 60             # standard RRF constant
KEYWORD_COVERAGE = 0.6  # idf-weighted share of query terms a keyword hit must contain to count as relevant


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    metadata: dict
    similarity: float        # vector cosine similarity (0 when found by keyword only)
    keyword_coverage: float = 0.0


def _from_query(res) -> list[RetrievedChunk]:
    return [RetrievedChunk(i, d, m, round(1 - dist, 4))
            for i, d, m, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])]


def _search(question: str, k: int, where: dict | None) -> list[RetrievedChunk]:
    res = get_collection().query(query_embeddings=embed_texts([question]), n_results=k, where=where,
                                 include=["documents", "metadatas", "distances"])
    return _from_query(res)


def _vector(question: str, scheme: str | None) -> list[RetrievedChunk]:
    if scheme:
        results = _search(question, CANDIDATES, {"scheme": {"$in": [scheme, "ALL"]}})
        if results and results[0].similarity >= settings.min_similarity:
            return results
    return _search(question, CANDIDATES, None)


def retrieve(question: str, k: int | None = None) -> list[RetrievedChunk]:
    k = k or settings.top_k
    scheme, field = detect_scheme(question), detect_field(question)
    exact = []
    if scheme and field:
        got = get_collection().get(ids=[f"{SCHEMES[scheme]}::{field}"], include=["documents", "metadatas"])
        exact = [RetrievedChunk(i, d, m, 1.0, 1.0) for i, d, m in zip(got["ids"], got["documents"], got["metadatas"])]

    vector = _vector(question, scheme)
    # No fund named: skip per-fund fact sentences, which would crowd out general explanations.
    kw = keyword.search(question, CANDIDATES, {scheme, "ALL"} if scheme else None, exclude_facts=not scheme)

    fused: dict[str, float] = {}
    by_id: dict[str, RetrievedChunk] = {}
    for rank, r in enumerate(vector):
        fused[r.chunk_id] = fused.get(r.chunk_id, 0) + 1 / (RRF_K + rank)
        by_id[r.chunk_id] = r
    for rank, h in enumerate(kw):
        cid = h.chunk["chunk_id"]
        fused[cid] = fused.get(cid, 0) + 1 / (RRF_K + rank)
        if cid in by_id:
            by_id[cid].keyword_coverage = h.coverage
        else:
            meta = {key: v for key, v in h.chunk.items() if key not in ("chunk_id", "text")}
            by_id[cid] = RetrievedChunk(cid, h.chunk["text"], meta, 0.0, h.coverage)

    seen = {c.chunk_id for c in exact}
    ranked = [by_id[cid] for cid in sorted(fused, key=fused.get, reverse=True) if cid not in seen]
    return (exact + ranked)[:k]


def is_relevant(chunks: list[RetrievedChunk]) -> bool:
    """Enough evidence to ask the LLM: a close vector match, or a chunk holding the query's key terms."""
    return any(c.similarity >= settings.min_similarity or c.keyword_coverage >= KEYWORD_COVERAGE for c in chunks)


def main():
    question = " ".join(sys.argv[1:]) or "exit load of HDFC mid cap"
    print(f"Q: {question}\n   scheme={detect_scheme(question)} field={detect_field(question)}\n")
    chunks = retrieve(question)
    for rank, r in enumerate(chunks, start=1):
        print(f"{rank}. vec {r.similarity:.3f} kw {r.keyword_coverage:.2f}  {r.chunk_id}\n   {r.metadata['source_url']}\n"
              f"   {r.text[:120].replace(chr(10), ' ')}…\n")
    print("relevant:", is_relevant(chunks))


if __name__ == "__main__":
    main()
