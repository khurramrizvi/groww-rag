"""Phase 4 — Retrieval.

1. Scheme + field both recognised -> fetch that fact chunk directly (exact path).
2. Otherwise vector search in ChromaDB, filtered to the scheme when one is named,
   falling back to an unfiltered search if the filtered results are weak.

    python -m rag.phase4_retrieval "exit load of HDFC mid cap"
"""

import sys
from dataclasses import dataclass

from rag.config import settings
from rag.phase3_embedding import embed_texts, get_collection
from rag.schemes import SCHEMES, detect_field, detect_scheme


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    metadata: dict
    similarity: float


def _from_query(res) -> list[RetrievedChunk]:
    return [RetrievedChunk(i, d, m, round(1 - dist, 4))
            for i, d, m, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])]


def _search(question: str, k: int, where: dict | None) -> list[RetrievedChunk]:
    res = get_collection().query(query_embeddings=embed_texts([question]), n_results=k, where=where,
                                 include=["documents", "metadatas", "distances"])
    return _from_query(res)


def retrieve(question: str, k: int | None = None) -> list[RetrievedChunk]:
    k = k or settings.top_k
    scheme, field = detect_scheme(question), detect_field(question)
    exact = []
    if scheme and field:
        got = get_collection().get(ids=[f"{SCHEMES[scheme]}::{field}"], include=["documents", "metadatas"])
        exact = [RetrievedChunk(i, d, m, 1.0) for i, d, m in zip(got["ids"], got["documents"], got["metadatas"])]

    if scheme:
        results = _search(question, k, {"scheme": {"$in": [scheme, "ALL"]}})
        if not results or results[0].similarity < settings.min_similarity:
            results = _search(question, k, None)
    else:
        results = _search(question, k, None)

    seen = {c.chunk_id for c in exact}
    merged = exact + [r for r in results if r.chunk_id not in seen]
    return sorted(merged, key=lambda r: r.similarity, reverse=True)[:k]


def main():
    question = " ".join(sys.argv[1:]) or "exit load of HDFC mid cap"
    print(f"Q: {question}\n   scheme={detect_scheme(question)} field={detect_field(question)}\n")
    for rank, r in enumerate(retrieve(question), start=1):
        print(f"{rank}. {r.similarity:.3f}  {r.chunk_id}\n   {r.metadata['source_url']}\n"
              f"   {r.text[:120].replace(chr(10), ' ')}…\n")


if __name__ == "__main__":
    main()
