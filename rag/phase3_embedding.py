"""Phase 3 — Embedding.

Encodes every chunk with all-MiniLM-L6-v2 and upserts it into a persistent ChromaDB
collection (cosine distance). Re-running is idempotent: chunk_id is the vector id.
"""

import json
from datetime import date
from functools import lru_cache

import chromadb

from rag.config import settings
from rag.phase2_chunking import load_chunks

BATCH = 256
INDEX_INFO = settings.chroma_path / "index_info.json"


@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.embed_model)


def embed_texts(texts: list[str]) -> list[list[float]]:
    return get_embedder().encode(texts, batch_size=64, normalize_embeddings=True).tolist()


@lru_cache(maxsize=1)
def _client():
    return chromadb.PersistentClient(path=str(settings.chroma_path))


def get_collection():
    return _client().get_or_create_collection(settings.collection, metadata={"hnsw:space": "cosine"})


def run_embedding(rebuild: bool = False) -> int:
    if rebuild:
        try:
            _client().delete_collection(settings.collection)
        except Exception:  # collection did not exist yet
            pass
    col = get_collection()
    chunks = load_chunks()
    ids = [c["chunk_id"] for c in chunks]

    stale = set(col.get(include=[])["ids"]) - set(ids)
    if stale:
        col.delete(ids=list(stale))
        print(f"removed {len(stale)} stale vectors")

    for i in range(0, len(chunks), BATCH):
        batch = chunks[i:i + BATCH]
        col.upsert(
            ids=[c["chunk_id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=embed_texts([c["text"] for c in batch]),
            metadatas=[{k: v for k, v in c.items() if k not in ("text", "chunk_id")} for c in batch],
        )
        print(f"  embedded {min(i + BATCH, len(chunks))}/{len(chunks)}")

    count = col.count()
    INDEX_INFO.write_text(json.dumps({
        "model": settings.embed_model,
        "dimension": get_embedder().get_sentence_embedding_dimension(),
        "chunks": count,
        "built_at": date.today().isoformat(),
    }, indent=2))
    print(f"\ncollection '{settings.collection}': {count} vectors")
    return count
