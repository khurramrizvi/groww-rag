"""Phase 3 — Embedding.

Encodes every chunk with all-MiniLM-L6-v2 (ONNX Runtime) and upserts it into a persistent
ChromaDB collection (cosine distance). Re-running is idempotent: chunk_id is the vector id.
"""

import json
import shutil
import tempfile
import threading
from datetime import date
from functools import lru_cache
from pathlib import Path

import chromadb

from rag.config import load_chunks, settings
from rag.embedder import MODEL_LABEL, ON_VERCEL, embed_texts

BATCH = 256
INDEX_INFO = settings.chroma_path / "index_info.json"


def _chroma_dir() -> Path:
    """On Vercel the deployed files are read-only, so ChromaDB runs from a copy in /tmp."""
    if not ON_VERCEL:
        return settings.chroma_path
    tmp = Path("/tmp/chroma")
    if not tmp.exists():
        # Copy to a private folder, then rename into place, so a half-copied index is never used.
        # copyfile (not copy2) so the copy doesn't inherit read-only permissions; SQLite must write.
        staging = Path(tempfile.mkdtemp(prefix="chroma-", dir="/tmp")) / "index"
        shutil.copytree(settings.chroma_path, staging, copy_function=shutil.copyfile)
        for path in [staging, *staging.rglob("*")]:
            path.chmod(0o755 if path.is_dir() else 0o644)
        try:
            staging.rename(tmp)
        except OSError:  # another process finished first; use its copy
            pass
        shutil.rmtree(staging.parent, ignore_errors=True)
    return tmp


_lock = threading.Lock()


@lru_cache(maxsize=1)
def _client_unlocked():
    # Telemetry off: no usage events to a third party, and no ID file written to $HOME.
    return chromadb.PersistentClient(path=str(_chroma_dir()),
                                     settings=chromadb.Settings(anonymized_telemetry=False))


def _client():
    with _lock:  # one copy and one client per process, even with concurrent first requests
        return _client_unlocked()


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
        "model": MODEL_LABEL,
        "dimension": len(embed_texts(["x"])[0]),
        "chunks": count,
        "built_at": date.today().isoformat(),
    }, indent=2))
    print(f"\ncollection '{settings.collection}': {count} vectors")
    return count
