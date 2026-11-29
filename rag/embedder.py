"""all-MiniLM-L6-v2 embeddings via ONNX Runtime (ChromaDB's bundled build of the model).

Same model and output as sentence-transformers (verified: cosine 1.0, normalised 384-dim),
without PyTorch, so the app fits a serverless bundle.

The model ships in the repo (models/all-MiniLM-L6-v2/onnx/, Apache-2.0) so nothing is
downloaded at runtime: on Vercel, concurrent cold starts downloading into /tmp produced
corrupted model files.
"""

import os
import threading
from functools import lru_cache
from pathlib import Path

from rag.config import ROOT

ON_VERCEL = bool(os.environ.get("VERCEL"))
MODEL_LABEL = "all-MiniLM-L6-v2 (ONNX)"
MODEL_DIR = ROOT / "models" / "all-MiniLM-L6-v2"  # contains onnx/model.onnx + tokenizer files

_lock = threading.Lock()


@lru_cache(maxsize=1)
def _model_unlocked():
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    if not (MODEL_DIR / "onnx" / "model.onnx").exists():
        raise FileNotFoundError(f"ONNX model missing at {MODEL_DIR}/onnx")
    ONNXMiniLM_L6_V2.DOWNLOAD_PATH = MODEL_DIR  # files present -> chromadb skips its download
    return ONNXMiniLM_L6_V2()


def _model():
    with _lock:  # one load per process, even with concurrent first requests
        return _model_unlocked()


def embed_texts(texts: list[str]) -> list[list[float]]:
    return [list(map(float, v)) for v in _model()(texts)]


def warm_up() -> None:
    """Load the model before the first real request."""
    embed_texts(["warm up"])


@lru_cache(maxsize=1)
def tokenizer():
    """The model's own tokenizer, without truncation, for counting chunk tokens."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(MODEL_DIR / "onnx" / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    return tok


def count_tokens(text: str) -> int:
    return len(tokenizer().encode(text, add_special_tokens=False).ids)
