"""all-MiniLM-L6-v2 embeddings via ONNX Runtime (ChromaDB's bundled build of the model).

Same model and output as sentence-transformers (verified: cosine 1.0, normalised 384-dim),
without PyTorch, so the app fits a serverless bundle.
"""

import os
from functools import lru_cache
from pathlib import Path

ON_VERCEL = bool(os.environ.get("VERCEL"))
MODEL_LABEL = "all-MiniLM-L6-v2 (ONNX)"


@lru_cache(maxsize=1)
def _model():
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    if ON_VERCEL:  # only /tmp is writable on Vercel; the model downloads there on cold start
        ONNXMiniLM_L6_V2.DOWNLOAD_PATH = Path("/tmp/onnx_models/all-MiniLM-L6-v2")
    return ONNXMiniLM_L6_V2()


def embed_texts(texts: list[str]) -> list[list[float]]:
    return [list(map(float, v)) for v in _model()(texts)]


def warm_up() -> None:
    """Download (if needed) and load the model before the first real request."""
    embed_texts(["warm up"])


@lru_cache(maxsize=1)
def tokenizer():
    """The model's own tokenizer, without truncation, for counting chunk tokens."""
    from tokenizers import Tokenizer

    warm_up()
    tok = Tokenizer.from_file(str(Path(_model().DOWNLOAD_PATH) / "onnx" / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    return tok


def count_tokens(text: str) -> int:
    return len(tokenizer().encode(text, add_special_tokens=False).ids)
