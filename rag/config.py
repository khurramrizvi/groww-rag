"""Central settings. Every module reads configuration from here."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_PATH = RAW_DIR / "manifest.json"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
FACTS_PATH = DATA_DIR / "facts.json"
SOURCES_PATH = ROOT / "sources.yaml"


@dataclass(frozen=True)
class Settings:
    groq_api_key: str
    groq_model: str
    embed_model: str
    chroma_path: Path
    collection: str
    top_k: int
    min_similarity: float


def _load() -> Settings:
    chroma = Path(os.getenv("CHROMA_PATH", "data/chroma"))
    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY", ""),
        groq_model=os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"),
        embed_model=os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        chroma_path=chroma if chroma.is_absolute() else ROOT / chroma,
        collection=os.getenv("COLLECTION", "hdfc_mf_faq"),
        top_k=int(os.getenv("TOP_K", "8")),
        min_similarity=float(os.getenv("MIN_SIMILARITY", "0.35")),
    )


settings = _load()


def load_chunks() -> list[dict]:
    """Read Phase 2 output (shared by Phase 3 and tests without importing the chunker)."""
    import json

    return [json.loads(line) for line in CHUNKS_PATH.read_text().splitlines()]

if __name__ == "__main__":
    shown = {k: ("***" if k == "groq_api_key" and v else v) for k, v in vars(settings).items()}
    print(shown)
