import pytest

from rag.config import CHUNKS_PATH
from rag.phase2_chunking import count_tokens, load_chunks, looks_like_performance, split_text
from rag.sources import load_sources

SOURCES = {s.id: s for s in load_sources()}
REQUIRED_FACTS = ["expense_ratio", "exit_load", "min_sip", "riskometer", "benchmark", "lock_in"]


def test_split_respects_budget_and_overlaps():
    text = " ".join(f"Sentence number {i} talks about exit loads." for i in range(200))
    parts = split_text(text, max_tokens=50, overlap=10)
    assert len(parts) > 5
    assert all(count_tokens(p) <= 50 for p in parts)
    assert parts[0].split()[-1] in parts[1]  # overlap carries the tail forward


def test_performance_table_detected():
    assert looks_like_performance("Scheme returns (%) 1 year 12.3% 3 years 15.1% 5 years 18.2% Benchmark 11.0%")
    assert not looks_like_performance("The exit load is 1% if redeemed within 1 year.")


needs_data = pytest.mark.skipif(not CHUNKS_PATH.exists(), reason="run Phase 2 first")


@pytest.fixture(scope="module")
def chunks():
    return load_chunks()


@needs_data
def test_every_chunk_fits_the_model(chunks):
    assert max(count_tokens(c["text"]) for c in chunks) <= 256


@needs_data
def test_every_chunk_has_an_approved_source(chunks):
    for c in chunks:
        assert c["source_url"] == SOURCES[c["source_id"]].url
        assert c["fetched_at"]
        assert all(isinstance(v, str) for v in c.values())  # ChromaDB metadata can't hold None


@needs_data
@pytest.mark.parametrize("sid", ["hdfc-large-cap", "hdfc-flexi-cap", "hdfc-elss", "hdfc-mid-cap"])
def test_fact_chunks_for_each_scheme(chunks, sid):
    ids = {c["chunk_id"] for c in chunks}
    assert all(f"{sid}::{f}" in ids for f in REQUIRED_FACTS)


@needs_data
def test_link_only_sources_not_chunked(chunks):
    link_only = {s.id for s in SOURCES.values() if not s.index}
    assert not any(c["source_id"] in link_only for c in chunks)
