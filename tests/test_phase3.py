import json

import pytest

from rag.config import CHUNKS_PATH
from rag.phase3_embedding import INDEX_INFO, get_collection, run_embedding

pytestmark = pytest.mark.skipif(not INDEX_INFO.exists(), reason="run Phase 3 first")


def test_count_matches_chunks():
    n_chunks = len(CHUNKS_PATH.read_text().splitlines())
    assert get_collection().count() == n_chunks


def test_rerun_is_idempotent():
    before = get_collection().count()
    run_embedding()
    assert get_collection().count() == before


def test_vectors_are_384_dim():
    got = get_collection().get(limit=1, include=["embeddings"])
    assert len(got["embeddings"][0]) == 384
    assert json.loads(INDEX_INFO.read_text())["dimension"] == 384
