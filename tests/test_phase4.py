import pytest

from rag.config import settings
from rag.phase3_embedding import INDEX_INFO
from rag.schemes import detect_field, detect_scheme

needs_index = pytest.mark.skipif(not INDEX_INFO.exists(), reason="run Phase 3 first")


@pytest.mark.parametrize("q,scheme", [
    ("exit load of hdfc midcap", "HDFC Mid Cap Fund"),
    ("HDFC Top 100 expense ratio", "HDFC Large Cap Fund"),
    ("tax saver lock-in", "HDFC ELSS Tax Saver Fund"),
    ("HDFC Large and Mid Cap Fund exit load", None),  # not a scheme we cover
    ("compare large cap and mid cap", None),          # two schemes -> no single filter
])
def test_detect_scheme(q, scheme):
    assert detect_scheme(q) == scheme


@pytest.mark.parametrize("q,field", [
    ("What is the TER?", "expense_ratio"), ("min sip?", "min_sip"),
    ("minimum lump sum", "min_lumpsum"), ("lock in period", "lock_in"),
])
def test_detect_field(q, field):
    assert detect_field(q) == field


@needs_index
@pytest.mark.parametrize("q,expect", [
    ("Expense ratio of HDFC Large Cap Fund?", "hdfc-large-cap::expense_ratio"),
    ("What is the ELSS lock-in?", "hdfc-elss::lock_in"),
    ("Minimum SIP for HDFC Flexi Cap?", "hdfc-flexi-cap::min_sip"),
    ("Benchmark of HDFC Mid Cap?", "hdfc-mid-cap::benchmark"),
    ("How to download capital gains statement?", "doc_type:statement_guide"),
    ("What is a riskometer?", "doc_type:riskometer"),
])
def test_top1(q, expect):
    from rag.phase4_retrieval import retrieve

    top = retrieve(q)[0]
    if expect.startswith("doc_type:"):
        assert top.metadata["doc_type"] == expect.split(":")[1]
    else:
        assert top.chunk_id == expect


@needs_index
@pytest.mark.parametrize("q", ["weather in Mumbai", "best pizza recipe", "tell me a joke"])
def test_off_topic_below_threshold(q):
    from rag.phase4_retrieval import retrieve

    assert retrieve(q)[0].similarity < settings.min_similarity
