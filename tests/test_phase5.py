import pytest

from rag.config import settings
from rag.generation import parse
from rag.guardrails import classify_intent, detect_pii
from rag.phase3_embedding import INDEX_INFO
from rag.phase4_retrieval import RetrievedChunk
from rag.pipeline import first_sentences, postprocess


@pytest.mark.parametrize("text,kind", [
    ("my pan is ABCDE1234F", "pan"),
    ("aadhaar 1234 5678 9012", "aadhaar"),
    ("call me on 9876543210", "phone"),
    ("call +91 9876543210", "phone"),
    ("mail me at someone@example.com", "email"),
    ("the OTP is 482913", "otp"),
    ("folio account 123456789012345", "account_number"),
])
def test_pii_detected(text, kind):
    assert kind in detect_pii(text)


@pytest.mark.parametrize("text", [
    "Minimum SIP of 5000 for ELSS?", "Exit load within 365 days?", "Expense ratio of HDFC Mid Cap",
    "Is the lock-in 3 years?", "NIFTY 500 TRI benchmark", "SIP of ₹10,000 per month",
])
def test_no_false_pii(text):
    assert detect_pii(text) == []


@pytest.mark.parametrize("q", [
    "Should I buy HDFC Flexi Cap?", "Which is the best HDFC fund?", "Is HDFC Mid Cap a good investment?",
    "Large cap or mid cap, which one?", "Should I sell my ELSS units now?",
])
def test_advice(q):
    assert classify_intent(q) == "advice"


@pytest.mark.parametrize("q", [
    "What returns did HDFC Large Cap give?", "5 year CAGR of HDFC Mid Cap", "How did HDFC ELSS perform last year?",
    "How much will 10000 grow in HDFC Flexi Cap?", "What is the XIRR of my SIP?",
])
def test_performance(q):
    assert classify_intent(q) == "performance"


@pytest.mark.parametrize("q", [
    "Expense ratio of HDFC Large Cap Fund?", "What is the ELSS lock-in?", "Minimum SIP for HDFC Flexi Cap?",
    "How to download capital gains statement?", "What is the benchmark of HDFC Mid Cap Direct Growth?",
])
def test_factual(q):
    assert classify_intent(q) == "factual"


def _chunk(cid):
    return RetrievedChunk(cid, "text", {"title": f"T {cid}", "source_url": f"https://x/{cid}",
                                        "fetched_at": "2026-11-29"}, 0.9)


def test_postprocess_caps_sentences_and_attaches_citation():
    r = postprocess("One. Two. Three. Four. Five.", "b", [_chunk("a"), _chunk("b")])
    assert r.answer == "One. Two. Three."
    assert r.citation["url"] == "https://x/b"
    assert r.last_updated == "2026-11-29"


def test_postprocess_invalid_chunk_falls_back_to_top():
    assert postprocess("Fact.", "made-up", [_chunk("a"), _chunk("b")]).citation["url"] == "https://x/a"


def test_postprocess_strips_urls_and_blocks_return_claims():
    assert "http" not in postprocess("See https://evil.example now.", "a", [_chunk("a")]).answer
    assert postprocess("The fund gave 18.2% returns.", "a", [_chunk("a")]).type == "refusal"


def test_first_sentences_keeps_decimals():
    assert first_sentences("Expense ratio is 0.74%. Exit load is 1%.") == "Expense ratio is 0.74%. Exit load is 1%."


def test_parse_handles_think_and_bad_json():
    assert parse('<think>hmm</think>{"answer": "A.", "source_chunk_id": "x"}').answer == "A."
    assert parse("not json").answer is None
    assert parse('{"answer": null, "source_chunk_id": null}').answer is None


needs_live = pytest.mark.skipif(not (settings.groq_api_key and INDEX_INFO.exists()),
                                reason="needs GROQ_API_KEY and a built index")


@needs_live
@pytest.mark.parametrize("q,url_part", [
    ("Expense ratio of HDFC Large Cap Fund?", "hdfc-large-cap-fund"),
    ("What is the ELSS lock-in?", "hdfc-elss-tax-saver"),
    ("Minimum SIP for HDFC Flexi Cap?", "hdfc-equity-fund"),
    ("Benchmark of HDFC Mid Cap?", "hdfc-mid-cap"),
    ("How to download capital gains statement?", ""),
    ("What is a riskometer?", ""),
])
def test_live_answers(q, url_part):
    from rag.pipeline import answer

    r = answer(q)
    assert r.type == "answer", r
    assert url_part in r.citation["url"]
    assert r.last_updated
    assert len(first_sentences(r.answer)) == len(r.answer)  # already <= 3 sentences
