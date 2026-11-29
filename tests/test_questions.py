"""Follow-ups, multi-fund answers, guardrail phrasings, specific not-found replies, keyword search."""

import pytest

from rag import facts, followup, keyword
from rag.guardrails import classify_intent
from rag.pipeline import Response, answer, first_sentences

MID = "HDFC Mid Cap Fund"


# ---------- follow-ups ----------

@pytest.mark.parametrize("q", ["What about its benchmark?", "and the lock-in?", "What is the exit load of this fund?"])
def test_follow_up_uses_previous_fund(q):
    resolved, unclear = followup.resolve(q, {"scheme": MID})
    assert not unclear and MID in resolved


@pytest.mark.parametrize("q", ["What about its benchmark?", "and the lock-in?", "Same for the exit load?"])
def test_follow_up_without_previous_fund_asks(q):
    assert followup.resolve(q, None) == (q, True)


@pytest.mark.parametrize("q", ["What is exit load and how is it calculated?", "What is NAV?", "Can I withdraw ELSS early?"])
def test_general_questions_are_not_follow_ups(q):
    assert followup.resolve(q, None) == (q, False)


def test_follow_up_carries_field_to_new_fund():
    resolved, _ = followup.resolve("what about large cap?", {"scheme": MID, "field": "exit_load"})
    assert resolved.startswith("exit load of")


def test_context_from_browser_is_validated():
    assert followup.clean_context({"scheme": "Evil Fund", "field": "drop table"}) == {}


def test_clarify_response():
    r = answer("What about its benchmark?")
    assert r.type == "clarify" and "Which fund" in r.answer


# ---------- several funds ----------

@pytest.mark.parametrize("q,n", [
    ("Expense ratio of all 4 funds", 4),
    ("What is the exit load of HDFC Large Cap and HDFC Mid Cap?", 2),
    ("Which HDFC fund has the lowest expense ratio?", 4),
    ("Minimum SIP of each fund", 4),
])
def test_detect_multi(q, n):
    schemes, _ = facts.detect_multi(q)
    assert len(schemes) == n


@pytest.mark.parametrize("q", ["Which fund is best?", "Is large cap better than mid cap?", "Expense ratio of HDFC Mid Cap"])
def test_not_multi(q):
    assert facts.detect_multi(q) is None


def test_multi_answer_has_a_link_per_fund_and_stays_short():
    r = answer("Which HDFC fund has the lowest expense ratio?")
    assert r.type == "answer" and len(r.citations) == 4
    assert "Lowest: HDFC Mid Cap Fund" in r.answer
    assert first_sentences(r.answer) == r.answer


# ---------- guardrail phrasings ----------

@pytest.mark.parametrize("q,intent", [
    ("Is HDFC ELSS good for tax saving?", "advice"),
    ("How much tax will I save with ELSS?", "advice"),
    ("Is HDFC Mid Cap right for me?", "advice"),
    ("Has HDFC Flexi Cap beaten its benchmark?", "performance"),
    ("Has it outperformed the Nifty?", "performance"),
    ("Is HDFC mid cap risky?", "factual"),
    ("Who is HDFC ELSS suitable for?", "factual"),
])
def test_new_phrasings(q, intent):
    assert classify_intent(q) == intent


# ---------- specific not-found replies ----------

@pytest.mark.parametrize("q,needle,url_part", [
    ("What is the NAV of HDFC ELSS today?", "change every day", "hdfc-elss"),
    ("What is the AUM of HDFC Mid Cap?", "change every day", "hdfc-mid-cap"),
    ("Expense ratio of SBI Bluechip?", "I only cover", "amc/hdfc-mutual-funds"),
    ("What is HDFC Balanced Advantage exit load?", "I only cover", "amc/hdfc-mutual-funds"),
])
def test_specific_not_found(q, needle, url_part):
    r = answer(q)
    assert r.type == "not_found" and needle in r.answer and url_part in r.citation["url"]


# ---------- keyword search ----------

def test_keyword_index_ignores_fund_names():
    assert "tax" not in keyword.tokenize(keyword.FUND_NAMES.sub(" ", "HDFC ELSS Tax Saver Fund Direct Plan Growth"))


def test_keyword_finds_nominee_passage():
    hits = keyword.search("appoint a nominee", 5)
    assert any("nominee" in h.chunk["text"].lower() for h in hits)


# ---------- response shape ----------

def test_single_citation_fills_citations():
    r = Response("answer", "x", {"title": "t", "url": "u"})
    assert r.citations == [{"title": "t", "url": "u"}]
