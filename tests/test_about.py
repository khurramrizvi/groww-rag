import pytest

from rag.about import TOPICS, about_answer, detect_about
from rag.pipeline import answer, first_sentences


@pytest.mark.parametrize("q,topic", [
    ("hi", "greeting"), ("Hello there!", "greeting"), ("good morning", "greeting"),
    ("thanks", "thanks"), ("Thank you so much", "thanks"),
    ("Who are you?", "identity"), ("Are you an AI?", "identity"), ("What is this app?", "identity"),
    ("What can you do?", "capabilities"), ("help", "capabilities"), ("What questions can I ask?", "capabilities"),
    ("Which funds do you cover?", "coverage"), ("Do you cover SBI funds?", "coverage"),
    ("Where does your data come from?", "sources"), ("Can I trust your answers?", "sources"),
    ("Is this information official?", "sources"),
    ("When was your data last updated?", "freshness"),
    ("Do you store my questions?", "privacy"),
    ("How do you work?", "how"), ("What model do you use?", "how"),
    ("Can you give investment advice?", "advice_policy"),
])
def test_detects_questions_about_the_assistant(q, topic):
    assert detect_about(q) == topic


@pytest.mark.parametrize("q", [
    "What can you tell me about HDFC Mid Cap exit load?",
    "Who is the fund manager of HDFC Flexi Cap?",
    "What is the riskometer?",
    "When was HDFC ELSS launched?",
    "How does ELSS lock-in work?",
    "Hi, what is the expense ratio of HDFC Mid Cap?",
    "Is the exit load of HDFC Mid Cap correct?",
    "How do I download my capital-gains statement?",
    "Should I buy HDFC ELSS?",
])
def test_fund_questions_are_not_small_talk(q):
    assert detect_about(q) is None


@pytest.mark.parametrize("topic", [name for name, _ in TOPICS])
def test_about_answers_are_short(topic):
    text, _ = about_answer(topic)
    assert text and first_sentences(text) == text.strip()


def test_about_runs_after_pii_check():
    assert answer("hi, my PAN is ABCDE1234F").type == "pii_rejected"


def test_about_response_shape():
    r = answer("Which funds do you cover?")
    assert r.type == "about" and "HDFC Mid Cap Fund" in r.answer
    assert answer("Can you give investment advice?").citation["url"].startswith("https://www.amfiindia.com")
