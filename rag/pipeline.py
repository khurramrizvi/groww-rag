"""End-to-end question answering: guardrails -> retrieval -> generation -> post-processing.

    python -m rag.pipeline "Exit load of HDFC Mid Cap?"
"""

import json
import logging
import re
import sys
import time
from dataclasses import asdict, dataclass
from functools import lru_cache

from rag import facts, followup
from rag import guardrails as g
from rag.about import about_answer, detect_about
from rag.generation import GenerationUnavailable, generate
from rag.phase1_loading import load_manifest
from rag.phase4_retrieval import RetrievedChunk, is_relevant, retrieve
from rag.schemes import SCHEMES, detect_field, detect_scheme
from rag.sources import load_sources

log = logging.getLogger("mf_faq")
MAX_QUESTION_CHARS = 500
MAX_SENTENCES = 3
LLM_CONTEXT = 6  # passages sent to the LLM (token budget: ~170 tokens each)
# Plain "what is X of fund Y" lookups; "how is the exit load calculated for Y" still goes to the LLM.
DIRECT = re.compile(r"^\s*(what('s| is| are)?|which|who|tell me|show me|give me|is|does|has|whats)?\b"
                    r"(?!.*\b(how|why|calculat\w*|explain|mean\w*|work\w*|apply|applies|when does)\b)", re.I)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z₹\"'(])")
_URL = re.compile(r"https?://\S+")
_RETURN_CLAIM = re.compile(r"\d+(\.\d+)?\s?%.{0,40}\b(returns?|cagr|grew|gained)\b|"
                           r"\b(returns?|cagr|grew|gained)\b.{0,40}\d+(\.\d+)?\s?%", re.I)


@dataclass
class Response:
    type: str  # answer | about | clarify | refusal | pii_rejected | not_found
    answer: str
    citation: dict | None = None          # the main source (first of `citations`)
    last_updated: str | None = None
    citations: list | None = None         # all sources; several when an answer covers several funds
    context: dict | None = None           # fund + fact this answer was about, sent back with a follow-up

    def __post_init__(self):
        if self.citations is None:
            self.citations = [self.citation] if self.citation else []
        if self.citation is None and self.citations:
            self.citation = self.citations[0]

    def to_dict(self) -> dict:
        return asdict(self)


@lru_cache(maxsize=1)
def _links() -> dict[str, dict]:
    """Fixed links for refusals, resolved from sources.yaml flags."""
    sources = load_sources()
    manifest = load_manifest()

    def cite(src):
        return {"title": src.title, "url": src.url, "fetched_at": manifest.get(src.id, {}).get("fetched_at")}

    links = {
        "advice": cite(next(s for s in sources if s.refusal_link)),
        "performance": cite(next(s for s in sources if s.performance_link)),
        "not_found": cite(next(s for s in sources if s.doc_type == "amc_page")),
    }
    for scheme, source_id in SCHEMES.items():  # each fund's own page
        links[scheme] = cite(next(s for s in sources if s.id == source_id))
    return links


def _template(kind: str, message: str, rtype="refusal") -> Response:
    link = _links()[kind]
    return Response(rtype, message, {"title": link["title"], "url": link["url"]}, None)


def first_sentences(text: str, n=MAX_SENTENCES) -> str:
    parts = _SENTENCE_END.split(text.strip())
    return " ".join(parts[:n]).strip()


def postprocess(answer: str, source_chunk_id: str | None, chunks: list[RetrievedChunk]) -> Response:
    chosen = next((c for c in chunks if c.chunk_id == source_chunk_id), chunks[0])
    text = first_sentences(_URL.sub("", answer).strip())
    if _RETURN_CLAIM.search(text):
        return _template("performance", g.PERFORMANCE_MESSAGE)
    meta = chosen.metadata
    return Response("answer", text, {"title": meta["title"], "url": meta["source_url"]}, meta["fetched_at"])


def _cite(key: str) -> dict:
    link = _links()[key]
    return {"title": link["title"], "url": link["url"]}


def not_found(question: str) -> Response:
    """Say why nothing was found and point to the most useful page."""
    scheme = detect_scheme(question)
    if g.OTHER_FUND.search(question):
        return Response("not_found", g.OTHER_FUND_MESSAGE, _cite("not_found"))
    if scheme:
        return Response("not_found", g.SCHEME_NOT_FOUND_MESSAGE.format(scheme=scheme), _cite(scheme),
                        context={"scheme": scheme})
    return Response("not_found", g.NOT_FOUND_MESSAGE, _cite("not_found"))


def answer(question: str, context: dict | None = None) -> Response:
    """context: {"scheme", "field"} of the previous answer, for follow-up questions."""
    question = (question or "").strip()[:MAX_QUESTION_CHARS]
    if not question:
        raise ValueError("question is empty")

    if g.detect_pii(question):
        return Response("pii_rejected", g.PII_MESSAGE)

    topic = detect_about(question)  # questions about the assistant itself
    if topic:
        text, updated = about_answer(topic)
        citation = _cite("advice") if topic == "advice_policy" else None
        return Response("about", text, citation, updated)

    question, unclear = followup.resolve(question, context)
    if unclear:
        return Response("clarify", followup.CLARIFY_MESSAGE)

    multi = facts.detect_multi(question)  # one fact across several funds
    if multi:
        composed = facts.compose(*multi, question)
        if composed:
            text, citations, updated = composed
            return Response("answer", text, last_updated=updated, citations=citations,
                            context={"field": multi[1]})

    intent = g.classify_intent(question)
    if intent == "advice":
        return _template("advice", g.ADVICE_MESSAGE)
    if intent == "performance":
        return _template("performance", g.PERFORMANCE_MESSAGE)

    scheme, field = detect_scheme(question), detect_field(question)
    if g.OTHER_FUND.search(question) and not scheme:
        return not_found(question)
    if g.DAILY.search(question) and (scheme or re.search(r"\b(today|current|latest|now)\b", question, re.I)):
        return Response("not_found", g.DAILY_MESSAGE, _cite(scheme or "not_found"),
                        context={"scheme": scheme} if scheme else None)

    chunks = retrieve(question)
    if not chunks or not is_relevant(chunks):
        return not_found(question)

    ctx = {k: v for k, v in (("scheme", scheme), ("field", field)) if v} or None
    # A direct lookup ("expense ratio of HDFC Mid Cap") is answered by its fact sentence as is:
    # instant, exact, and no LLM tokens (Groq's free tier allows 8,000 tokens a minute).
    if scheme and field and chunks[0].chunk_id == f"{SCHEMES[scheme]}::{field}" and DIRECT.search(question):
        meta = chunks[0].metadata
        return Response("answer", chunks[0].text, {"title": meta["title"], "url": meta["source_url"]},
                        meta["fetched_at"], context=ctx)

    try:
        result = generate(question, chunks[:LLM_CONTEXT])
    except GenerationUnavailable:
        return _template("not_found", g.BUSY_MESSAGE, "not_found")
    if not result.answer:
        return not_found(question)
    resp = postprocess(result.answer, result.source_chunk_id, chunks)
    if resp.type == "answer":
        resp.context = ctx
    return resp


def answer_logged(question: str, context: dict | None = None) -> Response:
    """answer() plus a privacy-safe log line: never the question text."""
    start = time.perf_counter()
    resp = answer(question, context)
    log.info("type=%s latency_ms=%d url=%s", resp.type, (time.perf_counter() - start) * 1000,
             (resp.citation or {}).get("url", "-"))
    return resp


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Exit load of HDFC Mid Cap?"
    print(json.dumps(answer(q).to_dict(), indent=2, ensure_ascii=False))
