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

from rag import guardrails as g
from rag.about import about_answer, detect_about
from rag.config import settings
from rag.generation import GenerationUnavailable, generate
from rag.phase1_loading import load_manifest
from rag.phase4_retrieval import RetrievedChunk, retrieve
from rag.sources import load_sources

log = logging.getLogger("mf_faq")
MAX_QUESTION_CHARS = 500
MAX_SENTENCES = 3
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z₹\"'(])")
_URL = re.compile(r"https?://\S+")
_RETURN_CLAIM = re.compile(r"\d+(\.\d+)?\s?%.{0,40}\b(returns?|cagr|grew|gained)\b|"
                           r"\b(returns?|cagr|grew|gained)\b.{0,40}\d+(\.\d+)?\s?%", re.I)


@dataclass
class Response:
    type: str  # answer | about | refusal | pii_rejected | not_found
    answer: str
    citation: dict | None = None
    last_updated: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@lru_cache(maxsize=1)
def _links() -> dict[str, dict]:
    """Fixed links for refusals, resolved from sources.yaml flags."""
    sources = load_sources()
    manifest = load_manifest()

    def cite(src):
        return {"title": src.title, "url": src.url, "fetched_at": manifest.get(src.id, {}).get("fetched_at")}

    return {
        "advice": cite(next(s for s in sources if s.refusal_link)),
        "performance": cite(next(s for s in sources if s.performance_link)),
        "not_found": cite(next(s for s in sources if s.doc_type == "amc_page")),
    }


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


def answer(question: str) -> Response:
    question = (question or "").strip()[:MAX_QUESTION_CHARS]
    if not question:
        raise ValueError("question is empty")

    if g.detect_pii(question):
        return Response("pii_rejected", g.PII_MESSAGE)

    topic = detect_about(question)  # questions about the assistant itself
    if topic:
        text, updated = about_answer(topic)
        citation = None
        if topic == "advice_policy":
            link = _links()["advice"]
            citation = {"title": link["title"], "url": link["url"]}
        return Response("about", text, citation, updated)

    intent = g.classify_intent(question)
    if intent == "advice":
        return _template("advice", g.ADVICE_MESSAGE)
    if intent == "performance":
        return _template("performance", g.PERFORMANCE_MESSAGE)

    chunks = retrieve(question)
    if not chunks or chunks[0].similarity < settings.min_similarity:
        return _template("not_found", g.NOT_FOUND_MESSAGE, "not_found")

    try:
        result = generate(question, chunks)
    except GenerationUnavailable:
        return _template("not_found", g.BUSY_MESSAGE, "not_found")
    if not result.answer:
        return _template("not_found", g.NOT_FOUND_MESSAGE, "not_found")
    return postprocess(result.answer, result.source_chunk_id, chunks)


def answer_logged(question: str) -> Response:
    """answer() plus a privacy-safe log line: never the question text."""
    start = time.perf_counter()
    resp = answer(question)
    log.info("type=%s latency_ms=%d url=%s", resp.type, (time.perf_counter() - start) * 1000,
             (resp.citation or {}).get("url", "-"))
    return resp


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Exit load of HDFC Mid Cap?"
    print(json.dumps(answer(q).to_dict(), indent=2, ensure_ascii=False))
