"""Grounded answer generation with Groq.

The model returns only the answer text and the id of the chunk it used.
The citation URL and date are attached later by code, so links can't be invented.
"""

import json
import re
from dataclasses import dataclass
from functools import lru_cache

import groq

from rag.config import settings
from rag.phase4_retrieval import RetrievedChunk

SYSTEM_PROMPT = """You answer factual questions about HDFC Mutual Fund schemes using ONLY the context.
Rules:
- At most 3 sentences. Plain, neutral language. Name the scheme when the answer is scheme-specific.
- No advice, opinions, recommendations, predictions, or return/performance figures.
- If the context does not contain the answer, set "answer" to null.
- Do not include URLs.
Respond with JSON only: {"answer": string|null, "source_chunk_id": string|null}
source_chunk_id must be the id of the single context chunk that best supports the answer."""


class GenerationUnavailable(Exception):
    """Groq timed out or rate-limited twice."""


@dataclass
class GenResult:
    answer: str | None
    source_chunk_id: str | None


@lru_cache(maxsize=1)
def _client() -> groq.Groq:
    return groq.Groq(api_key=settings.groq_api_key, timeout=20, max_retries=3)  # SDK backs off, honours Retry-After


def build_context(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(f"[{c.chunk_id}] ({c.metadata['title']}) {c.text}" for c in chunks)


def parse(raw: str) -> GenResult:
    raw = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S)
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return GenResult(None, None)
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return GenResult(None, None)
    answer = data.get("answer")
    answer = answer.strip() if isinstance(answer, str) and answer.strip() else None
    return GenResult(answer, data.get("source_chunk_id") or None)


def _call(messages, **extra):
    return _client().chat.completions.create(
        model=settings.groq_model, temperature=0, max_tokens=300, messages=messages, **extra)


def generate(question: str, chunks: list[RetrievedChunk]) -> GenResult:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{build_context(chunks)}\n\nQuestion: {question}"},
    ]
    try:
        try:
            resp = _call(messages, response_format={"type": "json_object"}, reasoning_format="hidden")
        except groq.BadRequestError:
            resp = _call(messages)  # model doesn't support those options: plain call, parse JSON ourselves
    except (groq.APITimeoutError, groq.RateLimitError, groq.APIConnectionError, groq.InternalServerError) as e:
        raise GenerationUnavailable(str(e)) from e
    return parse(resp.choices[0].message.content)
