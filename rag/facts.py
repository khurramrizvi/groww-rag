"""Answers that list one fact across several funds ("exit load of large cap and mid cap",
"expense ratio of all funds", "which fund has the lowest expense ratio").

Built from data/facts.json (raw values from the Groww pages), not the LLM, with one source
link per fund.
"""

import json
import re
from functools import lru_cache

from rag.config import FACTS_PATH
from rag.schemes import SCHEMES, detect_field, find_schemes

FIELD_LABELS = {
    "expense_ratio": "Expense ratio", "exit_load": "Exit load", "min_sip": "Minimum SIP",
    "min_lumpsum": "Minimum lump sum", "lock_in": "Lock-in", "riskometer": "Riskometer",
    "benchmark": "Benchmark", "fund_manager": "Fund managers", "launch_date": "Launch date",
}
NUMERIC = {"expense_ratio", "min_sip", "min_lumpsum"}

ALL_FUNDS = re.compile(
    r"\b(all|each|every|both|these|your)\b.{0,20}\b(funds?|schemes?)\b|"
    r"\b(all|the) (4|four)\b|\b(funds?|schemes?) you cover\b|"
    r"\bwhich (hdfc )?(fund|scheme)s? (has|have|is|are)\b.*\b(lowest|highest|minimum|maximum|cheapest|least|most|no|nil)\b|"
    r"\b(lowest|highest|cheapest)\b.*\b(fund|scheme)s?\b", re.I)
# A request for advice is never turned into a fact list ("which fund is best").
ADVICE_WORDS = re.compile(r"\b(should|recommend|best|better|worth|good|suitable|invest in|prefer)\b", re.I)


@lru_cache(maxsize=1)
def _facts() -> dict:
    return json.loads(FACTS_PATH.read_text()) if FACTS_PATH.exists() else {}


def detect_multi(question: str) -> tuple[list[str], str] | None:
    """Return (schemes, field) when the question asks one fact about several funds."""
    field = detect_field(question)
    if field not in FIELD_LABELS or ADVICE_WORDS.search(question):
        return None
    schemes = find_schemes(question)
    if len(schemes) >= 2:
        return schemes, field
    if not schemes and ALL_FUNDS.search(question):
        return list(SCHEMES), field
    return None


def _format(field: str, value: str) -> str:
    v = value.strip().rstrip(".")
    if field == "expense_ratio":
        return f"{v}%"
    if field in ("min_sip", "min_lumpsum"):
        return f"₹{v}"
    if field == "exit_load":
        return re.sub(r"^exit load of\s+", "", v, flags=re.I)
    return v


def _short(name: str) -> str:
    return re.sub(r"\s+(Direct( Plan)?( Growth)?)$", "", name)


def compose(schemes: list[str], field: str, question: str) -> tuple[str, list[dict], str | None] | None:
    """Return (answer text, citations, oldest fetch date), or None if a value is missing."""
    facts = _facts()
    rows = []
    for s in schemes:
        f = facts.get(s)
        if not f or field not in f["fields"]:
            return None
        rows.append((s, f))
    label = FIELD_LABELS[field]
    parts = [f"{_short(s)} {_format(field, f['fields'][field])}" for s, f in rows]
    text = f"{label} (Direct plans): " + "; ".join(parts) + "."

    if field in NUMERIC and len(rows) > 1:
        values = [(float(re.sub(r"[^\d.]", "", f["fields"][field]) or 0), s) for s, f in rows]
        if re.search(r"\b(highest|maximum|most)\b", question, re.I):
            _, s = max(values)
            text += f" Highest: {_short(s)}."
        elif re.search(r"\b(lowest|minimum|cheapest|least)\b", question, re.I):
            _, s = min(values)
            text += f" Lowest: {_short(s)}."

    citations = [{"title": f["title"], "url": f["url"]} for _, f in rows]
    oldest = min(f["fetched_at"] for _, f in rows)
    return text, citations, oldest
