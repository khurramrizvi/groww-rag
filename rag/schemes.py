"""Scheme aliases and field keywords used to route a question."""

import re

# alias (lowercase) -> (canonical scheme name, Groww source id)
SCHEMES = {
    "HDFC Large Cap Fund": "hdfc-large-cap",
    "HDFC Flexi Cap Fund": "hdfc-flexi-cap",
    "HDFC ELSS Tax Saver Fund": "hdfc-elss",
    "HDFC Mid Cap Fund": "hdfc-mid-cap",
}

ALIASES = {
    "large cap": "HDFC Large Cap Fund", "largecap": "HDFC Large Cap Fund",
    "large-cap": "HDFC Large Cap Fund", "top 100": "HDFC Large Cap Fund",
    "flexi cap": "HDFC Flexi Cap Fund", "flexicap": "HDFC Flexi Cap Fund",
    "flexi-cap": "HDFC Flexi Cap Fund", "hdfc equity": "HDFC Flexi Cap Fund",
    "elss": "HDFC ELSS Tax Saver Fund", "tax saver": "HDFC ELSS Tax Saver Fund",
    "taxsaver": "HDFC ELSS Tax Saver Fund", "tax saving": "HDFC ELSS Tax Saver Fund",
    "mid cap": "HDFC Mid Cap Fund", "midcap": "HDFC Mid Cap Fund", "mid-cap": "HDFC Mid Cap Fund",
}

# Schemes we do NOT cover whose names contain one of our aliases.
_NOT_COVERED = re.compile(r"large\s*(and|&)\s*mid", re.I)

# Ordered: first match wins.
FIELD_HINTS = [
    (r"expense ratio|\bter\b|expense", "expense_ratio"),
    (r"exit load|redemption (charge|fee)|exit fee", "exit_load"),
    (r"lock[- ]?in", "lock_in"),
    (r"lump ?sum|one[- ]time|minimum investment", "min_lumpsum"),
    (r"\bsip\b", "min_sip"),
    (r"risk", "riskometer"),
    (r"benchmark", "benchmark"),
    (r"fund manager|managed by|manag(e|es|er|ers|ing)\b", "fund_manager"),
    (r"launch|inception", "launch_date"),
    (r"objective", "objective"),
    (r"stamp duty", "stamp_duty"),
    (r"registrar|\brta\b", "registrar"),
]


def find_schemes(question: str) -> list[str]:
    q = question.lower()
    if _NOT_COVERED.search(q):
        return []
    found = []
    for alias in sorted(ALIASES, key=len, reverse=True):
        if alias in q and ALIASES[alias] not in found:
            found.append(ALIASES[alias])
    return found


def detect_scheme(question: str) -> str | None:
    found = find_schemes(question)
    return found[0] if len(found) == 1 else None


def detect_field(question: str) -> str | None:
    for pattern, field in FIELD_HINTS:
        if re.search(pattern, question, re.I):
            return field
    return None
