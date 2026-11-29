"""Follow-up questions ("what about its benchmark?", "and the lock-in?", "same for mid cap").

The browser sends back the fund (and fact) of the previous answer. A question that
refers back but names no fund gets that fund added; with no previous fund, the
assistant asks which fund is meant instead of guessing.
"""

import re

from rag.schemes import SCHEMES, detect_field, find_schemes

# Clear references back to an earlier fund: with no earlier fund we ask which one is meant.
STRONG = re.compile(
    r"\b(its|this fund|that fund|the same fund|same fund|this one|that one|this scheme|that scheme|"
    r"the fund|the scheme)\b|^\s*(and|also|what about|how about|same for|what of)\b", re.I)
# Weaker: "is it risky?" uses the earlier fund if there is one, but never triggers a question back
# ("what is exit load and how is it calculated?" is a general question).
FOLLOW_UP = re.compile(STRONG.pattern + r"|\bit\b", re.I)

FIELD_WORDS = {
    "expense_ratio": "expense ratio", "exit_load": "exit load", "min_sip": "minimum SIP",
    "min_lumpsum": "minimum lump sum", "lock_in": "lock-in", "riskometer": "riskometer",
    "benchmark": "benchmark", "fund_manager": "fund manager", "launch_date": "launch date",
    "objective": "investment objective", "stamp_duty": "stamp duty", "registrar": "registrar",
}

CLARIFY_MESSAGE = ("Which fund do you mean? I cover HDFC Large Cap, HDFC Flexi Cap, HDFC ELSS Tax Saver "
                   "and HDFC Mid Cap (Direct plans).")


def clean_context(context: dict | None) -> dict:
    """Keep only known values: the context comes from the browser."""
    context = context or {}
    out = {}
    if context.get("scheme") in SCHEMES:
        out["scheme"] = context["scheme"]
    if context.get("field") in FIELD_WORDS:
        out["field"] = context["field"]
    return out


def resolve(question: str, context: dict | None) -> tuple[str, bool]:
    """Return (question to answer, needs_clarification)."""
    if not FOLLOW_UP.search(question):
        return question, False
    context = clean_context(context)
    schemes, field = find_schemes(question), detect_field(question)
    if schemes and not field and context.get("field"):
        # "what about mid cap?" after an expense-ratio answer -> expense ratio of mid cap
        return f"{FIELD_WORDS[context['field']]} of {question}", False
    if not schemes:
        if context.get("scheme"):
            return f"{question} ({context['scheme']})", False
        if STRONG.search(question):
            return question, True
    return question, False
