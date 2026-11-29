"""PII detection, intent classification and fixed refusal templates.

Refusals never go through the LLM, so they are always compliant.
"""

import re
from typing import Literal

from rag.schemes import find_schemes

# Checked in order. Account numbers come last so Aadhaar/phone are named correctly.
PII_PATTERNS = [
    ("pan", re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", re.I)),
    ("aadhaar", re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")),
    ("phone", re.compile(r"(?:\+91[\s-]?)?\b[6-9]\d{9}\b")),
    ("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")),
    ("otp", re.compile(r"\botp\b\D{0,15}\d{4,8}", re.I)),
    ("account_number", re.compile(r"\b\d{9,18}\b")),
]

ADVICE = re.compile(
    r"\bshould i\b|\bshall i\b|\brecommend|\badvi[cs]e\b|\bbetter\b|\bbest\b|\bworth\b|"
    r"\bgood (investment|fund|time|choice|option)\b|\bsafe to invest\b|\bbuy or sell\b|"
    r"\bsell\b|\bswitch\b|\bexit now\b|\bredeem now\b|\bwhich (one|fund|scheme)\b|\bvs\.?\b|\bversus\b|"
    r"\bcompare\b|\bcomparison\b|\bpredict|\bwill it (go|rise|fall|grow)\b|\bfuture\b|\btarget price\b|"
    r"\bgood (for|to)\b|\b(right|suitable|ideal|good) for me\b|\bmy (portfolio|goal|goals|age|risk)\b|"
    r"\bhow much (tax|money)\b.*\b(save|make|earn|get)\b|\bhow much should\b|\bsafe\b|\bmust i\b",
    re.I,
)
PERFORMANCE = re.compile(
    r"\breturns?\b|\bcagr\b|\bxirr\b|\bperform(ance|ed|ing|s)?\b|\bhow much (will|would|did)\b|"
    r"\bgr[eo]w(n|s)?\b|\bprofit\b|\byield\b|\bpast \d+ years?\b|\bnav history\b|"
    r"\b(beat|beats|beaten|beating|outperform\w*|underperform\w*)\b|\btrack record\b|\bgains? (so far|this year)\b",
    re.I,
)

Intent = Literal["factual", "advice", "performance"]


def detect_pii(text: str) -> list[str]:
    found, remaining = [], text
    for name, pattern in PII_PATTERNS:
        if pattern.search(remaining):
            found.append(name)
            remaining = pattern.sub(" ", remaining)  # avoid double-counting the same digits
    return found


def classify_intent(text: str) -> Intent:
    if ADVICE.search(text):
        return "advice"
    if PERFORMANCE.search(text):
        return "performance"
    if len(find_schemes(text)) > 1 and re.search(r"\bor\b|\bwhich\b", text, re.I):
        return "advice"  # "large cap or mid cap?" is a choice between schemes
    return "factual"


PII_MESSAGE = ("For your privacy, please don't share personal details like PAN, Aadhaar, account numbers, "
               "OTPs, email addresses or phone numbers. Ask your question without them and I'll help.")
ADVICE_MESSAGE = ("I can only share facts about mutual fund schemes, not investment advice or recommendations. "
                  "To help you decide, AMFI's investor education guide explains how mutual funds work, "
                  "or you can speak to a SEBI-registered investment adviser.")
PERFORMANCE_MESSAGE = ("I don't calculate, quote or compare returns. You can see the official performance "
                       "figures in HDFC Mutual Fund's monthly factsheet.")
NOT_FOUND_MESSAGE = "I couldn't find that in my official sources. I can answer factual questions about HDFC Mutual Fund schemes."
DAILY_MESSAGE = ("I don't track figures that change every day, like NAV or AUM. "
                 "The fund's page shows the latest value.")
OTHER_FUND_MESSAGE = ("I only cover HDFC Large Cap, HDFC Flexi Cap, HDFC ELSS Tax Saver and HDFC Mid Cap (Direct plans). "
                      "For other schemes, check the fund house's website or AMFI.")
SCHEME_NOT_FOUND_MESSAGE = "I couldn't find that for {scheme} in my sources. The fund's page has its full details."

# Figures that change daily: not in the index on purpose.
DAILY = re.compile(r"\bnav\b|\baum\b|\bassets? under management\b|\bfund size\b|\bunit price\b|"
                   r"\b(today|current|latest|now)\b.*\b(price|value)\b", re.I)
# Funds and fund houses outside the corpus.
OTHER_FUND = re.compile(
    r"\b(sbi|icici|axis|nippon|kotak|mirae|parag parikh|ppfas|uti|aditya birla|tata|dsp|franklin|motilal|"
    r"quant|canara|bandhan|edelweiss|invesco|hsbc|baroda|mahindra|sundaram|lic|navi|whiteoak|360 one|jm)\b|"
    r"\bhdfc (balanced|hybrid|small|multi|index|nifty|sensex|liquid|debt|gilt|corporate|short|overnight|gold|"
    r"silver|pharma|banking|infra|focused|value|dividend|children|retirement|arbitrage|business|"
    r"manufacturing|technology|defence|large (and|&) mid|money market|credit)", re.I)
BUSY_MESSAGE = "The service is busy right now. Please try again in a moment."
