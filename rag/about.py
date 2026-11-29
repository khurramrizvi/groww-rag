"""Questions about the assistant itself: greetings, what it can do, coverage, sources, freshness.

Answered from the app's own configuration (sources.yaml, the fetch manifest), not the LLM,
so the answers stay accurate when sources change. Never triggers on a real fund question.
"""

import re
from functools import lru_cache

from rag.config import settings
from rag.phase1_loading import load_manifest
from rag.schemes import SCHEMES, detect_field, find_schemes
from rag.sources import load_sources

PUBLISHER_NAMES = {
    "groww": "Groww", "hdfc_amc": "HDFC Mutual Fund", "amfi": "AMFI", "sebi": "SEBI",
    "cams": "CAMS", "kfintech": "KFintech",
}

# Ordered: the first matching topic wins.
TOPICS = [
    ("greeting", r"^(hi+|hello|hey|hiya|namaste|good (morning|afternoon|evening))\b[\s!.,]*(there)?[\s!.]*$"),
    ("thanks", r"^(thanks?|thank you|thx|ty|ok(ay)?|great|cool|got it|nice)\b[\s\w!.]{0,20}$"),
    ("advice_policy", r"\b(can|do|will|could) you\b.*\b(advi[cs]e|recommend|suggest)|\bare you (a |an )?(financial |investment )?advis[eo]r"),
    ("coverage", r"\b(which|what) (funds?|schemes?|amcs?|mutual funds?)\b.*\b(cover|support|know|have|answer|include)|"
                 r"\b(funds?|schemes?) (do|can) you\b|\bwhat do you cover\b|\bonly hdfc\b|\bother (funds?|amcs?)\b|"
                 r"\bdo you (cover|support|have|know|include)\b"),
    ("sources", r"\b(where|which)\b.*\b(data|info(rmation)?|answers?|facts?)\b.*\b(come|from|source)|\byour sources?\b|"
                r"\bcan i (trust|rely on)\b|\b(is|are)\b.*\b(official|reliable|accurate|trustworthy|correct)\b"),
    ("freshness", r"\b(when|how (recent|old|current|up[- ]to[- ]date))\b.*\b(data|information|sources?|updated|refresh)|"
                  r"\blast updated\b|\bup[- ]to[- ]date\b"),
    ("privacy", r"\b(do|will) you (store|save|keep|log|remember)\b|\bmy (data|information|privacy)\b|\bprivacy\b"),
    ("how", r"\bhow (do|does) (you|this|it) work\b|\bwhat model\b|\bwhich (model|llm|ai)\b|\b(rag|llm)\b"),
    ("identity", r"\bwho (are|r) (you|u)\b|\bwhat (are|r) (you|u)\b|\bwhat is this( app| tool| assistant| bot| site)?\b|"
                 r"\bare you (an? )?(ai|bot|robot|human|real|person|chatgpt|claude)\b|\byour name\b|\bintroduce yourself\b"),
    ("capabilities", r"^help\b|\bwhat can (you|i)\b|\bhow can you help\b|\bwhat (questions|things) can i ask\b|"
                     r"\bwhat do you (do|know)\b|\bhow (do|can) i use (you|this)\b"),
]
_COMPILED = [(name, re.compile(p, re.I)) for name, p in TOPICS]


def detect_about(question: str) -> str | None:
    q = question.strip()
    topic = next((name for name, rx in _COMPILED if rx.search(q)), None)
    if not topic:
        return None
    # A question that names a fund or a fact (exit load, SIP...) is a fund question, not small talk.
    if topic != "coverage" and (find_schemes(q) or detect_field(q)):
        return None
    return topic


@lru_cache(maxsize=1)
def _facts() -> dict:
    sources = load_sources()
    manifest = load_manifest()
    dates = sorted(e["fetched_at"] for e in manifest.values() if e.get("status") == "ok" and e.get("fetched_at"))
    publishers = []
    for s in sources:
        name = PUBLISHER_NAMES.get(s.publisher, s.publisher)
        if name not in publishers:
            publishers.append(name)
    return {
        "funds": [f"{name} (Direct)" for name in SCHEMES],
        "publishers": publishers,
        "n_sources": len(sources),
        "oldest": dates[0] if dates else None,
        "newest": dates[-1] if dates else None,
    }


def _join(items: list[str]) -> str:
    return ", ".join(items[:-1]) + f" and {items[-1]}" if len(items) > 1 else "".join(items)


EXAMPLES = ('"What is the expense ratio of HDFC Large Cap Fund?", "What is the ELSS lock-in?" '
            'or "How do I download my capital-gains statement?"')


def about_answer(topic: str) -> tuple[str, str | None]:
    """Return (answer text, last_updated date or None)."""
    f = _facts()
    funds, pubs = _join(f["funds"]), _join(f["publishers"])
    scope = ("expense ratios, exit loads, minimum SIP and lump-sum amounts, lock-in periods, "
             "riskometer levels, benchmarks, fund managers and how to get statements")
    texts = {
        "greeting": f"Hello! I answer factual questions about HDFC Mutual Fund schemes using official public "
                    f"sources, with a source link on every answer. Try {EXAMPLES}.",
        "thanks": "You're welcome. Ask another question about an HDFC fund whenever you like.",
        "identity": f"I'm an AI assistant that answers factual questions about HDFC Mutual Fund schemes. I look up answers in "
                    f"{f['n_sources']} official public pages and documents and link the source every time. "
                    f"I don't give investment advice.",
        "capabilities": f"I can tell you {scope} for {funds}. Every answer links to the official page it came from. "
                        f"Try {EXAMPLES}.",
        "coverage": f"I cover {funds}. For other HDFC schemes or other fund houses, check the AMC's website or AMFI.",
        "sources": f"My answers come only from official public sources: {pubs}, {f['n_sources']} pages and documents "
                   f"in all. Each answer links the exact page it used so you can check it.",
        "freshness": (f"My sources were last fetched on {f['newest']}, and each answer shows the date for the "
                      f"page it used. Figures like expense ratios change over time, so check the linked page "
                      f"for the latest value.") if f["newest"] else
                     "Each answer shows when its source page was last fetched.",
        "privacy": "I don't store your questions; the conversation stays in your browser and is cleared when you "
                   "close the page. Please don't share personal details like PAN, Aadhaar, account numbers, OTPs, "
                   "email addresses or phone numbers.",
        "how": f"I search {f['n_sources']} official pages for the passages that match your question, then a language "
               f"model ({settings.groq_model}, hosted on Groq) writes a short answer using only those passages. "
               "The source link and date come from the page itself, so they can't be made up.",
        "advice_policy": "No, I only share facts, not investment advice or recommendations. For help deciding, "
                         "speak to a SEBI-registered investment adviser.",
    }
    return texts[topic], (f["newest"] if topic == "freshness" else None)
