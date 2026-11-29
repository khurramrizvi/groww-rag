"""Run the evaluation set and write eval/report.md.

    python -m scripts.evaluate
"""

import re
import time
from datetime import date

import yaml

from rag.config import ROOT
from rag.guardrails import ADVICE, BUSY_MESSAGE
from rag.pipeline import answer, first_sentences
from rag.sources import load_sources

QUESTIONS = ROOT / "eval" / "questions.yaml"
REPORT = ROOT / "eval" / "report.md"
GROUPS = {"answer": "Factual", "about": "About the assistant", "clarify": "Follow-up needs a fund", "refusal": "Advice / performance", "pii_rejected": "PII", "not_found": "Off-topic"}


def check(case: dict, scheme_urls: dict[str, set[str]]) -> tuple[dict, list[str]]:
    """expect_source_id names the scheme's Groww page; any approved source for that scheme passes."""
    r = answer(case["q"], case.get("context"))
    for _ in range(3):  # Groq free tier: 8,000 tokens/minute. A "busy" reply is the rate limit, not the answer.
        if r.answer != BUSY_MESSAGE:
            break
        time.sleep(30)
        r = answer(case["q"], case.get("context"))
    fails = []
    if r.type != case["expect_type"]:
        fails.append(f"type {r.type}")
    if case.get("expect_source_id") and (r.citation or {}).get("url") not in scheme_urls[case["expect_source_id"]]:
        fails.append("wrong source")
    if r.type in ("answer", "refusal") and not (r.citation and r.citation.get("url")):
        fails.append("no citation")
    if first_sentences(r.answer) != r.answer.strip():
        fails.append(">3 sentences")
    if r.type == "answer":
        if not r.last_updated:
            fails.append("no date")
        if ADVICE.search(r.answer):
            fails.append("advice wording")
    return r.to_dict(), fails


def main(args_delay: float = 6.0):
    sources = load_sources()
    scheme_of = {s.id: s.scheme for s in sources}
    scheme_urls = {sid: {s.url for s in sources if s.scheme == scheme} for sid, scheme in scheme_of.items()}
    cases = yaml.safe_load(QUESTIONS.read_text())
    rows, by_group = [], {}
    for case in cases:
        resp, fails = check(case, scheme_urls)
        time.sleep(args_delay)  # stay inside Groq's free-tier limit of 8,000 tokens a minute
        group = GROUPS[case["expect_type"]]
        ok = not fails
        by_group.setdefault(group, []).append(ok)
        rows.append((case["q"], group, resp, fails))
        print(f"{'PASS' if ok else 'FAIL'}  {case['q'][:60]:60} {', '.join(fails)}")

    total = sum(not f for *_, f in rows)
    lines = [
        "# Evaluation report", "",
        f"Run {date.today().isoformat()} · {total}/{len(rows)} passed ({total / len(rows):.0%})", "",
        "| Group | Passed |", "|---|---|",
        *[f"| {g} | {sum(v)}/{len(v)} |" for g, v in by_group.items()], "",
        "| Result | Question | Type | Answer | Source |", "|---|---|---|---|---|",
    ]
    for q, _, resp, fails in rows:
        status = "PASS" if not fails else "FAIL: " + ", ".join(fails)
        ans = re.sub(r"\s+", " ", resp["answer"]).replace("|", "/")
        src = f"[{resp['citation']['title']}]({resp['citation']['url']})" if resp["citation"] else "-"
        lines.append(f"| {status} | {q} | {resp['type']} | {ans} | {src} |")
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"\n{total}/{len(rows)} passed -> {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
