"""Where each fact lives inside a Groww page's __NEXT_DATA__ JSON.

Found by inspecting the saved pages (Phase 1 discovery step).
Notes on stale fields:
- Riskometer is return_stats[0].risk. `nfo_risk` is the label from launch.
- Fund managers come from fund_manager_details. The flat `fund_manager` field is outdated.
"""

import json
import re

_NEXT_DATA = re.compile(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.S)

# field -> path inside props.pageProps.mfServerSideData
FIELD_PATHS = {
    "scheme_name": ["scheme_name"],
    "expense_ratio": ["expense_ratio"],
    "exit_load": ["exit_load"],
    "min_sip": ["min_sip_investment"],
    "min_lumpsum": ["min_investment_amount"],
    "lock_in": ["lock_in"],
    "riskometer": ["return_stats", 0, "risk"],
    "benchmark": ["benchmark_name"],
    # The flat `fund_manager` field is stale; fund_manager_details holds the current team.
    "fund_manager": ["fund_manager_details"],
    "launch_date": ["launch_date"],
    "category": ["sub_category"],
    "objective": ["description"],
    "plan": ["plan_type"],
    "registrar": ["rta_details", "rta_name"],
    "stamp_duty": ["stamp_duty"],
}


def next_data(html: str) -> dict:
    m = _NEXT_DATA.search(html)
    if not m:
        raise ValueError("__NEXT_DATA__ not found")
    return json.loads(m.group(1))["props"]["pageProps"]


def _get(obj, path):
    for key in path:
        try:
            obj = obj[key]
        except (KeyError, IndexError, TypeError):
            return None
    return obj


def _format_lock_in(v) -> str:
    if not isinstance(v, dict) or not any(v.get(k) for k in ("years", "months", "days")):
        return "No lock-in"
    parts = [f"{v[k]} {k if v[k] != 1 else k[:-1]}" for k in ("years", "months", "days") if v.get(k)]
    return " ".join(parts)


def extract_scheme_fields(html: str) -> tuple[dict[str, str], list[str]]:
    """Return ({field: value_as_text}, [missing fields])."""
    data = next_data(html)["mfServerSideData"]
    out, missing = {}, []
    for field, path in FIELD_PATHS.items():
        v = _get(data, path)
        if field == "lock_in":
            v = _format_lock_in(v)
        elif field == "fund_manager" and isinstance(v, list):
            v = ", ".join(m["person_name"] for m in v if m.get("person_name"))
        if v is None or v == "":
            missing.append(field)
            continue
        out[field] = str(v).strip()
    return out, missing


def extract_amc_info(html: str) -> tuple[dict[str, str], list[dict]]:
    """Return (key_information, contentList sections) for the Groww AMC page.

    The page's fund list is skipped on purpose: it carries return figures (PRD FR-7).
    """
    blocks = next_data(html)["amcMainPageData"]
    info_block = next(b for b in blocks if "key_information" in b)
    info = {k: v for k, v in info_block["key_information"].items() if v not in (None, "", [])}
    return info, info_block.get("contentList", [])
