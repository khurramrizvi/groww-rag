"""Load and validate the approved source list (sources.yaml)."""

from dataclasses import dataclass
from urllib.parse import urlparse

import yaml

from rag.config import SOURCES_PATH

ALLOWED_DOMAINS = ("groww.in", "hdfcfund.com", "amfiindia.com", "sebi.gov.in", "camsonline.com", "kfintech.com")
DOC_TYPES = {
    "amc_page", "scheme_page", "factsheet", "kim", "sid", "faq", "fees",
    "riskometer", "statement_guide", "investor_education",
}
REQUIRED = ("id", "url", "title", "scheme", "category", "publisher", "doc_type")


@dataclass(frozen=True)
class Source:
    id: str
    url: str
    title: str
    scheme: str
    category: str
    publisher: str
    doc_type: str
    refusal_link: bool = False
    performance_link: bool = False
    index: bool = True  # False = fetched and linkable, but not chunked or embedded


def _domain_ok(host: str) -> bool:
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def load_sources(path=SOURCES_PATH) -> list[Source]:
    entries = yaml.safe_load(path.read_text()) or []
    sources, seen = [], set()
    for i, e in enumerate(entries):
        missing = [k for k in REQUIRED if not e.get(k)]
        if missing:
            raise ValueError(f"sources.yaml entry {i}: missing {missing}")
        if e["id"] in seen:
            raise ValueError(f"duplicate source id: {e['id']}")
        url = urlparse(e["url"])
        if url.scheme != "https":
            raise ValueError(f"{e['id']}: URL must be https")
        if not _domain_ok(url.hostname or ""):
            raise ValueError(f"{e['id']}: domain {url.hostname} not in allowlist")
        if e["doc_type"] not in DOC_TYPES:
            raise ValueError(f"{e['id']}: unknown doc_type {e['doc_type']}")
        seen.add(e["id"])
        sources.append(Source(**e))
    return sources


if __name__ == "__main__":
    srcs = load_sources()
    for s in srcs:
        print(f"{s.id:28} {s.doc_type:18} {s.publisher:8} {s.url}")
    print(f"\n{len(srcs)} sources OK")
