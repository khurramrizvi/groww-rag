"""Phase 1 — Loading.

Fetches ONLY the URLs listed in sources.yaml, saves each file unchanged to data/raw/,
and records fetch metadata in data/raw/manifest.json. Never follows links.
"""

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from datetime import date

import httpx

from rag.config import MANIFEST_PATH, RAW_DIR
from rag.sources import Source, load_sources

USER_AGENT = "mf-faq-demo/0.1"
DELAY_S = 1.0
RETRIES = 2


@dataclass
class ManifestEntry:
    id: str
    url: str
    file_path: str
    content_type: str
    fetched_at: str
    content_hash: str
    bytes: int
    status: str
    error: str = ""


def load_manifest() -> dict[str, dict]:
    return json.loads(MANIFEST_PATH.read_text()) if MANIFEST_PATH.exists() else {}


def _ext(content_type: str) -> str:
    return ".pdf" if "pdf" in content_type.lower() else ".html"


def fetch_source(src: Source, client: httpx.Client, previous: dict | None = None) -> ManifestEntry:
    last_err = ""
    for attempt in range(RETRIES + 1):
        try:
            r = client.get(src.url)
            if r.status_code >= 500 and attempt < RETRIES:
                time.sleep(2 * (attempt + 1))
                continue
            r.raise_for_status()
            ctype = r.headers.get("content-type", "")
            path = RAW_DIR / f"{src.id}{_ext(ctype)}"
            path.write_bytes(r.content)
            digest = hashlib.sha256(r.content).hexdigest()
            # Unchanged content keeps its original fetch date ("last updated" stays truthful).
            fetched_at = (
                previous["fetched_at"]
                if previous and previous.get("content_hash") == digest
                else date.today().isoformat()
            )
            return ManifestEntry(src.id, src.url, str(path.relative_to(RAW_DIR.parent.parent)),
                                 ctype, fetched_at, digest, len(r.content), "ok")
        except (httpx.HTTPError, OSError) as e:
            last_err = f"{type(e).__name__}: {e}"
            if attempt < RETRIES:
                time.sleep(2 * (attempt + 1))
    return ManifestEntry(src.id, src.url, "", "", "", "", 0, "error", last_err)


def run_loading(only_ids: list[str] | None = None) -> dict[str, dict]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    sources = [s for s in load_sources() if not only_ids or s.id in only_ids]
    manifest = load_manifest()
    headers = {"User-Agent": USER_AGENT}
    with httpx.Client(timeout=30, follow_redirects=True, headers=headers) as client:
        for i, src in enumerate(sources):
            if i:
                time.sleep(DELAY_S)
            entry = fetch_source(src, client, manifest.get(src.id))
            manifest[src.id] = asdict(entry)
            print(f"{entry.id:28} {entry.status:5} {entry.bytes:>9,} {entry.fetched_at or entry.error}")
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    return manifest
