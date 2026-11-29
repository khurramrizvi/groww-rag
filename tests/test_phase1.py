import httpx
import pytest

from rag import phase1_loading
from rag.config import MANIFEST_PATH, RAW_DIR
from rag.groww_fields import extract_amc_info, extract_scheme_fields
from rag.sources import load_sources

SOURCES = load_sources()
SCHEME_IDS = [s.id for s in SOURCES if s.doc_type == "scheme_page"]
CORE_FIELDS = ["expense_ratio", "exit_load", "min_sip", "lock_in", "riskometer", "benchmark"]


def test_only_listed_urls_are_fetched(tmp_path, monkeypatch):
    requested = []

    def handler(request):
        requested.append(str(request.url))
        return httpx.Response(200, headers={"content-type": "text/html"},
                              text='<a href="https://groww.in/other-page">link</a>')

    monkeypatch.setattr(phase1_loading, "RAW_DIR", tmp_path)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    for src in SOURCES[:3]:
        phase1_loading.fetch_source(src, client)
    assert requested == [s.url for s in SOURCES[:3]]


def test_unchanged_content_keeps_fetch_date(tmp_path, monkeypatch):
    monkeypatch.setattr(phase1_loading, "RAW_DIR", tmp_path)
    client = httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, headers={"content-type": "text/html"}, text="same")))
    first = phase1_loading.fetch_source(SOURCES[0], client)
    prev = {"fetched_at": "2020-01-01", "content_hash": first.content_hash}
    assert phase1_loading.fetch_source(SOURCES[0], client, prev).fetched_at == "2020-01-01"


needs_data = pytest.mark.skipif(not MANIFEST_PATH.exists(), reason="run Phase 1 first")


@needs_data
def test_manifest_covers_every_source():
    manifest = phase1_loading.load_manifest()
    assert {s.id for s in SOURCES} <= manifest.keys()
    assert all(manifest[s.id]["status"] == "ok" for s in SOURCES)


@needs_data
@pytest.mark.parametrize("sid", SCHEME_IDS)
def test_groww_core_fields_extracted(sid):
    fields, _ = extract_scheme_fields((RAW_DIR / f"{sid}.html").read_text())
    assert all(fields.get(f) for f in CORE_FIELDS), fields


@needs_data
def test_groww_amc_info_extracted():
    info, sections = extract_amc_info((RAW_DIR / "groww-hdfc-amc.html").read_text())
    assert info["fund_house"] == "HDFC Mutual Fund"
    assert sections
