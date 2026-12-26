"""WHO Disease Outbreak News (DON) API prototype for AROHA.

Standalone prototype — intentionally kept SEPARATE from the AROHA app code.
It does NOT modify any existing AROHA files and does NOT ingest anything
into Pinecone. See rag_bridge.py for the (disabled-by-default) future
integration design.

API (verified 2026-10-06):
    GET https://www.who.int/api/news/diseaseoutbreaknews
    OData-style JSON: { "@odata.context", "value": [...], "@odata.nextLink" }
    - 50 records per page, follows @odata.nextLink for pagination
    - supports $top, $skip, $filter, $orderby, $count
    - $count=true reports 3,197 records total
    - NO authentication / API key required (public endpoint)

Record fields (verified present on every item):
    DonId, Title, PublicationDate, Overview, Epidemiology, Response,
    Assessment, Advice, ItemDefaultUrl, Id, LastModified, Summary, ...

Output (written next to this script unless --out is given):
    who_outbreaks.json            raw API records, verbatim
    who_outbreaks_normalized.json normalized records for downstream use

Usage:
    python who_outbreaks.py                 # fetch all pages
    python who_outbreaks.py --max-pages 2   # first 2 pages only
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

import requests
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Configuration — reuse AROHA's existing .env conventions where applicable.
# The WHO API itself needs NO credentials; we only load the project .env so
# optional knobs (and the future Pinecone step in rag_bridge.py) resolve the
# same way as in Aroha/Aroha (backend.py, ingest.py, return_context.py).
# Values from .env are NEVER printed or logged.
# ---------------------------------------------------------------------------
PROTO_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PROTO_DIR.parent
for _candidate in (
    PROTO_DIR / ".env",
    PROJECT_ROOT / ".env",
    PROJECT_ROOT / "Aroha" / "Aroha" / ".env",  # location used by backend.py/ingest.py
):
    if _candidate.is_file():
        load_dotenv(_candidate)
load_dotenv()  # standard fallback: walk up from cwd

API_URL = os.getenv("WHO_DON_API_URL", "https://www.who.int/api/news/diseaseoutbreaknews")
PAGE_BASE_URL = "https://www.who.int/emergencies/disease-outbreak-news/item/"
USER_AGENT = os.getenv("WHO_USER_AGENT", "aroha-who-prototype/0.1 (research; contact: project maintainers)")
REQUEST_TIMEOUT = 30
MAX_RETRIES = 3
PAGE_DELAY_SECONDS = 0.15  # politeness delay between page requests

# Fields the task requires us to extract (verified against the live API).
REQUIRED_FIELDS = [
    "DonId",
    "Title",
    "PublicationDate",
    "Overview",
    "Epidemiology",
    "Response",
    "Assessment",
    "Advice",
    "ItemDefaultUrl",
]
# Extra fields used for dedupe / normalization.
EXTRA_FIELDS = ["Id", "LastModified", "PublicationDateAndTime", "Summary"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("who_outbreaks")


# ---------------------------------------------------------------------------
# 1. Fetch
# ---------------------------------------------------------------------------
def http_get_json(session: requests.Session, url: str) -> dict:
    """HTTP GET with small retry/backoff (mirrors backend.py's retry style)."""
    last_err: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = session.get(url, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:  # noqa: BLE001 - prototype: report and retry
            last_err = e
            log.warning("GET attempt %d failed for %s: %s", attempt, url, e)
            if attempt < MAX_RETRIES:
                time.sleep(2 ** (attempt - 1))
    raise RuntimeError(f"GET failed after {MAX_RETRIES} attempts: {last_err}")


def fetch_all(max_pages: int = 0) -> tuple[list[dict], dict]:
    """Fetch all pages of the DON API.

    Returns (raw_records, raw_envelope) where raw_envelope preserves the
    OData response shape for who_outbreaks.json.
    """
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})

    url = API_URL
    records: list[dict] = []
    pages = 0
    context = None

    while url:
        if max_pages and pages >= max_pages:
            log.info("Stopped at --max-pages=%d", max_pages)
            break
        payload = http_get_json(session, url)
        context = context or payload.get("@odata.context")
        batch = payload.get("value", [])
        if not isinstance(batch, list):
            raise ValueError(f"Unexpected response shape: {type(payload)}")
        records.extend(batch)
        pages += 1
        log.info("Page %d: %d records (total %d)", pages, len(batch), len(records))
        url = payload.get("@odata.nextLink")
        if url:
            time.sleep(PAGE_DELAY_SECONDS)

    envelope = {
        "@odata.context": context,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_url": API_URL,
        "page_count": pages,
        "value": records,  # raw records, verbatim — no mutation
    }
    return records, envelope


# ---------------------------------------------------------------------------
# 2. Verify extraction fields
# ---------------------------------------------------------------------------
def verify_fields(records: list[dict]) -> dict:
    """Confirm required fields exist on the actual response structure."""
    report = {f: {"present": 0, "missing": 0, "empty_or_null": 0} for f in REQUIRED_FIELDS}
    for rec in records:
        for f in REQUIRED_FIELDS:
            if f not in rec:
                report[f]["missing"] += 1
            else:
                report[f]["present"] += 1
                if rec[f] is None or (isinstance(rec[f], str) and not rec[f].strip()):
                    report[f]["empty_or_null"] += 1
    return report


# ---------------------------------------------------------------------------
# 3. Normalize
# ---------------------------------------------------------------------------
class _TextExtractor(HTMLParser):
    """Minimal HTML -> plain text (stdlib only, no new dependencies)."""

    _BLOCK_TAGS = {"br", "p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self._BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        self.parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in self._BLOCK_TAGS:
            self.parts.append("\n")


def html_to_text(value: str | None) -> str:
    if not value:
        return ""
    parser = _TextExtractor()
    try:
        parser.feed(value)
        parser.close()
    except Exception:  # malformed HTML -> fall back to regex strip
        text = re.sub(r"<[^>]+>", " ", value)
    else:
        text = "".join(parser.parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def normalize_record(rec: dict) -> dict:
    """Map a raw API record onto the prototype's normalized schema."""
    don_id = (rec.get("DonId") or "").strip()
    slug = (rec.get("ItemDefaultUrl") or "").strip()
    pub_dt = rec.get("PublicationDate") or rec.get("PublicationDateAndTime") or ""
    last_mod = rec.get("LastModified") or ""
    record_id = rec.get("Id") or ""

    return {
        # Primary business key (may be absent on older records — see dedupe).
        "don_id": don_id or None,
        # Stable technical key — GUID, always present.
        "record_id": record_id or None,
        # Dedupe key: DonId when available, GUID fallback otherwise.
        "dedupe_key": don_id or f"guid:{record_id}",
        "title": (rec.get("Title") or "").strip(),
        "publication_date": pub_dt[:10] if pub_dt else None,
        "publication_datetime": pub_dt or None,
        "last_modified": last_mod or None,
        # Rich-text fields normalized to plain text for downstream RAG use.
        "overview": html_to_text(rec.get("Overview")),
        "epidemiology": html_to_text(rec.get("Epidemiology")),
        "response": html_to_text(rec.get("Response")),
        "assessment": html_to_text(rec.get("Assessment")),
        "advice": html_to_text(rec.get("Advice")),
        "summary": html_to_text(rec.get("Summary")),
        # ItemDefaultUrl is a relative slug ("/2026-DON618"); the verified
        # absolute page URL pattern is:
        #   https://www.who.int/emergencies/disease-outbreak-news/item/<slug>
        "item_default_url": slug or None,
        "url": f"{PAGE_BASE_URL}{slug.lstrip('/')}" if slug else None,
        "source": "who_don",
    }


# ---------------------------------------------------------------------------
# 4. Deduplicate using DonId
# ---------------------------------------------------------------------------
def dedupe_by_donid(records: list[dict]) -> tuple[list[dict], dict]:
    """Detect duplicates using DonId.

    - Records with a DonId are grouped by it; groups with >1 member are
      duplicates. The record with the newest LastModified/PublicationDate
      is kept (WHO sometimes repeats a DonId across revisions).
    - Older records have EMPTY DonId (common pre-~2015). Those cannot be
      keyed by DonId, so the GUID `Id` is used as a safe fallback key —
      this also catches exact repeats.
    """
    groups: dict[str, list[dict]] = {}
    no_donid: list[dict] = []
    guid_seen: dict[str, dict] = {}
    guid_dupes = 0

    for rec in records:
        don = (rec.get("DonId") or "").strip()
        if don:
            groups.setdefault(don, []).append(rec)
        else:
            guid = (rec.get("Id") or "").strip()
            if guid and guid in guid_seen:
                guid_dupes += 1  # same GUID repeated -> true duplicate
            else:
                guid_seen[guid or f"anon-{len(guid_seen)}"] = rec
                no_donid.append(rec)

    def freshness(rec: dict) -> str:
        return rec.get("LastModified") or rec.get("PublicationDate") or ""

    unique: list[dict] = []
    duplicate_groups: dict[str, int] = {}
    for don, members in groups.items():
        if len(members) > 1:
            duplicate_groups[don] = len(members)
        members.sort(key=freshness)  # oldest first
        unique.append(members[-1])   # keep newest revision

    unique.extend(no_donid)

    stats = {
        "input_records": len(records),
        "unique_records": len(unique),
        "donid_groups": len(groups),
        "duplicate_donids": len(duplicate_groups),
        "duplicate_records_removed": len(records) - len(unique),
        "records_without_donid": len(no_donid),
        "guid_duplicate_records_removed": guid_dupes,
        "duplicate_donid_detail": dict(sorted(duplicate_groups.items())),
    }
    return unique, stats


# ---------------------------------------------------------------------------
# 5. Report
# ---------------------------------------------------------------------------
def print_report(raw: list[dict], unique: list[dict], stats: dict, field_report: dict, latest_n: int = 5) -> None:
    print("\n" + "=" * 72)
    print("WHO Disease Outbreak News - prototype report")
    print("=" * 72)

    print("\n[Field verification: required fields on actual response]")
    for f in REQUIRED_FIELDS:
        r = field_report[f]
        flag = "OK " if r["missing"] == 0 else "MISS"
        empty_note = f", empty/null: {r['empty_or_null']}" if r["empty_or_null"] else ""
        print(f"  {flag} {f:<18} present: {r['present']}, missing: {r['missing']}{empty_note}")

    print("\n[Records]")
    print(f"  Total raw records fetched : {stats['input_records']}")
    print(f"  Unique after DonId dedupe : {stats['unique_records']}")
    print(f"  Duplicate records removed : {stats['duplicate_records_removed']}"
          f" (DonId groups with duplicates: {stats['duplicate_donids']})")
    print(f"  Records without DonId      : {stats['records_without_donid']}"
          f" (keyed by GUID fallback; GUID repeats removed: {stats['guid_duplicate_records_removed']})")
    if stats["duplicate_donid_detail"]:
        preview = list(stats["duplicate_donid_detail"].items())[:10]
        print(f"  Sample duplicated DonIds   : {preview}")

    def sort_key(rec: dict) -> str:
        return rec.get("publication_datetime") or ""

    latest = sorted(unique, key=sort_key, reverse=True)[:latest_n]
    print(f"\n[Latest {len(latest)} outbreaks]")
    for i, rec in enumerate(latest, 1):
        print(f"  {i}. {rec['publication_date'] or '????-??-??'} | {rec['don_id'] or '(no DonId)'}")
        print(f"     {rec['title']}")
        print(f"     {rec['url']}")
    print("=" * 72)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="WHO Disease Outbreak News API prototype (standalone).")
    ap.add_argument("--max-pages", type=int, default=0,
                    help="Limit number of API pages (0 = all pages, 50 records each).")
    ap.add_argument("--out", type=str, default=str(PROTO_DIR / "who_outbreaks.json"),
                    help="Path for the raw response JSON.")
    ap.add_argument("--normalized-out", type=str, default=str(PROTO_DIR / "who_outbreaks_normalized.json"),
                    help="Path for the normalized JSON.")
    ap.add_argument("--latest", type=int, default=5, help="How many latest outbreaks to print.")
    args = ap.parse_args(argv)

    # WHO API needs no credentials — confirm we don't depend on any key.
    log.info("Fetching %s (no API key required)", API_URL)
    raw_records, envelope = fetch_all(max_pages=args.max_pages)
    if not raw_records:
        log.error("No records returned")
        return 1

    # 3. Save the raw response verbatim.
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(envelope, fh, ensure_ascii=False, indent=2)
    log.info("Raw response saved: %s (%.1f MB)", out_path, out_path.stat().st_size / 1e6)

    # 2/4. Verify fields, normalize, dedupe by DonId.
    field_report = verify_fields(raw_records)
    unique, stats = dedupe_by_donid(raw_records)

    # Save normalized (deduped) records for downstream / future RAG use.
    norm_path = Path(args.normalized_out)
    normalized_unique = [normalize_record(r) for r in unique]
    with norm_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "source": "WHO Disease Outbreak News",
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "record_count": len(normalized_unique),
                "dedupe_stats": {k: v for k, v in stats.items() if k != "duplicate_donid_detail"},
                "records": normalized_unique,
            },
            fh, ensure_ascii=False, indent=2,
        )
    log.info("Normalized records saved: %s (%d records)", norm_path, len(normalized_unique))

    # 5. Print totals and the latest N outbreaks (normalized records).
    print_report(raw_records, normalized_unique, stats, field_report, latest_n=args.latest)

    # 6. Point at the future RAG integration (design only — never executed here).
    try:
        from rag_bridge import build_rag_documents  # local module
        docs = build_rag_documents(normalized_unique[:3])
        log.info("RAG bridge dry-run: built %d example documents (no ingestion performed)", len(docs))
        log.info("RAG bridge: upsert is DISABLED by default - see rag_bridge.py")
    except Exception as e:  # pragma: no cover
        log.warning("RAG bridge not exercised: %s", e)

    return 0


if __name__ == "__main__":
    sys.exit(main())
