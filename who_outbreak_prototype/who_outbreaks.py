
"""WHO Disease Outbreak News API prototype for AROHA.

Standalone prototype. Does not modify AROHA application files and does
not ingest records into Pinecone.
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
# Configuration
# ---------------------------------------------------------------------------

PROTO_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PROTO_DIR.parent

for candidate in (
    PROTO_DIR / ".env",
    PROJECT_ROOT / ".env",
    PROJECT_ROOT / "Aroha" / "Aroha" / ".env",
):
    if candidate.is_file():
        load_dotenv(candidate)

load_dotenv()

API_URL = os.getenv(
    "WHO_DON_API_URL",
    "https://www.who.int/api/news/diseaseoutbreaknews",
)

PAGE_BASE_URL = (
    "https://www.who.int/emergencies/disease-outbreak-news/item/"
)

USER_AGENT = os.getenv(
    "WHO_USER_AGENT",
    "aroha-who-prototype/0.1 (research)",
)

REQUEST_TIMEOUT = 30
MAX_RETRIES = 3
PAGE_DELAY_SECONDS = 0.15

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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("who_outbreaks")


# ---------------------------------------------------------------------------
# 1. HTTP request with retry and backoff
# ---------------------------------------------------------------------------

def http_get_json(
    session: requests.Session,
    url: str,
    params: dict | None = None,
) -> dict:
    """Fetch JSON with retries and optional query parameters."""

    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = session.get(
                url,
                params=params,
                timeout=REQUEST_TIMEOUT,
            )
            response.raise_for_status()
            return response.json()

        except Exception as exc:
            last_error = exc
            log.warning(
                "GET attempt %d failed for %s: %s",
                attempt,
                url,
                exc,
            )

            if attempt < MAX_RETRIES:
                time.sleep(2 ** (attempt - 1))

    raise RuntimeError(
        f"GET failed after {MAX_RETRIES} attempts: {last_error}"
    )


# ---------------------------------------------------------------------------
# 2. Fetch all pages, newest publication date first
# ---------------------------------------------------------------------------

def fetch_all(max_pages: int = 0) -> tuple[list[dict], dict]:
    """
    Fetch WHO Disease Outbreak News records.

    max_pages=0 means fetch every page.
    The initial request asks WHO to sort by PublicationDate descending.
    Pagination follows the API-provided nextLink.
    """

    session = requests.Session()
    session.headers.update({
        "User-Agent": USER_AGENT,
        "Accept": "application/json",
    })

    url = API_URL
    params = {"$orderby": "PublicationDate desc"}

    records: list[dict] = []
    pages = 0
    context = None
    reported_count = None

    while url:
        if max_pages and pages >= max_pages:
            log.info("Stopped at --max-pages=%d", max_pages)
            break

        # Only the initial request receives params.
        # Subsequent requests use the API's nextLink.
        payload = http_get_json(
            session,
            url,
            params=params,
        )
        params = None

        if not isinstance(payload, dict):
            raise ValueError("Unexpected WHO API response format")

        context = context or payload.get("@odata.context")

        if "@odata.count" in payload:
            reported_count = payload["@odata.count"]

        batch = payload.get("value", [])

        if not isinstance(batch, list):
            raise ValueError(
                "WHO API response does not contain a valid 'value' list"
            )

        records.extend(batch)
        pages += 1

        log.info(
            "Page %d: %d records (total fetched: %d)",
            pages,
            len(batch),
            len(records),
        )

        url = payload.get("@odata.nextLink")

        if url:
            time.sleep(PAGE_DELAY_SECONDS)

    envelope = {
        "@odata.context": context,
        "@odata.count": reported_count,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_url": API_URL,
        "page_count": pages,
        "value": records,
    }

    return records, envelope


# ---------------------------------------------------------------------------
# 3. Verify required fields
# ---------------------------------------------------------------------------

def verify_fields(records: list[dict]) -> dict:
    """Count present, missing, and empty fields."""

    report = {
        field: {
            "present": 0,
            "missing": 0,
            "empty_or_null": 0,
        }
        for field in REQUIRED_FIELDS
    }

    for record in records:
        for field in REQUIRED_FIELDS:
            if field not in record:
                report[field]["missing"] += 1
            else:
                report[field]["present"] += 1
                value = record[field]

                if value is None or (
                    isinstance(value, str) and not value.strip()
                ):
                    report[field]["empty_or_null"] += 1

    return report


# ---------------------------------------------------------------------------
# 4. Convert HTML content to plain text
# ---------------------------------------------------------------------------

class TextExtractor(HTMLParser):
    """Minimal HTML-to-text conversion using Python's standard library."""

    BLOCK_TAGS = {
        "br", "p", "div", "li", "tr",
        "h1", "h2", "h3", "h4", "h5", "h6",
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        self.parts.append(data)

    def handle_endtag(self, tag):
        if tag in self.BLOCK_TAGS:
            self.parts.append("\n")


def html_to_text(value: str | None) -> str:
    """Remove HTML markup and normalize whitespace."""

    if not value:
        return ""

    parser = TextExtractor()

    try:
        parser.feed(value)
        parser.close()
        text = "".join(parser.parts)
    except Exception:
        text = re.sub(r"<[^>]+>", " ", value)

    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)

    return text.strip()


# ---------------------------------------------------------------------------
# 5. Normalize WHO records
# ---------------------------------------------------------------------------

def normalize_record(record: dict) -> dict:
    """Convert a raw WHO record into a consistent schema."""

    don_id = str(record.get("DonId") or "").strip()
    record_id = str(record.get("Id") or "").strip()
    slug = str(record.get("ItemDefaultUrl") or "").strip()

    publication_date = (
        record.get("PublicationDate")
        or record.get("PublicationDateAndTime")
        or ""
    )

    last_modified = record.get("LastModified") or ""

    if don_id:
        dedupe_key = f"don:{don_id}"
    elif record_id:
        dedupe_key = f"guid:{record_id}"
    else:
        # Last-resort key; records without identifiers are retained
        # separately by the deduplication function.
        dedupe_key = ""

    return {
        "don_id": don_id or None,
        "record_id": record_id or None,
        "dedupe_key": dedupe_key,
        "title": str(record.get("Title") or "").strip(),
        "publication_date": (
            publication_date[:10] if publication_date else None
        ),
        "publication_datetime": publication_date or None,
        "last_modified": last_modified or None,
        "overview": html_to_text(record.get("Overview")),
        "epidemiology": html_to_text(record.get("Epidemiology")),
        "response": html_to_text(record.get("Response")),
        "assessment": html_to_text(record.get("Assessment")),
        "advice": html_to_text(record.get("Advice")),
        "summary": html_to_text(record.get("Summary")),
        "item_default_url": slug or None,
        "url": (
            f"{PAGE_BASE_URL}{slug.lstrip('/')}"
            if slug else None
        ),
        "source": "who_don",
    }


# ---------------------------------------------------------------------------
# 6. Deduplicate records
# ---------------------------------------------------------------------------

def dedupe_by_donid(records: list[dict]) -> tuple[list[dict], dict]:
    """
    Prefer the newest revision for repeated DonIds.
    Use the WHO GUID when DonId is absent.
    """

    groups: dict[str, list[dict]] = {}
    anonymous_records: list[dict] = []
    guid_seen: set[str] = set()
    guid_duplicates = 0

    for record in records:
        don_id = str(record.get("DonId") or "").strip()
        record_id = str(record.get("Id") or "").strip()

        if don_id:
            key = f"don:{don_id}"
            groups.setdefault(key, []).append(record)

        elif record_id:
            key = f"guid:{record_id}"

            if key in guid_seen:
                guid_duplicates += 1
            else:
                guid_seen.add(key)
                groups.setdefault(key, []).append(record)

        else:
            # Don't accidentally collapse unrelated records that
            # have neither a DonId nor a GUID.
            anonymous_records.append(record)

    def freshness(record: dict) -> str:
        return str(
            record.get("LastModified")
            or record.get("PublicationDate")
            or record.get("PublicationDateAndTime")
            or ""
        )

    unique: list[dict] = []
    duplicate_groups = 0

    for members in groups.values():
        if len(members) > 1:
            duplicate_groups += 1

        newest = max(members, key=freshness)
        unique.append(newest)

    unique.extend(anonymous_records)

    # Stable, newest-first output after deduplication.
    unique.sort(
        key=lambda record: str(
            record.get("PublicationDate")
            or record.get("PublicationDateAndTime")
            or ""
        ),
        reverse=True,
    )

    stats = {
        "input_records": len(records),
        "unique_records": len(unique),
        "duplicate_groups": duplicate_groups,
        "duplicate_records_removed": len(records) - len(unique),
        "records_without_donid": sum(
            1 for record in records
            if not str(record.get("DonId") or "").strip()
        ),
        "guid_duplicate_records_removed": guid_duplicates,
    }

    return unique, stats


# ---------------------------------------------------------------------------
# 7. Print results
# ---------------------------------------------------------------------------

def print_report(
    raw_records: list[dict],
    normalized: list[dict],
    stats: dict,
    field_report: dict,
    latest_n: int = 5,
) -> None:

    print("\n" + "=" * 72)
    print("WHO Disease Outbreak News - prototype report")
    print("=" * 72)

    print("\n[Required-field verification]")

    for field in REQUIRED_FIELDS:
        result = field_report[field]
        status = "OK" if result["missing"] == 0 else "MISSING"

        print(
            f"  {status:<7} {field:<20}"
            f" present={result['present']},"
            f" missing={result['missing']},"
            f" empty={result['empty_or_null']}"
        )

    print("\n[Record totals]")
    print(f"  Raw records fetched       : {stats['input_records']}")
    print(f"  Unique records            : {stats['unique_records']}")
    print(
        f"  Duplicate records removed: "
        f"{stats['duplicate_records_removed']}"
    )
    print(
        f"  Records without DonId     : "
        f"{stats['records_without_donid']}"
    )
    print(
        f"  Duplicate GUIDs removed  : "
        f"{stats['guid_duplicate_records_removed']}"
    )

    latest = sorted(
        normalized,
        key=lambda record: record.get("publication_datetime") or "",
        reverse=True,
    )[:latest_n]

    print(f"\n[Latest {len(latest)} outbreaks]")

    for index, record in enumerate(latest, start=1):
        print(
            f"  {index}. "
            f"{record.get('publication_date') or 'Unknown date'}"
            f" | {record.get('don_id') or '(no DonId)'}"
        )
        print(f"     {record.get('title') or '(no title)'}")
        print(f"     {record.get('url') or '(no URL)'}")

    print("=" * 72)


# ---------------------------------------------------------------------------
# 8. Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="WHO Disease Outbreak News API prototype"
    )

    parser.add_argument(
        "--max-pages",
        type=int,
        default=0,
        help="Maximum pages to fetch; 0 means all pages.",
    )

    parser.add_argument(
        "--out",
        default=str(PROTO_DIR / "who_outbreaks.json"),
        help="Output path for raw records.",
    )

    parser.add_argument(
        "--normalized-out",
        default=str(PROTO_DIR / "who_outbreaks_normalized.json"),
        help="Output path for normalized records.",
    )

    parser.add_argument(
        "--latest",
        type=int,
        default=5,
        help="Number of latest reports to display.",
    )

    args = parser.parse_args(argv)

    if args.max_pages < 0:
        parser.error("--max-pages cannot be negative")

    if args.latest < 0:
        parser.error("--latest cannot be negative")

    log.info("Fetching WHO Disease Outbreak News")
    log.info("Endpoint: %s", API_URL)
    log.info("No WHO API key is required for this endpoint")

    try:
        raw_records, envelope = fetch_all(
            max_pages=args.max_pages
        )
    except Exception as exc:
        log.error("WHO API fetch failed: %s", exc)
        return 1

    if not raw_records:
        log.error("No records returned by the WHO API")
        return 1

    # Save fetched records.
    raw_path = Path(args.out)
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    with raw_path.open("w", encoding="utf-8") as file:
        json.dump(
            envelope,
            file,
            ensure_ascii=False,
            indent=2,
        )

    log.info(
        "Raw records saved to %s (%.2f MB)",
        raw_path,
        raw_path.stat().st_size / 1_000_000,
    )

    # Verify and deduplicate.
    field_report = verify_fields(raw_records)
    unique_records, stats = dedupe_by_donid(raw_records)

    normalized_records = [
        normalize_record(record)
        for record in unique_records
    ]

    # Save normalized data.
    normalized_path = Path(args.normalized_out)
    normalized_path.parent.mkdir(parents=True, exist_ok=True)

    normalized_envelope = {
        "source": "WHO Disease Outbreak News",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "record_count": len(normalized_records),
        "dedupe_stats": stats,
        "records": normalized_records,
    }

    with normalized_path.open("w", encoding="utf-8") as file:
        json.dump(
            normalized_envelope,
            file,
            ensure_ascii=False,
            indent=2,
        )

    log.info(
        "Normalized records saved to %s (%d records)",
        normalized_path,
        len(normalized_records),
    )

    print_report(
        raw_records,
        normalized_records,
        stats,
        field_report,
        latest_n=args.latest,
    )

    # Safe dry-run only. No Pinecone writes are performed.
    try:
        from rag_bridge import build_rag_documents

        sample_documents = build_rag_documents(
            normalized_records[:3]
        )

        log.info(
            "RAG bridge dry-run built %d sample documents",
            len(sample_documents),
        )
        log.info("Pinecone ingestion was NOT performed")

    except Exception as exc:
        log.warning("RAG bridge dry-run unavailable: %s", exc)

    return 0


if __name__ == "__main__":
    sys.exit(main())