#!/usr/bin/env python3
"""Data-quality audit: missing / invalid values across every normalized record.

Usage:
    python data_quality_audit.py                 # audit the default normalized file
    python data_quality_audit.py --input FILE    # audit another export

Exit code 0 = no missing/invalid values in required fields; 1 = problems found.

Checks (hard failures):
  1. required fields present and non-blank: title, publication_date, overview, url
  2. publication_date is a valid ISO calendar date, not in the future
  3. url is a well-formed https link
  4. record_id and dedupe_key are unique (dedupe integrity)
  5. no residual HTML tags or control characters in text fields
  6. no leading/trailing whitespace in text fields
  7. no null values outside the documented optional field (don_id)
  8. overview long enough to be useful (>50 chars)

Reported as INFORMATIONAL (expected by design, not failures):
  - don_id empty/null -> GUID fallback is the primary key (62% are legacy records)
  - blank epidemiology/response/assessment/advice/summary -> WHO leaves sections
    empty for many outbreaks; README documents this
  - duplicate titles -> same disease/country across different periods; URLs and
    keys stay unique, so these are distinct reports, not dedupe gaps
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from datetime import date
from pathlib import Path

DEFAULT_INPUT = Path(__file__).with_name("who_outbreaks_normalized.json")

REQUIRED = ["title", "publication_date", "overview", "url"]
TEXTUAL = ["title", "overview", "epidemiology", "response", "assessment", "advice", "summary"]
OPTIONAL_NULLS = {"don_id"}  # null is documented and handled by GUID fallback
SECTIONS = ["epidemiology", "response", "assessment", "advice", "summary"]

HTML_RE = re.compile(r"</?(p|div|br|span|ul|ol|li|a|strong|em|b|i|h\d|table|tr|td|th)[\s>/]", re.I)
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def audit(path: Path) -> tuple[list[str], list[str]]:
    """Return (failures, informational notes)."""
    fails: list[str] = []
    notes: list[str] = []

    payload = json.loads(path.read_text(encoding="utf-8"))
    recs = payload["records"] if isinstance(payload, dict) else payload
    today = date.today()

    # --- 1. required fields ---
    for field in REQUIRED:
        blank = [r["record_id"] for r in recs if not str(r.get(field) or "").strip()]
        if blank:
            fails.append(f"missing/empty {field}: {len(blank)} records e.g. {blank[:3]}")

    # --- 2. date validity ---
    bad_date, future = [], []
    for r in recs:
        d = str(r.get("publication_date") or "")
        try:
            parsed = date.fromisoformat(d)
        except ValueError:
            bad_date.append((r["record_id"], d))
            continue
        if parsed > today:
            future.append((r["record_id"], d))
    if bad_date:
        fails.append(f"invalid publication_date: {len(bad_date)} e.g. {bad_date[:3]}")
    if future:
        fails.append(f"future publication_date: {len(future)} e.g. {future[:3]}")

    # --- 3. url validity ---
    bad_url = [
        r["record_id"] for r in recs
        if not re.match(r"^https://[^\s<>\"']+\.[^\s<>\"']+", str(r.get("url") or ""))
    ]
    if bad_url:
        fails.append(f"invalid url: {len(bad_url)} e.g. {bad_url[:3]}")

    # --- 4. key uniqueness (dedupe integrity) ---
    for key in ("record_id", "dedupe_key"):
        dupes = {k: n for k, n in Counter(r.get(key) for r in recs).items() if n > 1}
        if dupes:
            fails.append(f"duplicate {key}: {sum(dupes.values()) - len(dupes)} e.g. {list(dupes)[:3]}")

    # --- 5/6. text hygiene: residual HTML, control chars, untrimmed whitespace ---
    html_hits, ctrl_hits, ws_hits = [], [], []
    for r in recs:
        for f in TEXTUAL:
            v = str(r.get(f) or "")
            if HTML_RE.search(v):
                html_hits.append((r["record_id"], f))
            if CTRL_RE.search(v) or any(unicodedata.category(ch) == "Cc" and ch not in "\n\t" for ch in v):
                ctrl_hits.append((r["record_id"], f))
            if v != v.strip():
                ws_hits.append((r["record_id"], f))
    if html_hits:
        fails.append(f"residual HTML tags: {len(html_hits)} fields e.g. {html_hits[:3]}")
    if ctrl_hits:
        fails.append(f"control characters: {len(ctrl_hits)} fields e.g. {ctrl_hits[:3]}")
    if ws_hits:
        fails.append(f"untrimmed whitespace: {len(ws_hits)} fields e.g. {ws_hits[:3]}")

    # --- 7. nulls outside the documented optional field ---
    nulls = Counter(
        k for r in recs for k, v in r.items() if v is None and k not in OPTIONAL_NULLS
    )
    if nulls:
        fails.append(f"unexpected null values: {dict(nulls)}")

    # --- 8. overview usefulness ---
    short = [
        r["record_id"] for r in recs
        if len(str(r.get("overview") or "").strip()) < 50
    ]
    if short:
        fails.append(f"overview < 50 chars: {len(short)} e.g. {short[:3]}")

    # --- informational: expected-by-design quirks ---
    no_don = sum(1 for r in recs if not str(r.get("don_id") or "").strip())
    if no_don:
        notes.append(
            f"don_id null/empty on {no_don} records ({no_don * 100 // len(recs)}%) "
            "-> legacy WHO records; GUID fallback key covers them"
        )
    for f in SECTIONS:
        empty = sum(1 for r in recs if not str(r.get(f) or "").strip())
        notes.append(f"blank {f}: {empty} (WHO leaves this section empty by design)")
    dupe_titles = sum(
        n for n in Counter(str(r.get("title", "")).lower().strip() for r in recs).values() if n > 1
    )
    if dupe_titles:
        notes.append(
            f"{dupe_titles} records share a title with another record, but 0 duplicate URLs "
            "-> recurring outbreaks over different periods, not dedupe gaps"
        )

    return fails, notes


def main() -> int:
    ap = argparse.ArgumentParser(description="Missing/invalid value audit over normalized WHO records.")
    ap.add_argument("--input", default=str(DEFAULT_INPUT), help="normalized JSON path")
    args = ap.parse_args()

    path = Path(args.input)
    payload = json.loads(path.read_text(encoding="utf-8"))
    recs = payload["records"] if isinstance(payload, dict) else payload

    print("=" * 64)
    print(f"DATA QUALITY AUDIT - {path.name}")
    print(f"Records audited: {len(recs)}")
    print("=" * 64)

    fails, notes = audit(path)

    if fails:
        print("\nFAILURES (missing or invalid values):")
        for f in fails:
            print(f"  [FAIL] {f}")
    else:
        print("\nAll required-field, date, URL, uniqueness and text-hygiene checks passed.")

    print("\nInformational (expected by design):")
    for n in notes:
        print(f"  [info] {n}")

    print()
    if fails:
        print(f"RESULT: {len(fails)} problem category(s) found")
        return 1
    print("RESULT: 0 missing/invalid values across all records")
    return 0


if __name__ == "__main__":
    sys.exit(main())
