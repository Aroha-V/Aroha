# WHO Disease Outbreak News - Prototype (standalone)

A separate Python prototype for the WHO Disease Outbreak News (DON) API.
It is intentionally **isolated from the AROHA application code**: no
existing AROHA file was modified. On 2026-10-07 the WHO corpus **was
ingested** into AROHA's Pinecone index — into the separate `who_don`
namespace only (3,155 vectors); the India IDSP `__default__` namespace
(27,108 vectors) was not touched.

## API (verified 2026-10-06)

```
GET https://www.who.int/api/news/diseaseoutbreaknews
```

- Public endpoint — **no API key required** (nothing to obtain, nothing to leak).
- OData-style JSON: `{"@odata.context", "value": [...], "@odata.nextLink"}`
- 50 records per page; follows `@odata.nextLink` (64 pages / 3,197 records total).
- Supports `$top`, `$skip`, `$filter`, `$orderby`, `$count`
  (e.g. `$orderby=PublicationDate desc`, `$count=true` → 3,197).
- Fields verified present on **every** record: `DonId`, `Title`,
  `PublicationDate`, `Overview`, `Epidemiology`, `Response`, `Assessment`,
  `Advice`, `ItemDefaultUrl` (+ `Id` GUID, `LastModified`, `Summary`).
- Item pages: `https://www.who.int/emergencies/disease-outbreak-news/item/<ItemDefaultUrl>`
  (verified 200 for both newest `2026-DON618` and oldest `2006_03_20-en`;
  `ItemDefaultUrl` is a relative slug like `/2026-DON618`).

The prototype uses the API only — no webpage scraping.

## Files

| File | Purpose |
|---|---|
| `who_outbreaks.py` | Fetch → save raw → verify fields → normalize → dedupe by `DonId` → report |
| `rag_bridge.py` | RAG/Pinecone integration: excerpt-only metadata (40 KB guard), stable-ID full-text retrieval, `who_don` namespace query; upsert gated behind `enable=True`, executed 2026-10-07 |
| `test_rag_bridge.py` | Offline tests (27 checks): 40 KB metadata limit, hydration, namespace isolation, ASCII/space-safe IDs, safety gates — no API key needed |
| `test_live.ps1` | PowerShell runner: 6 live checks (index counts, 40 KB fix, hydrated search, India isolation, India retrieval, safety gate) + one PASS/FAIL summary |
| `who_latest_demo.py` → `who_latest.html` | Standalone latest-outbreaks demo: renders the newest WHO records from the normalized JSON to a self-contained page (no server, no keys, no AROHA files); includes a print stylesheet for PDF export |
| `WHO_Latest_Outbreaks_Demo.pdf` | Printable 4-page export of the demo page (headless Chrome, 15 cards), for sharing in reviews |
| `who_latest_demo.py --country India` → `who_india.html` | Country view: India-specific WHO reports (title-matched, archive years labeled) with an at-a-glance disease-family table |
| `WHO_India_Outbreaks_Demo.pdf` | Printable 9-page export of the India view (36 reports), for sharing in reviews |
| `data_quality_audit.py` | Missing/invalid-value audit over every normalized record: required fields, date/URL validity, key uniqueness, text hygiene; exit 0/1; known WHO quirks reported as informational |
| `requirements.txt` | `requests`, `python-dotenv` (both already used/installed) |
| `who_outbreaks.json` | Raw API response, verbatim (all 64 pages, 3,197 records) |
| `who_outbreaks_normalized.json` | Normalized, deduplicated records (3,155) |

## Usage

```bash
python who_outbreaks.py                 # fetch all pages
python who_outbreaks.py --max-pages 2   # quick test (100 records)
python who_outbreaks.py --latest 10     # print 10 latest outbreaks
python test_rag_bridge.py               # offline checks: 40 KB limit, hydration, gates
python data_quality_audit.py            # missing/invalid values across all records (exit 0/1)
powershell -ExecutionPolicy Bypass -File .\test_live.ps1   # live checks (read-only, ~40 s)
python who_latest_demo.py               # render who_latest.html (latest 15, with filter)
python who_latest_demo.py --country India --out who_india.html   # India view (36 reports + stats table)
python who_latest_demo.py --country India --include-overview --out who_india.html
                                          # + the 104 reports mentioning India in their overview

# export the demo page to a shareable PDF (headless Chrome, no header/footer):
"/c/Program Files/Google/Chrome/Application/chrome.exe" --headless=new --no-pdf-header-footer \
  --user-data-dir=/tmp/chrome-pdf --print-to-pdf="$(pwd)/WHO_Latest_Outbreaks_Demo.pdf" \
  "file:///$(pwd -W 2>/dev/null || pwd)/who_latest.html"
# same command for the India page: who_india.html -> WHO_India_Outbreaks_Demo.pdf
```

## Data quality findings (dedupe design)

- **3,197** raw records → **3,155** unique after dedupe (**42 removed**;
  re-verified 2026-10-07: `dedupe_key` and `record_id` are both unique in
  the normalized file).
- **1,994 records (62%) have an EMPTY `DonId`** — mostly pre-2015 records.
  `DonId` alone cannot be the sole primary key; the prototype uses
  `dedupe_key = DonId or "guid:<Id>"` (the GUID `Id` is always present).
- **14 `DonId` values are duplicated** (e.g. `2004DON133`, `2012-DON9`);
  the newest revision (by `LastModified`) is kept.
- The current feed has **no exact GUID repeats**
  (`guid_duplicate_records_removed: 0` in `dedupe_stats`); the GUID
  fallback exists for the 1,994 records whose `DonId` is empty.
- Junk `DonId` values exist (e.g. `DonId = "1997"` appears 5 times) —
  treat `DonId` as opaque, never parse year out of it.
- **1 `DonId` is non-ASCII** (`'Middle East respiratory syndrome
  coronavirus – Thailand'` — title text in the `DonId` field). Vector IDs
  are sanitized to ASCII/space-free with a sha1 suffix; the original key
  stays in metadata `record_id`, so hydration by stable ID still works.
- Rich-text fields (`Overview`, `Epidemiology`, …) are **HTML**, often empty
  (`Epidemiology` empty on 2,965/3,197). Normalization strips HTML to plain
  text with a stdlib parser (verified: no residual HTML tags).

## AROHA RAG / Pinecone integration (executed 2026-10-07)

`rag_bridge.py` reuses AROHA's existing configuration, unchanged:

- Same env var **`PC_API_Key`** (as `Aroha/Aroha/ingest.py`),
  loaded via `load_dotenv()` from the same `.env` locations
  (`Aroha/Aroha/.env`, project root). Keys are never printed.
- Same index `aroha-db`, same model `all-MiniLM-L6-v2` (384 dims),
  same batch size (100), same document-template style as `ingest.py`.
- WHO records go to a **separate namespace** `who_don` so they never
  pollute the India IDSP corpus or break `return_context.py`'s
  `state`/`disease` metadata filters (WHO records carry no state).
- `build_rag_documents()` is pure (no network I/O), dry-run tested, and
  validates every document against the metadata limit below.
- `upsert_to_pinecone()` raises unless `enable=True` is passed explicitly;
  the CLI never calls it. It was executed manually on 2026-10-07 after
  the licensing review below (internal/non-commercial use, with
  attribution metadata on every record).

### Live ingestion run (2026-10-07)

| Metric | Result |
|---|---|
| Vectors uploaded | **3,155** → index `aroha-db`, namespace **`who_don`** |
| India IDSP corpus | 27,108 in `__default__` — **untouched** |
| Largest metadata | 2,715 B of the 40,960 B limit (guard logged every run) |
| Full re-upsert time | ~5.5 min (batched encoding, batch size 100) |
| Live queries | `return_who_context()` returns 15 hydrated reports/query (cholera/measles/dengue), ~7 s |
| 41 KB report (`2024-DON522`) | stored as 2,337 B metadata; hydrates back to all 41,313 B locally |

Notes from the run:
- **`fetch` by ID fails for IDs containing spaces** (the interim
  sanitizer allowed them). `_ascii_id()` now collapses whitespace to
  hyphens; the one interim space-ID vector was deleted and re-uploaded
  space-free, then verified by fetch + query.
- Re-ingestion is **idempotent** (upsert overwrites by ID): refresh =
  re-run `who_outbreaks.py`, then the upsert with `enable=True`.

### Pinecone 40 KB metadata limit (design, verified offline)

Measured on the current 3,155 documents: **1 report exceeds 40 KB of full
text** (`who-don:2024-DON522`, 41,313 bytes) and **5 exceed 35 KB**, so
storing the complete report in metadata (the `ingest.py` pattern, where
`metadata["text"] = document`) would produce vectors Pinecone rejects.

Policy implemented in `rag_bridge.py`:

| Content | Where it lives |
|---|---|
| Complete report text | `who_outbreaks_normalized.json` (source of truth) **and** the vector's embedding input (`doc["text"]`) |
| Short excerpt (first 2,000 chars) + metadata: title, dates, URL, stable `record_id` | Pinecone metadata **only** |

- `validate_metadata()` checks serialized UTF-8 size against
  `METADATA_MAX_BYTES = 40 KB` and raises naming the offending IDs. It runs
  in `build_rag_documents()` (fail early) and at the top of
  `upsert_to_pinecone()` **before any network or key access** (fail safe).
  Measured metadata sizes: min 663 B, median 2,331 B, **max 2,715 B**.
- Full text is reloaded at query time by stable ID: `get_full_who_report()`
  (cached index over the normalized JSON; accepts a dedupe key like
  `don:2024-DON522`, the WHO GUID, or the `who-…` vector ID) and
  `hydrate_match()`, which expands a Pinecone hit back to the complete report.
- `return_who_context()` mirrors `return_context.py`'s contract
  (`"query_error"` when nothing matches) but (a) queries the `who_don`
  namespace and (b) hydrates full text from the local JSON — because
  `return_context.py` expects full text in metadata, while WHO metadata
  holds only the excerpt.
- India IDSP isolation: `return_context.py` queries the **default**
  namespace (no `namespace` argument), WHO records live in `who_don`, so
  neither function can return the other's records; `state`/`disease`
  filters are untouched.
- Covered by `test_rag_bridge.py` (27 offline checks with a fake
  index/model — no API key needed); the live path was verified separately
  by the 2026-10-07 ingestion run above.

## Source terms & licensing (checked before recommending production use)

Source: WHO Copyright, Licensing and Permissions
(https://www.who.int/about/policies/publishing/copyright), fetched 2026-10-06:

- WHO materials issued under **CC BY-NC-SA 3.0 IGO** may be reused without
  permission for **non-commercial** purposes with attribution
  (suggested citation: *[Title]. Geneva: World Health Organization; [Year].
  Licence: CC BY-NC-SA 3.0 IGO*).
- **Commercial use requires WHO permission** (explicit: "Permission is
  required for commercial uses and licensing of WHO materials, such as using
  the material in the context of a commercial activity"). This includes
  licensing WHO content into "electronic database products and services".
- WHO logo may not be used without written authorization; no warranty;
  WHO must not be used to endorse products.
- Adaptations/translations must carry the required disclaimer and be licensed
  under same-or-similar terms.

**Recommendation:** fine for research/internal prototypes with attribution.
Before **production** use (especially any commercial context), request
permission from WHO via their permissions form and add attribution metadata
to every ingested record (the prototype stores `url` + `source` for this).

## Known issues / limitations

- Full fetch takes ~20 s and writes ~19 MB raw JSON (use `--max-pages` in CI).
- `@odata.count` (3,197) matched the paginated total exactly on 2026-10-06,
  but the API has no stability guarantee; re-verify if counts diverge.
- `DonId` emptiness (62%) means downstream joins on `DonId` must handle nulls.
- The API is undocumented publicly; field names may change without notice.
- Live ingestion was executed and verified on 2026-10-07 (namespace
  counts, fetch-by-ID, hydration, live queries). `upsert_to_pinecone`
  still refuses to run without explicit `enable=True`. The space-in-ID
  fetch caveat is permanently handled by `_ascii_id()` sanitization.
- `get_full_who_report` keeps the ~14 MB normalized JSON parsed in memory
  (one cached index) — fine locally; revisit if this becomes a service.
