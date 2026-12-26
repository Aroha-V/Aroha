# WHO Disease Outbreak News API Prototype - Workflow Report

**Project:** AROHA - Community health surveillance, from the ground up

**Report date:** 8 October 2026 (updated after the live ingestion run of 7 October 2026)

**Status:** No AROHA application files were modified, and no API keys were created, printed, or committed. On 7 October 2026 the WHO corpus **was ingested** into AROHA's existing Pinecone index, into the separate `who_don` namespace only (3,155 vectors); the India IDSP data in the default namespace (27,108 vectors) was not touched.

**Implementation:** `who_outbreak_prototype/` (`who_outbreaks.py`, `rag_bridge.py`, `test_rag_bridge.py`, `README.md`)

---

## Contents

1. Purpose
2. Architecture diagram
3. Step-by-step workflow
4. The WHO Disease Outbreak News API explained
5. Data cleaning and deduplication
6. Actual prototype results
7. AROHA RAG / Pinecone integration (executed 7 October 2026)
8. Security and licensing
9. Current limitations and next steps
10. Testing and execution guide

---

## 1. Purpose

AROHA's existing assistant answers questions about **India's IDSP disease-surveillance dataset**: a CSV of outbreak records that is embedded and stored in a Pinecone vector index (`aroha-db`) by `Aroha/ingest.py` and queried by `Aroha/return_context.py`. That pipeline only knows what is in the Indian dataset.

The **World Health Organization's Disease Outbreak News (DON)** is the global gold-standard source for outbreak announcements: every event gets an official WHO record with an epidemiological summary, risk assessment, response activities and public advice. Before changing any production code, we wanted answers to four questions:

1. **Can we access the data programmatically?** (API, not web scraping)
2. **What does the data actually look like?** (real fields, real quality issues)
3. **How much cleaning is needed before it could feed a RAG pipeline?**
4. **What are the legal and security constraints on reuse?**

This prototype answers all four questions with **verified, reproducible results** while respecting three hard constraints set at the start:

- Keep the prototype **separate** - zero modifications to existing AROHA files.
- **Do not ingest** anything into Pinecone *until the design was reviewed* - the upload was executed later (7 October 2026, Section 7.5) behind the explicit opt-in gate, after the licensing review in Section 8.2.
- **Never** print, hardcode, or commit API keys; reuse existing configuration conventions where applicable.

Because the WHO endpoint is public, no new credentials were needed at all.

---

## 2. Architecture diagram

The prototype is a linear batch pipeline: fetch once, save the raw truth, then clean and de-duplicate into a second file. The last stage sits behind an explicit switch that the CLI never turns on; it was executed manually once, after review, with every upload guarded by the 40 KB metadata check (Section 7.5).

```text
+-------------------------------------------------+
|  WHO Disease Outbreak News API  (public, no key)|
|  GET https://www.who.int/api/news/              |
|       diseaseoutbreaknews                       |
+---------------------------+---------------------+
                            |
                            v
               (1) FETCH  http_get_json()
                    HTTP GET, 30 s timeout,
                    3 attempts, exponential backoff
                            |
                            v
               (2) PAGINATION LOOP  fetch_all()
                    follow @odata.nextLink
                    50 records/page x 64 pages
                            |
                            v
               (3) SAVE RAW  who_outbreaks.json
                    verbatim records, no mutation
                            |
                            v
               (4) VERIFY + NORMALIZE
                    verify_fields()     9 required fields
                    normalize_record()  HTML -> text, ISO dates,
                                        absolute WHO source URLs
                            |
                            v
               (5) DEDUPLICATE  dedupe_by_donid()
                    key = DonId, fallback guid:<Id>
                    keep newest revision per DonId
                            |
                            v
               (6) REPORT + OUTPUT
                    who_outbreaks_normalized.json
                    print_report(): totals + latest 5
                            |
                            v
               (7) RAG HANDOFF (EXECUTED 7 OCT 2026)
                    rag_bridge.build_rag_documents()
                    -> 384-dim embeddings -> Pinecone
                       index "aroha-db", namespace "who_don"
                       (3,155 vectors; full text stays local,
                        only a 2 KB excerpt goes to metadata)
```

**Key idea:** stages 1-6 are implemented, executed and verified. Stage 7 sits behind an explicit on/off switch that the CLI never turns on; it was executed manually on 7 October 2026 after review, and every upload passes the 40 KB metadata guard first (Sections 7.5-7.6).

---

## 3. Step-by-step workflow

Everything lives in two files:

| File | Role | Size |
|---|---|---|
| `who_outbreak_prototype/who_outbreaks.py` | Fetch, verify, normalize, dedupe, report | 16.4 KB |
| `who_outbreak_prototype/rag_bridge.py` | Pinecone integration: 40 KB guard, full-text hydration, gated upsert | 15.1 KB |
| `who_outbreak_prototype/test_rag_bridge.py` | Offline test suite (27 checks) | 7.9 KB |
| `who_outbreak_prototype/requirements.txt` | `requests`, `python-dotenv` only | 23 B |
| `who_outbreak_prototype/README.md` | Findings, licensing, live-run log, limitations | 9.7 KB |

| Stage | Function | Input | Output |
|---|---|---|---|
| 1. Fetch | `http_get_json(session, url)` | URL string | One page of JSON (dict) |
| 2. Paginate | `fetch_all(max_pages)` | API URL | `(raw_records, envelope)` - 3,197 records |
| 3. Save raw | `main()` | `envelope` | `who_outbreaks.json` (19.0 MB) |
| 4. Verify | `verify_fields(records)` | raw records | per-field present/missing/empty counts |
| 5. Normalize | `normalize_record(rec)` | one raw record | clean 16-field dict |
| 6. Dedupe | `dedupe_by_donid(records)` | raw records | `(unique, stats)` - 3,155 unique |
| 7. Report | `print_report(...)` | stats + normalized | console summary |
| 8. RAG handoff | `rag_bridge.build_rag_documents()` | normalized records | embedding documents, validated against the 40 KB metadata limit |

### Stage 1 - Fetch one page (`http_get_json`)

Plain HTTP GET via `requests.Session` with a fixed `User-Agent`, a 30-second timeout and 3 attempts with exponential backoff (1 s, 2 s) - the same retry style as `Aroha/backend.py` uses for Gemini calls:

```python
def http_get_json(session, url):
    for attempt in range(1, MAX_RETRIES + 1):        # MAX_RETRIES = 3
        try:
            resp = session.get(url, timeout=REQUEST_TIMEOUT)  # 30 s
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            log.warning("GET attempt %d failed: %s", attempt, e)
            if attempt < MAX_RETRIES:
                time.sleep(2 ** (attempt - 1))
    raise RuntimeError("GET failed after 3 attempts")
```

### Stage 2 - Paginate until the data ends (`fetch_all`)

The API returns only 50 records per response. Each response carries `@odata.nextLink` - the URL of the next page. The loop follows it until the link disappears:

```python
while url:
    payload = http_get_json(session, url)
    records.extend(payload.get("value", []))
    pages += 1
    url = payload.get("@odata.nextLink")   # None on the last page
    if url:
        time.sleep(0.15)                   # politeness delay
```

It returns both the raw record list and an *envelope* that preserves the original OData shape plus fetch metadata (`fetched_at_utc`, `source_url`, `page_count`).

### Stage 3 - Save the raw response first

Before any cleaning, the complete response is written verbatim to `who_outbreaks.json`. This is our audit trail: if cleaning logic ever misbehaves, the untouched source data is on disk.

### Stage 4 - Verify fields against the real response

We were asked to verify the response structure *before* extracting. `verify_fields()` checks that each of the nine required fields (`DonId`, `Title`, `PublicationDate`, `Overview`, `Epidemiology`, `Response`, `Assessment`, `Advice`, `ItemDefaultUrl`) is present on every record, and counts how many are empty. Results are in Section 6 - all nine fields exist on all 3,197 records.

### Stage 5 - Normalize (`normalize_record` + `html_to_text`)

Each raw record is mapped to a stable, clean schema: HTML is converted to plain text with a standard-library parser (no new dependencies), dates are trimmed to `YYYY-MM-DD`, and the relative `ItemDefaultUrl` slug is expanded into a full, clickable WHO URL (pattern verified live for both the newest and oldest record).

### Stage 6 - Deduplicate (`dedupe_by_donid`)

Grouping, duplicate detection and conflict resolution as described in Section 5. Returns the unique record list plus a statistics dictionary that is embedded in the normalized output file.

### Stage 7 - Report (`print_report`)

Prints the field-verification table, the record counts (total, unique, duplicates removed, missing `DonId`), sample duplicated `DonId` values, and the latest five outbreaks sorted by publication date.

### Stage 8 - Future RAG handoff

`main()` finishes with a *dry run*: it imports `rag_bridge`, builds documents for the first 3 records only, and logs that ingestion is disabled. This proves the interface works without writing anything anywhere. The live upload (Section 7.5) was run manually, not through the CLI.

---

## 4. The WHO Disease Outbreak News API explained

| Property | Value (verified 6 Oct 2026) |
|---|---|
| Endpoint | `https://www.who.int/api/news/diseaseoutbreaknews` |
| Method | HTTP GET |
| Authentication | **None required** - fully public |
| Response type | JSON, OData style (`application/json; odata.metadata=minimal`) |
| Records per page | 50 |
| Total records | 3,197 (`$count=true` confirmed; matches full pagination) |
| Pagination | `@odata.nextLink` in every response until data ends |
| Query options verified | `$top`, `$skip`, `$filter`, `$orderby`, `$count` |

**Response shape:**

```json
{
  "@odata.context": "...",
  "value": [ { "DonId": "2026-DON618", "Title": "...", ... } ],
  "@odata.nextLink": "https://www.who.int/api/news/diseaseoutbreaknews?$skiptoken=..."
}
```

**Pagination in plain language:** the API is a book you can only read 50 pages of at a time. Each response hands you a bookmark (`@odata.nextLink`) pointing at where to continue. We follow bookmarks until there is none - 64 requests in total, with a 0.15 s pause between them.

**Important fields:**

| Field | Meaning | Notes from verification |
|---|---|---|
| `DonId` | Official DON number, e.g. `2026-DON618` | **Empty on 1,994 of 3,197 records**; 1 non-ASCII junk value (Section 7.6) |
| `Title` | Event title with disease + country | Always populated |
| `PublicationDate` | ISO-8601, e.g. `2026-09-25T15:30:18Z` | Always populated |
| `Overview` | Background/epidemiology narrative | HTML; always populated |
| `Epidemiology` | Case/death figures and trends | HTML; empty on 2,965 records |
| `Response` | Actions by health authorities | HTML; empty on 2,454 records |
| `Assessment` | WHO risk assessment | HTML; empty on 2,434 records |
| `Advice` | Travel/trade and public advice | HTML; empty on 2,274 records |
| `ItemDefaultUrl` | Relative slug, e.g. `/2026-DON618` | Always populated |
| `Id` | Technical GUID, always unique | Used as dedupe fallback |
| `LastModified` | Revision timestamp | Used for newest-revision-wins |

**Source URLs:** `ItemDefaultUrl` alone is not a URL. The working absolute pattern (tested: HTTP 200 for both `2026-DON618` and `2006_03_20-en`) is:

```text
https://www.who.int/emergencies/disease-outbreak-news/item/<ItemDefaultUrl>
```

Note: the more obvious guesses (`/news/item/...`, `/news-room/disease-outbreak-news/item/...`) return HTTP 404 - this was verified experimentally, not assumed.

---

## 5. Data cleaning and deduplication

### 5.1 The `DonId` problem - and the GUID fallback

`DonId` is the natural business key (one DON number per event), but it has two real-world defects that the prototype handles explicitly:

1. **Missing values.** 1,994 of 3,197 records (62%) - mostly pre-2015 records - have an *empty* `DonId`. Deduplicating on `DonId` alone would collapse all of them into one bucket and destroy data.
2. **Duplicates and junk.** 14 `DonId` values appear more than once (WHO re-publishes revised records under the same number), and some values are junk: `DonId = "1997"` (x5), `DonId = "2019DON"` (x27 - one record kept, 26 dropped as revisions), and one value that is not an identifier at all but title text with an en-dash (Section 7.6).

**The rule implemented in `dedupe_by_donid()`:**

```text
if record has a DonId:
        group by DonId
        if group has > 1 member:  -> duplicate detected
        keep the member with the newest LastModified (revision-wins)
else:
        fall back to the technical GUID field "Id" (always present)
        exact GUID repeats are dropped as true duplicates
```

Every record therefore gets a `dedupe_key = DonId` or `dedupe_key = "guid:<Id>"`, which is unique across the whole dataset. The word "detect" matters: duplicates are counted and listed in the report (`duplicate_donid_detail`), not silently dropped.

### 5.2 HTML cleaning

`Overview`, `Epidemiology`, `Response`, `Assessment`, `Advice` and `Summary` contain **HTML** (`<p>`, `<span>`, `<div>`, entities like `&nbsp;`). Embedding HTML into a vector database adds noise and wastes tokens. The `_TextExtractor` (a standard-library `HTMLParser` subclass) converts block tags to line breaks, keeps the text, collapses whitespace, and falls back to a regex strip if the HTML is malformed. Verified: **zero residual HTML tags** across all 3,155 normalized records.

### 5.3 Date normalization

- `publication_datetime` keeps the full ISO-8601 timestamp (for sorting).
- `publication_date` is trimmed to `YYYY-MM-DD` (for display and metadata filters).
- `last_modified` is preserved for revision logic.
- Records missing all dates sort last in "latest N" reporting rather than crashing.

### 5.4 Source URLs

Each normalized record carries both `item_default_url` (raw slug) and `url` (full verified WHO page link) plus `source: "who_don"` - so every future RAG answer can cite a WHO link and carry attribution.

---

## 6. Actual prototype results

All numbers below come from the current artifacts on disk (`python who_outbreaks.py`, exit code 0; re-verified 7-8 October 2026) - the same files that were ingested into Pinecone on 7 October 2026.

### 6.1 Record counts

| Metric | Value |
|---|---|
| Raw records fetched (64 pages) | **3,197** |
| Unique after `DonId` dedupe | **3,155** |
| Duplicate records removed | **42** |
| `DonId` groups with duplicates | 14 (across 1,161 total `DonId` groups) |
| Records without `DonId` (GUID fallback) | 1,994 |
| Exact GUID repeats removed | 0 |
| Fields missing on any record | 0 (all 9 required fields present) |

### 6.2 Output files

| File | Size | Contents |
|---|---|---|
| `who_outbreak_prototype/who_outbreaks.json` | 19.0 MB | Generated locally by `who_outbreaks.py` (not committed): raw response, verbatim: 3,197 records, 64 pages, fetch timestamp |
| `who_outbreak_prototype/who_outbreaks_normalized.json` | 13.8 MB | Generated locally by `who_outbreaks.py` (not committed): 3,155 unique normalized records + embedded dedupe stats |

### 6.3 Latest five outbreaks (printed by `print_report`)

| # | Date | DonId | Title |
|---|---|---|---|
| 1 | 2026-09-25 | 2026-DON618 | Ebola disease caused by Bundibugyo virus - Democratic Republic of the Congo |
| 2 | 2026-09-10 | 2026-DON617 | Ebola disease caused by Bundibugyo virus - Democratic Republic of the Congo |
| 3 | 2026-08-28 | 2026-DON616 | Ebola disease caused by Bundibugyo virus - Democratic Republic of the Congo |
| 4 | 2026-08-14 | 2026-DON615 | Ebola disease caused by Bundibugyo virus - Democratic Republic of the Congo |
| 5 | 2026-08-01 | 2026-DON614 | Ebola disease caused by Bundibugyo virus - Democratic Republic of the Congo |

Each also prints its full source URL, e.g. `https://www.who.int/emergencies/disease-outbreak-news/item/2026-DON618`.

### 6.4 Field verification summary

| Field | Present | Empty / null |
|---|---|---|
| `DonId` | 3,197 | 1,994 |
| `Title` | 3,197 | 0 |
| `PublicationDate` | 3,197 | 0 |
| `Overview` | 3,197 | 0 |
| `Epidemiology` | 3,197 | 2,965 |
| `Response` | 3,197 | 2,454 |
| `Assessment` | 3,197 | 2,434 |
| `Advice` | 3,197 | 2,274 |
| `ItemDefaultUrl` | 3,197 | 0 |

### 6.5 Sample duplicated `DonId` values

`2019DON` (x27), `1997` (x5), plus twelve values appearing twice (e.g. `2004DON133`, `2015DON356`, `2015DON419`, `2015DON428`, `2016DON209`). Note `2019DON` - newest-revision-wins keeps 1 of 27 rows sharing that junk `DonId`; revisit this rule if those rows are distinct events.

---

## 7. AROHA RAG / Pinecone integration (executed 7 October 2026)

### 7.1 How AROHA's existing pipeline works today

`Aroha/ingest.py` reads `idsp_data_final.csv`, builds a text document per row (state, district, disease, dates, cases, deaths, action), embeds it with **`all-MiniLM-L6-v2` (384 dimensions)** and upserts batches of 100 into Pinecone index **`aroha-db`** using the existing **`PC_API_Key`** environment variable. `Aroha/return_context.py` then embeds the user's question, queries `top_k=15`, and optionally applies **India-specific metadata filters** (`state`, `disease`), keeping matches with similarity >= 0.2.

### 7.2 What `rag_bridge.py` adds

`rag_bridge.py` is a drop-in adapter with the same constants and conventions as `ingest.py`:

| Setting | Value (matches `ingest.py`) |
|---|---|
| `INDEX_NAME` | `aroha-db` |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` |
| `EMBEDDING_DIM` | 384 |
| `BATCH_SIZE` | 100 |
| Credential | `PC_API_Key` (existing env var, never logged) |
| `PINECONE_NAMESPACE` | **`who_don`** (new, keeps data isolated) |

- `build_rag_document(rec)` renders one normalized WHO record into an AROHA-style text document (Source, Title, Publication Date, Overview, Epidemiology, Assessment, Response, Advice, URL) - the same *shape* as the `ingest.py` document template so downstream prompts can reuse the assembly style.
- Vector IDs are prefixed dedupe keys (`who-don:2026-DON618`) so they can never collide with `ingest.py`'s numeric IDs (`0`, `1`, `2`, ...), and are sanitized to ASCII, whitespace-free form by `_ascii_id()` (Section 7.6).
- The **full report text is the embedding input only**. Pinecone metadata carries a 2,000-character excerpt plus `source`, `don_id`, `title`, `publication_date`, `last_modified`, `url`, stable `record_id` and `text_chars` - deliberately **no `state` or `district` keys**, and never the full report, because five reports exceed 35 KB and one exceeds Pinecone's 40 KB per-vector metadata limit (Sections 7.5-7.6).

### 7.3 Why a separate namespace protects the India pipeline

`return_context.py` builds filters like `{"state": {"$eq": "Tamil Nadu"}}`. WHO records are global and have no `state`, so:

- with **namespace isolation** (`who_don`), the default query path in `return_context.py` does not even see WHO records - existing India behaviour is bit-for-bit unchanged;
- future code can query the *same* index, same namespace explicitly: `index.query(..., namespace="who_don")`, without a second Pinecone account or index.

The alternative (a dedicated second index) is documented in the prototype README as an open decision; the namespace approach requires no new infrastructure.

### 7.4 The safety gate

```python
def upsert_to_pinecone(documents, enable=False):
    if not enable:
        raise RuntimeError("Pinecone ingestion is disabled. No records have been uploaded.")
```

`who_outbreaks.py` never passes `enable=True`. Pinecone and sentence-transformers are imported **lazily inside the gated function**, so merely running the prototype cannot touch the vector database. Verified: calling it without opt-in raises the `RuntimeError` above (exit code 1, by design).

**Status: executed and verified on 7 October 2026 (Section 7.5). The gate still guards every call: the CLI never passes `enable=True`; the upload ran manually after review, and the 40 KB metadata check passes before any network or key access.**

### 7.5 Live ingestion run (7 October 2026)

Executed manually, sample-first: 100 vectors were uploaded and verified first (per the reviewer's instruction), then the full corpus.

| Metric | Verified result |
|---|---|
| Vectors uploaded | **3,155** -> index `aroha-db`, namespace **`who_don`** |
| India IDSP corpus | 27,108 vectors in the default namespace - **unchanged** |
| Largest metadata | 2,715 B of the 40,960 B limit (guard logged before every upload) |
| Full re-upsert time | 330.9 s (~5.5 min) for 3,155 documents, batch size 100 |
| Sample-first check | 100 vectors first: namespace counts correct, top match score 0.716, context hydrated to 235,703 chars |
| The 41 KB report (`who-don:2024-DON522`) | stored as **2,337 B** metadata; fetch + `hydrate_match` return all **41,313 B** |
| Live semantic queries | `return_who_context()` -> 15 hydrated reports per query (cholera, measles, dengue), ~7 s each |
| Idempotency | re-upsert overwrites by vector ID - a refresh is re-fetch + rerun |

### 7.6 Issues found during live ingestion (and how they were fixed)

Two real bugs surfaced only at the live boundary - both are fixed and covered by regression tests (the offline suite grew from 23 to 27 checks).

**Bug 1 - non-ASCII vector ID (upload rejected mid-run).** One WHO record carries a junk `DonId` made of title text with an en-dash: `'Middle East respiratory syndrome coronavirus - Thailand'` (the raw value contains an en-dash). Pinecone requires ASCII vector IDs, so its batch was rejected about 1,800 records into the first full attempt; the 1,700 vectors accepted before the rejection were harmless because the retry overwrites by ID. **Fix:** `_ascii_id()` strips non-ASCII characters and appends a short sha1 suffix of the original key, so sanitized IDs stay unique and deterministic; the original key remains in metadata `record_id`, so hydration by stable ID still resolves the full report.

**Bug 2 - spaces in vector IDs (fetch by ID returned nothing).** The interim sanitized ID contained a double space. The vector was live - querying with its own text ranked it #1 - but `fetch(ids=[...])` returned an empty result for that ID, making it look missing. **Fix:** `_ascii_id()` now also collapses whitespace runs to hyphens; the one interim space-ID vector was deleted (HTTP 204), re-uploaded under the space-free ID (`who-don:Middle-East-respiratory-syndrome-coronavirus-Thailand-6b31545e`), and verified by fetch + hydrate + query.

Both sanitizations depend only on the stable key, so refresh runs always reproduce identical vector IDs.

---

## 8. Security and licensing

### 8.1 Secrets and credentials

- The WHO API needs **no key**, so there was nothing new to obtain or leak.
- The prototype loads the same `.env` locations AROHA uses (`who_outbreak_prototype/.env`, project root, `Aroha/.env`) via `python-dotenv` - on 7 October `rag_bridge` was fixed to read `Aroha/.env` explicitly, where the existing `PC_API_Key` lives. Values are read with `os.getenv` and **never printed or logged**.
- The only Pinecone credential reference is `os.getenv("PC_API_Key")` inside the gated upsert function - the existing AROHA variable name, unchanged. The 7 October upload used that key in-process only; it was never printed, logged, or written to any file.
- The `.env` file at `Aroha/.env` is ignored (`Aroha/.gitignore` contains `*.env`) and untracked; no credentials were committed, and a content scan of both output JSON files found no key-like strings (the only "secret" matches were the English word *secretions* inside WHO epidemiology prose).
- Existing AROHA credentials were not modified or rotated.

### 8.2 Source attribution and WHO terms of use

Checked against WHO's official *Copyright, Licensing and Permissions* page (https://www.who.int/about/policies/publishing/copyright, fetched 6 Oct 2026):

| Topic | WHO rule | Implication for us |
|---|---|---|
| Licence | WHO material issued under **CC BY-NC-SA 3.0 IGO** | Non-commercial reuse allowed with attribution |
| Attribution | Suggested citation: *[Title]. Geneva: World Health Organization; [Year]. Licence: CC BY-NC-SA 3.0 IGO* | Every ingested record keeps `url` + `source: who_don` for citation |
| Commercial use | **Permission required** for commercial use or licensing content into "electronic database products and services" | Must request permission before any production/commercial deployment |
| WHO logo | May not be used without written authorization | Do not put the WHO logo in the AROHA UI |
| Warranty | WHO provides none; no endorsement | Label answers as sourced from WHO, not endorsed by WHO |
| Adaptations | Translations/adaptations need a disclaimer and same-or-similar licence | RAG summaries are *retrieval*, not adaptation, but keep answers faithful |

**Recommendation:** suitable now for internal research and prototyping with attribution. Before production use: (1) request WHO permission if there is any commercial context, (2) add an attribution line to every WHO-sourced answer, (3) re-check the WHO terms page at launch time.

---

## 9. Current limitations and next steps

### 9.1 What works today (verified)

| Capability | Evidence |
|---|---|
| Fetch all DON records via API | 64 pages, 3,197 records, exit code 0 (run twice) |
| Save raw response verbatim | `who_outbreaks.json`, 19.0 MB, records byte-identical to API |
| Verify required fields on live structure | 9/9 fields present on 3,197/3,197 records |
| Normalize HTML/dates/URLs | 0 residual HTML tags; URLs HTTP-200 verified |
| Deduplicate by `DonId` with GUID fallback | 3,197 -> 3,155; unique `dedupe_key` assertion passed |
| Print totals + latest five | Console report in Section 6 |
| Build RAG documents (40 KB-validated) | 27-check offline test suite + CLI dry run over 3 real records |
| Live Pinecone upsert to `who_don` | **3,155 vectors, 7 Oct 2026**; India default namespace unchanged (Section 7.5) |
| Live retrieval with full-text hydration | `return_who_context()` -> 15 hydrated reports/query; 41 KB report round-trips (Section 7.5) |

### 9.2 What is NOT done (explicitly)

| Item | Status |
|---|---|
| AROHA application files | **Unmodified** - all work is inside `who_outbreak_prototype/` plus this report |
| Backend wiring | WHO retrieval is a separate function (`return_who_context()`); AROHA's chat backend does not call it yet |
| Automated tests | `test_rag_bridge.py` (27 offline checks) exists but is not pytest-based; no mocked-API tests for pagination/dedupe yet |
| Incremental refresh | Ingestion is idempotent, but refresh is manual (full re-fetch ~20 s + ~5.5 min re-upsert); no delta/scheduling |
| Production licensing sign-off | Pending WHO permission decision for commercial use (ingestion so far is internal/non-commercial) |
| Live query latency | ~7 s per query - the embedding model is reloaded per call; cache it before serving users |

### 9.3 Suggested next steps

1. Sign off WHO licensing for the intended use (Section 8.2).
2. Wire `return_who_context()` into AROHA's backend as a second context source alongside `return_context()` - the namespace isolation that protects the India corpus is already proven live.
3. Add a pytest suite with mocked API pages (pagination, dedupe edge cases, HTML cleaning).
4. Extract structured entities (disease, country, cases/deaths) from `Overview` to add filterable metadata.
5. Add a one-command refresh (fetch + delta upsert) and cache the embedding model to cut the ~7 s query latency.

---

## 10. Testing and execution guide

### 10.1 Prerequisites

| Requirement | Verified version |
|---|---|
| Python | 3.13.5 |
| `requests` | 2.32.4 |
| `python-dotenv` | 1.1.1 |
| Network access to `www.who.int` | Required for fetch (no auth) |
| Core install | `pip install -r who_outbreak_prototype/requirements.txt` |
| Only for live Pinecone steps | `pip install pinecone sentence-transformers` (pinecone 10.0.0, sentence-transformers 6.1.0 verified) + `PC_API_Key` in `Aroha/.env` |

No API key is needed for the fetch / normalize / dedupe / offline-test stages; only the optional live-ingestion and live-query steps read `PC_API_Key`.

### 10.2 Commands and verified expected outputs

**Full run (the main test):**

```bash
cd who_outbreak_prototype
python who_outbreaks.py
```

Expected (verified, exit code 0): the fetch completes all 64 pages, then the report appears, ending with:

```text
Raw records saved to ...who_outbreaks.json (18.96 MB)
Normalized records saved to ...who_outbreaks_normalized.json (3155 records)

[Record totals]
  Raw records fetched       : 3197
  Unique records            : 3155
  Duplicate records removed: 42
  Records without DonId     : 1994
  Duplicate GUIDs removed  : 0
...
[Latest 5 outbreaks]
  1. 2026-09-25 | 2026-DON618
     Ebola disease caused by Bundibugyo virus - Democratic Republic of the Congo
     https://www.who.int/emergencies/disease-outbreak-news/item/2026-DON618
...
RAG bridge dry-run built 3 sample documents
Pinecone ingestion was NOT performed
```

Runtime is about 20 seconds.

**Quick smoke test (2 pages, writes to throwaway files):**

```bash
python who_outbreaks.py --max-pages 2 --out test_raw.json --normalized-out test_norm.json
```

Expected (verified, exit code 0): the fetch stops after 2 pages, then `Raw records fetched       : 100` and `Unique records            : 100` (the newest 100 records contain no duplicates). Delete the two test files afterwards.

**Artifact integrity check (exit code 0, prints `3197 3155 3155`):**

```bash
python -c "import json; r=json.load(open('who_outbreaks.json', encoding='utf-8')); n=json.load(open('who_outbreaks_normalized.json', encoding='utf-8')); print(len(r['value']), n['record_count'], len({x['dedupe_key'] for x in n['records']}))"
```

Note the explicit `encoding='utf-8'` argument: on Windows the default locale codec (cp1252) cannot decode these UTF-8 files and raises `UnicodeDecodeError`. Always open JSON artifacts with `encoding='utf-8'`.

**Offline test suite (27 checks, no API key needed):**

```bash
python test_rag_bridge.py
```

Expected (verified, exit code 0): `All 27 checks passed.` - covers the 40 KB metadata guard, stable-ID hydration, namespace isolation, ASCII/space-safe vector IDs, and both safety gates.

**Live read-only verification (needs `PC_API_Key`):**

```bash
python -c "import os, rag_bridge; from pinecone import Pinecone; idx = Pinecone(api_key=os.environ['PC_API_Key']).Index('aroha-db'); ns = idx.describe_index_stats().namespaces; print({k: v.vector_count for k, v in ns.items()})"
```

Expected: namespace counts `{'__default__': 27108, 'who_don': 3155}`.

**Safety-gate check (expected to FAIL with a specific error):**

```bash
python -c "from rag_bridge import upsert_to_pinecone; upsert_to_pinecone([], enable=False)"
```

Expected (verified): `RuntimeError: Pinecone ingestion is disabled. No records have been uploaded.` and exit code 1. This failure **is** the pass condition - it proves ingestion cannot happen by accident.

### 10.3 Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `GET failed after 3 attempts` | No network / WHO unreachable | Check connectivity; rerun - retries with backoff already happen |
| Report shows `MISS` on a required field | WHO changed the response structure | Stop; re-verify the API before trusting extraction |
| `UnicodeDecodeError` opening a JSON file | Windows default codec is cp1252 | Always pass `encoding='utf-8'` to `open()` |
| `RuntimeError: Pinecone ingestion is disabled...` | Safety gate doing its job | Expected; only pass `enable=True` after review (done 7 Oct 2026) |
| `PineconeValueError: Vector ID must contain only ASCII` | New WHO record with non-ASCII `DonId` | Handled by `_ascii_id()` (Section 7.6); seen live 7 Oct 2026 |
| `fetch(ids=[...])` returns empty but queries find the vector | Vector ID contained spaces | Handled by `_ascii_id()` (Section 7.6); rebuild IDs space-free and re-upsert |
| Garbled characters in console output | Windows console code page | Run `chcp 65001` or redirect output to a file |
| Output files locked | They are open in an editor | Close the file and rerun |

---

*End of report. Generated from the verified implementation in `who_outbreak_prototype/`; last updated 8 October 2026 after the live ingestion run (Sections 7.5-7.6) and a full re-verification of every number.*
