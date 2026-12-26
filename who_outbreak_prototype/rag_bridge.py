"""WHO Disease Outbreak News RAG bridge for AROHA.

DESIGN ONLY by default. Building documents does not write to Pinecone.
Pinecone ingestion requires an explicit enable=True argument.

Metadata policy (Pinecone's 40 KB per-vector metadata limit):
  * The full report text is embedded into the vector but is NOT stored in
    metadata -- 5 of 3,155 reports exceed 35 KB and one (2024-DON522,
    ~41 KB) exceeds 40 KB on its own.
  * Metadata carries only a short excerpt (EXCERPT_MAX_CHARS) plus report
    metadata (title, dates, URL, stable record_id).
  * The complete report stays in who_outbreaks_normalized.json and is
    retrievable by its stable ID (get_full_who_report / hydrate_match).
  * return_who_context() mirrors Aroha/Aroha/return_context.py's contract
    but hydrates full text at query time, because return_context.py
    expects full text in metadata while WHO metadata holds only an excerpt.
  * Everything lives in the `who_don` namespace; return_context() queries
    the default namespace (India IDSP corpus), so the corpora stay
    isolated and AROHA's state/disease filters remain untouched.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Reuse AROHA's existing .env locations (values are never printed or
# modified): prototype dir > project root > Aroha/Aroha/.env.
# First file found wins; variables already set in the environment win too.
_HERE = Path(__file__).resolve().parent
for _env_file in (
    _HERE / ".env",
    _HERE.parent / ".env",
    _HERE.parent / "Aroha" / ".env",
    _HERE.parent / "Aroha" / "Aroha" / ".env",
):
    if _env_file.is_file():
        load_dotenv(_env_file, override=False)

log = logging.getLogger(__name__)

# Match the existing AROHA index and embedding model.
INDEX_NAME = "aroha-db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
BATCH_SIZE = 100

# Keep WHO records separate from the existing India IDSP corpus.
PINECONE_NAMESPACE = "who_don"

# Pinecone rejects any vector whose metadata serializes above 40 KB.
METADATA_MAX_BYTES = 40 * 1024
# Full reports are embedded; metadata keeps only an excerpt.
EXCERPT_MAX_CHARS = 2000

DEFAULT_NORMALIZED_FILE = str(
    Path(__file__).resolve().parent / "who_outbreaks_normalized.json"
)


def _record_text(rec: dict[str, Any]) -> str:
    """Full report text: the embedding input (never stored in metadata)."""
    return (
        "Source: WHO Disease Outbreak News\n"
        f"Title: {rec.get('title') or ''}\n"
        f"Publication Date: {rec.get('publication_date') or 'Unknown'}\n"
        f"Overview:\n{rec.get('overview') or ''}\n"
        f"Epidemiology:\n{rec.get('epidemiology') or ''}\n"
        f"Assessment:\n{rec.get('assessment') or ''}\n"
        f"Response:\n{rec.get('response') or ''}\n"
        f"Advice:\n{rec.get('advice') or ''}\n"
        f"URL: {rec.get('url') or ''}"
    )


def metadata_size_bytes(metadata: dict[str, Any]) -> int:
    """Serialized UTF-8 size of metadata, the quantity Pinecone caps at 40 KB."""
    return len(json.dumps(metadata, ensure_ascii=False).encode("utf-8"))


def validate_metadata(documents: list[dict[str, Any]]) -> int:
    """Fail fast if any metadata would exceed Pinecone's 40 KB limit.

    Returns the largest metadata size in bytes so callers can log it.
    """
    largest = 0
    offenders: list[tuple[str, int]] = []

    for doc in documents:
        size = metadata_size_bytes(doc.get("metadata") or {})
        largest = max(largest, size)
        if size > METADATA_MAX_BYTES:
            offenders.append((str(doc.get("id") or "?"), size))

    if offenders:
        details = ", ".join(f"{doc_id}={size}B" for doc_id, size in offenders[:5])
        raise ValueError(
            f"{len(offenders)} document(s) exceed Pinecone's "
            f"{METADATA_MAX_BYTES}-byte metadata limit: {details}. "
            "Keep the full report in who_outbreaks_normalized.json and "
            "store only an excerpt in metadata."
        )

    return largest


def _ascii_id(dedupe_key: str) -> str:
    """Return a Pinecone-safe (ASCII, whitespace-free) vector ID.

    Pinecone rejects non-ASCII IDs, and fetch/delete by ID is unreliable
    for IDs containing spaces. WHO's feed contains at least one junk DonId
    made of title text with an en-dash, so: strip non-ASCII characters,
    collapse whitespace runs to hyphens, and append a short hash of the
    original key so two sanitized keys can never collide. The ORIGINAL key
    stays in metadata.record_id, so hydration by stable ID is unaffected.
    """
    safe = dedupe_key.encode("ascii", "ignore").decode("ascii")
    safe = re.sub(r"\s+", "-", safe.strip())
    if safe == dedupe_key:
        return dedupe_key
    digest = hashlib.sha1(dedupe_key.encode("utf-8")).hexdigest()[:8]
    return f"{safe}-{digest}"


def build_rag_document(rec: dict[str, Any]) -> dict[str, Any]:
    """Convert one normalized WHO record into a RAG document.

    `text` (the full report) is the embedding input; `metadata` keeps only
    an excerpt so every vector stays under Pinecone's 40 KB metadata limit.
    """
    dedupe_key = rec.get("dedupe_key") or rec.get("record_id")

    if not dedupe_key:
        raise ValueError("WHO record is missing a dedupe_key or record_id")

    title = rec.get("title") or ""
    publication_date = rec.get("publication_date") or ""
    url = rec.get("url") or ""

    text = _record_text(rec)

    metadata: dict[str, Any] = {
        "source": "who_don",
        "don_id": str(rec.get("don_id") or ""),
        "title": title,
        "publication_date": publication_date,
        "last_modified": rec.get("last_modified") or "",
        "url": url,
        "record_id": str(dedupe_key),
        # Excerpt only -- the full report is hydrated at query time.
        "text": text[:EXCERPT_MAX_CHARS],
        "text_chars": len(text),
    }

    # If metadata ever grows too large (e.g. a very long title), shrink the
    # excerpt instead of failing the whole build; validate_metadata() is
    # the hard stop for anything that still does not fit.
    while (
        metadata_size_bytes(metadata) > METADATA_MAX_BYTES
        and len(metadata["text"]) > 200
    ):
        metadata["text"] = metadata["text"][: len(metadata["text"]) // 2]

    return {
        "id": f"who-{_ascii_id(str(dedupe_key))}",
        # Full text: embedded into the vector, never sent to Pinecone.
        "text": text,
        "metadata": metadata,
    }


def build_rag_documents(
    normalized_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert normalized WHO records into RAG documents without network I/O.

    Every document is checked against Pinecone's 40 KB metadata limit, so
    an oversized record fails here instead of during upload.
    """
    documents = [
        build_rag_document(record)
        for record in normalized_records
    ]
    largest = validate_metadata(documents)
    log.debug(
        "Built %d documents; largest metadata %d of %d bytes",
        len(documents),
        largest,
        METADATA_MAX_BYTES,
    )
    return documents


# path -> (mtime, {stable_id: record}); caches the ~14 MB normalized JSON
# so hydrating top-k matches does not re-parse it for every hit.
_REPORT_INDEX_CACHE: dict[str, tuple[float, dict[str, dict[str, Any]]]] = {}


def _report_index(normalized_file: str) -> dict[str, dict[str, Any]]:
    """Build (and cache) a stable-ID lookup over the normalized reports."""
    path = Path(normalized_file).resolve()

    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {}

    cached = _REPORT_INDEX_CACHE.get(str(path))
    if cached is not None and cached[0] == mtime:
        return cached[1]

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    index: dict[str, dict[str, Any]] = {}

    for record in data.get("records", []):
        dedupe_key = str(record.get("dedupe_key") or "")
        record_id = str(record.get("record_id") or "")

        if dedupe_key:
            index.setdefault(dedupe_key, record)
            index.setdefault(f"who-{dedupe_key}", record)
        if record_id:
            index.setdefault(record_id, record)

    _REPORT_INDEX_CACHE[str(path)] = (mtime, index)
    return index


def get_full_who_report(
    dedupe_key: str,
    normalized_file: str = DEFAULT_NORMALIZED_FILE,
) -> dict[str, Any] | None:
    """Return a full normalized WHO report by its stable ID.

    Accepts a dedupe key (`don:2024-DON522` / `guid:<uuid>`), the raw WHO
    GUID (`record_id`), or the Pinecone vector ID (`who-don:2024-DON522`).
    Returns None when the record is not in the local normalized JSON.
    """
    return _report_index(normalized_file).get(str(dedupe_key))


def hydrate_match(
    match: dict[str, Any],
    normalized_file: str = DEFAULT_NORMALIZED_FILE,
) -> dict[str, Any]:
    """Expand one Pinecone match into full-text context.

    Metadata holds only an excerpt (40 KB limit), so the complete report
    is re-loaded from who_outbreaks_normalized.json by the vector's stable
    `record_id`. Falls back to the stored excerpt when the local JSON does
    not contain the record (e.g. a batch ingested elsewhere).
    """
    meta = match.get("metadata") or {}
    stable_id = str(meta.get("record_id") or "")
    record = (
        get_full_who_report(stable_id, normalized_file)
        if stable_id
        else None
    )

    return {
        "id": match.get("id") or f"who-{stable_id}",
        "score": float(match.get("score") or 0.0),
        "record_id": stable_id,
        "title": meta.get("title") or "",
        "publication_date": meta.get("publication_date") or "",
        "url": meta.get("url") or "",
        "text": _record_text(record) if record else str(meta.get("text") or ""),
        "hydrated": record is not None,
    }


def return_who_context(
    query: str,
    top_k: int = 15,
    min_score: float = 0.2,
    index: Any = None,
    model: Any = None,
    normalized_file: str = DEFAULT_NORMALIZED_FILE,
) -> str:
    """WHO counterpart of Aroha/Aroha/return_context.py.

    Same contract as return_context(): returns the assembled context
    string, or "query_error" when nothing matches -- so a future backend
    can call both without special-casing.

    Design notes:
      * Queries the `who_don` namespace. return_context() passes no
        namespace (default namespace = India IDSP corpus), so neither
        function can return the other's records.
      * Hydrates each hit's FULL report text from the normalized JSON,
        because Pinecone metadata stores only an excerpt (40 KB limit)
        while return_context() reads complete text from metadata.
      * No state/disease filter -- WHO reports are global; AROHA's India
        filters remain untouched.

    `index` and `model` can be injected for offline tests; otherwise they
    are created from the environment (needs PC_API_Key plus the pinecone
    and sentence-transformers packages).
    """
    if index is None:
        api_key = os.getenv("PC_API_Key")
        if not api_key:
            raise RuntimeError("PC_API_Key is not set.")

        from pinecone import Pinecone

        index = Pinecone(api_key=api_key).Index(INDEX_NAME)

    if model is None:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(EMBEDDING_MODEL)

    results = index.query(
        vector=model.encode(query).tolist(),
        top_k=top_k,
        include_metadata=True,
        namespace=PINECONE_NAMESPACE,
    )

    matches = [
        match
        for match in results.get("matches", [])
        if float(match.get("score") or 0.0) >= min_score
    ]

    if not matches:
        return "query_error"

    seen: set[str] = set()
    contexts: list[str] = []

    for match in matches:
        hit = hydrate_match(match, normalized_file)
        dedupe_id = hit["record_id"] or str(hit["id"])

        if dedupe_id in seen:
            continue
        seen.add(dedupe_id)

        contexts.append(
            f"Title: {hit['title']}\n"
            f"Publication Date: {hit['publication_date'] or 'Unknown'}\n"
            f"WHO DON ID: {hit['record_id']}\n"
            f"URL: {hit['url']}\n\n"
            f"{hit['text']}"
        )

    return "\n\n---\n\n".join(contexts)


def upsert_to_pinecone(
    documents: list[dict[str, Any]],
    enable: bool = False,
) -> None:
    """Upload WHO vectors only after explicit opt-in.

    Do not enable this until namespace retrieval, metadata limits,
    and integration behavior have been reviewed and tested.
    """

    if not enable:
        raise RuntimeError(
            "Pinecone ingestion is disabled. "
            "No records have been uploaded."
        )

    if not documents:
        log.info("No WHO documents to upload.")
        return

    # Check metadata BEFORE any network activity so an oversized document
    # can never reach Pinecone (40 KB limit).
    largest = validate_metadata(documents)
    log.info(
        "Metadata size check passed: largest %d of %d bytes",
        largest,
        METADATA_MAX_BYTES,
    )

    api_key = os.getenv("PC_API_Key")
    if not api_key:
        raise RuntimeError("PC_API_Key is not set.")

    # Import only when explicitly enabled.
    from pinecone import Pinecone
    from sentence_transformers import SentenceTransformer

    pc = Pinecone(api_key=api_key)

    existing_indexes = [
        item["name"] for item in pc.list_indexes()
    ]

    if INDEX_NAME not in existing_indexes:
        raise RuntimeError(
            f"Pinecone index {INDEX_NAME!r} does not exist."
        )

    index = pc.Index(INDEX_NAME)
    model = SentenceTransformer(EMBEDDING_MODEL)

    total = len(documents)
    pending: list[dict[str, Any]] = []
    uploaded = 0

    def _flush(items: list[dict[str, Any]]) -> int:
        # Batch-encode the FULL reports (the embedding input is the full
        # text); only the excerpt in each metadata dict reaches Pinecone.
        vectors = model.encode([item["text"] for item in items])

        batch = []
        for item, vector in zip(items, vectors):
            values = vector.tolist()
            if len(values) != EMBEDDING_DIM:
                raise ValueError(
                    f"Document {item['id']}: expected {EMBEDDING_DIM} "
                    f"dimensions; got {len(values)}."
                )
            batch.append(
                {
                    "id": item["id"],
                    "values": values,
                    "metadata": item["metadata"],
                }
            )

        index.upsert(vectors=batch, namespace=PINECONE_NAMESPACE)
        return len(batch)

    for position, doc in enumerate(documents, start=1):
        if not doc.get("id") or not doc.get("text"):
            raise ValueError(
                f"Document at position {position} is missing its ID or text."
            )

        pending.append(doc)

        if len(pending) >= BATCH_SIZE:
            uploaded += _flush(pending)
            log.info("Uploaded %d / %d WHO documents", uploaded, total)
            pending = []
            time.sleep(0.2)

    if pending:
        uploaded += _flush(pending)

    log.info(
        "Upload complete: %d documents; index=%s; namespace=%s",
        uploaded,
        INDEX_NAME,
        PINECONE_NAMESPACE,
    )
