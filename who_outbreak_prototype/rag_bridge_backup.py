"""Future RAG / Pinecone integration bridge — DESIGN ONLY, NOT EXECUTED.

This module shows how WHO DON records would plug into AROHA's existing
RAG pipeline (Aroha/Aroha/ingest.py + return_context.py) at a later date.

Deliberate safety properties:
  * No Pinecone / sentence-transformers import at module load time.
  * No ingestion happens unless upsert_to_pinecone(..., enable=True) is
    called explicitly — the prototype CLI NEVER calls it, so running
    who_outbreaks.py cannot write to Pinecone.
  * Reuses AROHA's EXISTING configuration (same .env conventions, same
    variable name PC_API_Key, same index 'aroha-db', same embedding model
    all-MiniLM-L6-v2 / 384 dims as Aroha/Aroha/ingest.py).
    Keys are read from the environment only — never logged, never printed.

Integration notes / open design decisions (see README.md):
  * AROHA's current index schema is India-IDSP-specific (state, district,
    disease metadata filters in return_context.py). WHO DON records are
    global, so they should go into a SEPARATE Pinecone namespace
    (e.g. 'who_don') to avoid polluting IDSP results — or into a
    dedicated index — before return_context.py filters are extended.
  * Vector dimension must stay 384 to reuse the existing index/model.
"""

from __future__ import annotations

import logging
import os
import time

from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger(__name__)

# Matches Aroha/Aroha/ingest.py exactly.
INDEX_NAME = "aroha-db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
BATCH_SIZE = 100
# Namespace keeps WHO records isolated from the India IDSP corpus.
PINECONE_NAMESPACE = "who_don"


def build_rag_document(rec: dict) -> dict:
    """Convert ONE normalized WHO DON record into an AROHA-style document.

    Mirrors the document template in Aroha/Aroha/ingest.py so the same
    prompt/context assembly style can be reused downstream.
    """
    text = (
        f"Source: WHO Disease Outbreak News\n"
        f"Title: {rec.get('title', '')}\n"
        f"Publication Date: {rec.get('publication_date') or 'Unknown'}\n"
        f"Overview:\n{rec.get('overview', '')}\n"
        f"Epidemiology:\n{rec.get('epidemiology', '')}\n"
        f"Assessment:\n{rec.get('assessment', '')}\n"
        f"Response:\n{rec.get('response', '')}\n"
        f"Advice:\n{rec.get('advice', '')}\n"
        f"URL: {rec.get('url') or ''}"
    )
    return {
        # Prefixed ID prevents collisions with ingest.py's numeric IDs.
        "id": f"who-{rec.get('dedupe_key', rec.get('record_id', 'unknown'))}",
        "text": text,
        "metadata": {
            "source": "who_don",
            "don_id": rec.get("don_id") or "",
            "title": rec.get("title") or "",
            "publication_date": rec.get("publication_date") or "",
            "last_modified": rec.get("last_modified") or "",
            "url": rec.get("url") or "",
            # NOTE: no 'state'/'district' keys — WHO records are global.
            # return_context.py's state/disease filters will simply never
            # match these records unless explicitly extended later.
        },
    }


def build_rag_documents(normalized_records: list[dict]) -> list[dict]:
    """Pure function: normalized WHO records -> AROHA-style text documents.

    Safe to call anywhere — performs no network I/O and no ingestion.
    """
    return [build_rag_document(r) for r in normalized_records]


def upsert_to_pinecone(documents: list[dict], enable: bool = False) -> None:
    """FUTURE STEP — intentionally gated. Never called by who_outbreaks.py.

    Raises unless enable=True is passed explicitly. Requires AROHA's
    existing PC_API_Key env var (same name as Aroha/Aroha/ingest.py).
    """
    if not enable:
        raise RuntimeError(
            "Ingestion is disabled. This prototype does not write to Pinecone. "
            "Pass enable=True explicitly after reviewing README.md licensing notes."
        )

    api_key = os.getenv("PC_API_Key")  # existing AROHA env var name
    if not api_key:
        raise RuntimeError("PC_API_Key not set — configure AROHA's .env first.")

    # Lazy imports: only executed on explicit opt-in.
    from pinecone import Pinecone  # type: ignore[import-not-found]
    from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

    pc = Pinecone(api_key=api_key)
    if INDEX_NAME not in [i["name"] for i in pc.list_indexes()]:
        raise RuntimeError(f"Index {INDEX_NAME!r} does not exist — create it via ingest.py first.")
    index = pc.Index(INDEX_NAME)
    model = SentenceTransformer(EMBEDDING_MODEL)

    batch: list[dict] = []
    total = len(documents)
    for i, doc in enumerate(documents, 1):
        batch.append({
            "id": doc["id"],
            "values": model.encode(doc["text"]).tolist(),
            "metadata": doc["metadata"],
        })
        if len(batch) >= BATCH_SIZE:
            index.upsert(vectors=batch, namespace=PINECONE_NAMESPACE)
            log.info("Uploaded %d / %d", i, total)
            batch = []
            time.sleep(0.2)
    if batch:
        index.upsert(vectors=batch, namespace=PINECONE_NAMESPACE)
    log.info("Upload complete: %d documents -> index=%s namespace=%s", total, INDEX_NAME, PINECONE_NAMESPACE)
