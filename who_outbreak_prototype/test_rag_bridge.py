"""Offline tests for rag_bridge's 40 KB metadata policy and retrieval.

Run:  python test_rag_bridge.py
No Pinecone account, API key, or network access required -- the query
index and embedding model are injected fakes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import rag_bridge as rb  # noqa: E402

PASSED = 0


def check(condition: bool, label: str) -> None:
    global PASSED
    if not condition:
        raise AssertionError(label)
    PASSED += 1
    print(f"  ok - {label}")


class _FakeEmbedding:
    def tolist(self) -> list[float]:
        return [0.0] * rb.EMBEDDING_DIM


class _FakeModel:
    def encode(self, _query: str) -> _FakeEmbedding:
        return _FakeEmbedding()


class _FakeIndex:
    """Captures query kwargs so tests can assert namespace isolation."""

    def __init__(self, matches: list[dict]) -> None:
        self._matches = matches
        self.calls: list[dict] = []

    def query(self, **kwargs):
        self.calls.append(kwargs)
        return {"matches": self._matches}


def main() -> int:
    raw = json.loads(
        (HERE / "who_outbreaks_normalized.json").read_text(encoding="utf-8")
    )
    records = raw["records"]
    print(f"[1] building documents for {len(records)} records")

    docs = rb.build_rag_documents(records)
    check(len(docs) == len(records), "one document per record")

    ids = [d["id"] for d in docs]
    check(len(set(ids)) == len(ids), "vector IDs are unique")

    sizes = sorted(rb.metadata_size_bytes(d["metadata"]) for d in docs)
    print(
        f"  metadata bytes: min={sizes[0]} "
        f"median={sizes[len(sizes) // 2]} max={sizes[-1]} "
        f"(limit {rb.METADATA_MAX_BYTES})"
    )
    check(sizes[-1] <= rb.METADATA_MAX_BYTES, "all metadata under 40 KB")

    largest = max(docs, key=lambda d: rb.metadata_size_bytes(d["metadata"]))
    print(f"  largest metadata doc: {largest['id']}")

    print("[2] full report preserved as embedding input")
    big = next(d for d in docs if d["id"] == "who-don:2024-DON522")
    check(
        len(big["text"].encode("utf-8")) > 40 * 1024,
        "2024-DON522 full text exceeds 40 KB as embedding input",
    )
    check(
        len(big["metadata"]["text"]) <= rb.EXCERPT_MAX_CHARS,
        "metadata excerpt capped at EXCERPT_MAX_CHARS",
    )
    check(
        big["metadata"]["text_chars"] == len(big["text"]),
        "text_chars records the full length",
    )
    over35 = [
        d for d in docs if len(d["text"].encode("utf-8")) > 35_000
    ]
    print(f"  reports with full text >35 KB: {len(over35)}")
    check(
        len(over35) == 5,
        "five reports exceed 35 KB (matches pre-upload review)",
    )

    print("[3] the guard catches the old full-text-in-metadata pattern")
    legacy = {
        "id": "who-toobig",
        "text": big["text"],
        "metadata": dict(big["metadata"], text=big["text"]),
    }
    check(
        rb.metadata_size_bytes(legacy["metadata"]) > rb.METADATA_MAX_BYTES,
        "full-text metadata would exceed 40 KB",
    )
    try:
        rb.validate_metadata([legacy])
    except ValueError as exc:
        check("40" in str(exc), "validate_metadata rejects it clearly")
    else:
        raise AssertionError("validate_metadata did not raise")

    print("[4] stable-ID retrieval of the complete report")
    rec = rb.get_full_who_report("don:2024-DON522")
    check(
        rec is not None and len(rb._record_text(rec)) == len(big["text"]),
        "full report retrievable by dedupe key",
    )
    check(
        rb.get_full_who_report("who-don:2024-DON522") is rec,
        "full report retrievable by vector ID",
    )
    guid = next(r["record_id"] for r in records if r.get("record_id"))
    check(
        rb.get_full_who_report(guid) is not None,
        "full report retrievable by WHO GUID",
    )
    check(
        rb.get_full_who_report("don:does-not-exist") is None,
        "unknown ID returns None",
    )

    print("[5] hydration of a Pinecone match")
    fake_match = {
        "id": "who-don:2024-DON522",
        "score": 0.87,
        "metadata": big["metadata"],
    }
    hit = rb.hydrate_match(fake_match)
    check(
        hit["hydrated"]
        and len(hit["text"].encode("utf-8")) > 40 * 1024,
        "hydrate_match returns the FULL report",
    )
    orphan = {
        "id": "who-don:9999-XX",
        "score": 0.5,
        "metadata": {
            "record_id": "don:9999-XX",
            "text": "excerpt only",
            "title": "x",
        },
    }
    hit2 = rb.hydrate_match(orphan)
    check(
        not hit2["hydrated"] and hit2["text"] == "excerpt only",
        "unknown record falls back to the stored excerpt",
    )

    print("[6] namespace-scoped retrieval with injected fakes")
    low = next(d for d in docs if d["id"] != big["id"])
    fake = _FakeIndex(
        [
            {"id": big["id"], "score": 0.9, "metadata": big["metadata"]},
            # duplicate of the same report
            {"id": big["id"], "score": 0.88, "metadata": big["metadata"]},
            # below the return_context.py score threshold
            {
                "id": low["id"],
                "score": 0.05,
                "metadata": low["metadata"],
            },
        ]
    )
    ctx = rb.return_who_context(
        "cholera outbreak", index=fake, model=_FakeModel()
    )
    check(
        fake.calls[0]["namespace"] == rb.PINECONE_NAMESPACE == "who_don",
        "queries the who_don namespace",
    )
    check(
        ctx != "query_error"
        and len(ctx.encode("utf-8")) > 40 * 1024,
        "context carries the FULL report text, not the excerpt",
    )
    check(
        ctx.count("\n\n---\n\n") == 0,
        "duplicate matches collapse into one context",
    )
    check(
        low["metadata"]["title"] not in ctx,
        "below-threshold match excluded",
    )
    empty = rb.return_who_context(
        "anything", index=_FakeIndex([]), model=_FakeModel()
    )
    check(
        empty == "query_error",
        "no matches -> 'query_error' like return_context.py",
    )

    print("[7] safety gates")
    try:
        rb.upsert_to_pinecone([], enable=False)
    except RuntimeError as exc:
        check(
            "disabled" in str(exc).lower(),
            "upsert stays gated behind enable=True",
        )
    else:
        raise AssertionError("enable gate did not raise")

    try:
        rb.upsert_to_pinecone([legacy], enable=True)
    except ValueError as exc:
        check(
            "metadata limit" in str(exc),
            "oversized doc rejected before any network or key access",
        )
    else:
        raise AssertionError("oversized upsert was not rejected")

    print("[8] India IDSP isolation assumption")
    rc_path = next(
        p for p in (
            HERE.parent / "Aroha" / "return_context.py",
            HERE.parent / "Aroha" / "Aroha" / "return_context.py",
        )
        if p.is_file()
    )
    rc_src = rc_path.read_text(encoding="utf-8", errors="replace")
    check(
        "namespace" not in rc_src,
        "return_context.py queries the default namespace only",
    )

    print("[9] junk non-ASCII DonId (real WHO record) handled safely")
    check(
        all(d["id"].isascii() and not any(c.isspace() for c in d["id"])
            for d in docs),
        "all vector IDs are ASCII and whitespace-free (Pinecone-safe)",
    )
    junk_rec = next(r for r in records if not r["dedupe_key"].isascii())
    junk_doc = rb.build_rag_document(junk_rec)
    check(
        junk_doc["id"].isascii() and " " not in junk_doc["id"],
        "sanitized ID is ASCII and space-free",
    )
    check(
        junk_doc["metadata"]["record_id"] == junk_rec["dedupe_key"],
        "metadata keeps the original dedupe key for hydration",
    )
    jhit = rb.hydrate_match(
        {"id": junk_doc["id"], "score": 0.9, "metadata": junk_doc["metadata"]}
    )
    check(
        jhit["hydrated"],
        "junk-key record still hydrates to its full report",
    )

    print(f"\nAll {PASSED} checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
