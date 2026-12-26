#!/usr/bin/env python3
"""Standalone demo: latest WHO Disease Outbreak News records as one HTML page.

Reads who_outbreaks_normalized.json - the exact records ingested into
Pinecone (who_don) - and writes who_latest.html, a self-contained page
with no server, no API keys, and no AROHA files involved.

    python who_latest_demo.py                  # latest 15 records
    python who_latest_demo.py --latest 25      # different count
    python who_latest_demo.py --out page.html  # different output file
    python who_latest_demo.py --country India --out who_india.html
                                               # country view (title-matched reports)
    python who_latest_demo.py --country India --include-overview
                                               # + reports mentioning India in overview

Refresh the data first if needed:  python who_outbreaks.py
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE / "who_outbreaks_normalized.json"
DEFAULT_OUT = HERE / "who_latest.html"

CSS = """
:root { --red: #c8102e; --ink: #1c2430; --muted: #5b6675; --line: #e4e8ee; }
* { box-sizing: border-box; }
body { margin: 0; font-family: 'Segoe UI', Arial, sans-serif; color: var(--ink);
       background: #f5f7fa; }
header { background: var(--red); color: #fff; padding: 22px 28px; }
header h1 { margin: 0 0 4px; font-size: 22px; }
header .sub { font-size: 13px; opacity: .92; }
.toolbar { display: flex; gap: 12px; align-items: center; padding: 14px 28px;
           background: #fff; border-bottom: 1px solid var(--line); position: sticky;
           top: 0; z-index: 5; }
.toolbar input { flex: 1; max-width: 420px; padding: 9px 12px; font-size: 14px;
                 border: 1px solid #c9d1db; border-radius: 6px; }
.toolbar .count { font-size: 13px; color: var(--muted); }
main { padding: 20px 28px 40px; max-width: 980px; margin: 0 auto; }
.card { background: #fff; border: 1px solid var(--line); border-radius: 10px;
        padding: 16px 18px; margin-bottom: 14px; box-shadow: 0 1px 2px rgba(0,0,0,.04); }
.card .meta { display: flex; gap: 10px; align-items: center; font-size: 12px;
              color: var(--muted); margin-bottom: 6px; flex-wrap: wrap; }
.badge { background: #fdeaec; color: var(--red); font-weight: 600;
         padding: 2px 8px; border-radius: 999px; }
.card h2 { font-size: 16px; margin: 2px 0 8px; line-height: 1.35; }
.card h2 a { color: var(--ink); text-decoration: none; }
.card h2 a:hover { color: var(--red); text-decoration: underline; }
.card p { margin: 0; font-size: 13.5px; line-height: 1.5; color: #39424e; }
.card .more { display: inline-block; margin-top: 8px; font-size: 13px;
              font-weight: 600; color: var(--red); text-decoration: none; }
footer { padding: 18px 28px 30px; max-width: 980px; margin: 0 auto;
         font-size: 12px; color: var(--muted); line-height: 1.6; }
footer a { color: var(--muted); }
.empty { color: var(--muted); font-size: 14px; padding: 30px 0; }
.stats { background: #fff; border: 1px solid var(--line); border-radius: 10px;
         padding: 16px 18px; margin-bottom: 16px; box-shadow: 0 1px 2px rgba(0,0,0,.04); }
.stats h3 { margin: 0 0 8px; font-size: 15px; }
.stats .big { font-size: 14px; color: #39424e; margin: 0 0 10px; }
.stats .big strong { color: var(--red); }
.stats table { border-collapse: collapse; font-size: 13px; margin-bottom: 4px; }
.stats td, .stats th { padding: 4px 20px 4px 0; text-align: left; }
.stats th { color: var(--muted); font-weight: 600; border-bottom: 1px solid var(--line); }
.stats .note { margin: 8px 0 0; font-size: 12px; color: var(--muted); line-height: 1.5; }
@media print {
  * { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  body { background: #fff; }
  .toolbar { display: none; }
  .card, .stats { break-inside: avoid; page-break-inside: avoid; box-shadow: none; }
  main { padding: 16px 0 24px; }
  a { color: inherit; }
}
"""

JS = """
function filterCards() {
  var q = document.getElementById('q').value.toLowerCase();
  var cards = document.querySelectorAll('.card'), shown = 0;
  cards.forEach(function (c) {
    var hit = c.textContent.toLowerCase().indexOf(q) !== -1;
    c.style.display = hit ? '' : 'none';
    if (hit) shown++;
  });
  document.getElementById('count').textContent = shown + ' shown';
}
"""

TEMPLATE_CARD = """  <article class="card">
    <div class="meta">
      <span class="badge">{don}</span>
      <span>{date}</span>
      <span>WHO Disease Outbreak News</span>
    </div>
    <h2><a href="{url}" target="_blank" rel="noopener">{title}</a></h2>
    <p>{excerpt}</p>
    <a class="more" href="{url}" target="_blank" rel="noopener">Read on who.int &rarr;</a>
  </article>"""


def load_records(path: Path) -> list[dict]:
    if not path.is_file():
        sys.exit(f"ERROR: {path} not found - run 'python who_outbreaks.py' first.")
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("records", [])


def excerpt(text: str, limit: int = 320) -> str:
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text or "(no overview available)"
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut + " ..."


def latest_records(records: list[dict], count: int) -> list[dict]:
    ordered = sorted(
        records,
        key=lambda r: r.get("publication_datetime") or "",
        reverse=True,
    )
    return ordered[:count]


# Disease families for the country-view stats table. Keys are matched
# (lowercase, substring) against the report title; first match wins.
DISEASE_FAMILIES = [
    ("Nipah virus", ("nipah",)),
    ("Dengue", ("dengue",)),
    ("Meningococcal disease", ("meningococc",)),
    ("Avian influenza", ("avian influenza", "h5n1", "h9n2")),
    ("Zika virus", ("zika",)),
    ("Chandipura virus / AES", ("chandipura", "encephalitis syndrome")),
    ("Chikungunya", ("chikungunya",)),
    ("Cholera", ("cholera",)),
    ("Plague", ("plague",)),
    ("Leptospirosis", ("leptospirosis",)),
    ("Japanese encephalitis", ("japanese encephalitis",)),
    ("Buffalopox", ("buffalopox",)),
    ("Food-borne illness", ("food-borne",)),
    ("Mpox", ("mpox", "monkeypox")),
    ("COVID-19", ("covid",)),
    ("Hantavirus", ("hantavirus",)),
]


def family_of(title: str) -> str:
    low = (title or "").lower()
    for name, keys in DISEASE_FAMILIES:
        if any(k in low for k in keys):
            return name
    return "Other"


def archive_year(title: str) -> str | None:
    """Legacy archive titles start with the outbreak year: '1996 - Dengue in India'."""
    m = re.match(r"^(\d{4})\s*[-\u2013\u2014]\s*[A-Z]", title or "")
    return m.group(1) if m else None


def match_country(records: list[dict], country: str,
                  include_overview: bool = False) -> tuple[list[dict], int, int]:
    """Records whose title names the country, sorted newest first.

    Returns (chosen, title_match_count, overview_only_count).
    """
    pat = re.compile(r"\b" + re.escape(country) + r"\b", re.I)
    title_hits = [r for r in records if pat.search(r.get("title") or "")]
    hit_ids = {id(r) for r in title_hits}
    mention_only = [r for r in records
                    if id(r) not in hit_ids and pat.search(r.get("overview") or "")]
    chosen = title_hits + (mention_only if include_overview else [])
    chosen.sort(key=lambda r: r.get("publication_datetime") or "", reverse=True)
    return chosen, len(title_hits), len(mention_only)


def stats_html(chosen: list[dict], country: str, title_count: int,
               mention_only: int, include_overview: bool) -> str:
    counts = Counter(family_of(r.get("title") or "") for r in chosen)
    rows = "\n".join(
        f"      <tr><td>{html.escape(name)}</td><td>{n}</td></tr>"
        for name, n in counts.most_common()
    )
    newest = chosen[0]
    latest = (f"{newest.get('publication_date', '?')} "
              f"({newest.get('don_id') or 'archive item'})")
    if include_overview:
        note = (f"Title matches for '{country}' ({title_count}) plus {mention_only} "
                f"more reports that mention {country} in their overview text.")
    else:
        note = (f"Title-matched reports only. {mention_only} additional WHO reports "
                f"mention {country} in their overview text - re-render with "
                f"--include-overview to include them.")
    return f"""  <section class="stats">
    <h3>At a glance</h3>
    <p class="big"><strong>{len(chosen)}</strong> reports &middot; latest: <strong>{html.escape(str(latest))}</strong></p>
    <table>
      <tr><th>Disease family</th><th>Reports</th></tr>
{rows}
    </table>
    <p class="note">{html.escape(note)}</p>
  </section>"""


def build_page(records: list[dict], total: int, country: str | None = None,
               stats: str = "") -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    cards = []
    for rec in records:
        don = rec.get("don_id") or "no DON id"
        date = rec.get("publication_date") or "unknown date"
        title = rec.get("title") or "(untitled)"
        if archive_year(title) and not rec.get("don_id"):
            date = f"{archive_year(title)} report (archive: {date})"
        url = rec.get("url") or "https://www.who.int/emergencies/disease-outbreak-news"
        cards.append(
            TEMPLATE_CARD.format(
                don=html.escape(str(don)),
                date=html.escape(str(date)),
                title=html.escape(str(title)),
                url=html.escape(str(url), quote=True),
                excerpt=html.escape(excerpt(rec.get("overview") or "")),
            )
        )

    body = "\n".join(cards) if cards else '<p class="empty">No records found.</p>'

    if country:
        page_title = f"WHO Disease Outbreak News - {country}"
        h1 = f"WHO Disease Outbreak News &mdash; {html.escape(country)} ({len(records)})"
        sub = (f"AROHA prototype demo &middot; generated {now} &middot; "
               f"{len(records)} of {total:,} records (country view) &middot; "
               f"same records as Pinecone namespace who_don")
    else:
        page_title = "WHO Disease Outbreak News - Latest"
        h1 = f"WHO Disease Outbreak News &mdash; Latest {len(records)}"
        sub = (f"AROHA prototype demo &middot; generated {now} &middot; "
               f"from who_outbreaks_normalized.json (same records as Pinecone namespace who_don)")

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{page_title}</title>
<style>{CSS}</style>
</head>
<body>
<header>
  <h1>{h1}</h1>
  <div class="sub">{sub}</div>
</header>
<div class="toolbar">
  <input id="q" type="search" placeholder="Filter by disease, country, DON id..."
         oninput="filterCards()">
  <span class="count" id="count">{len(records)} shown</span>
</div>
<main>
{stats}
{body}
</main>"
<footer>
  <p><strong>Source:</strong> World Health Organization &mdash;
  <a href="https://www.who.int/emergencies/disease-outbreak-news" target="_blank" rel="noopener">Disease Outbreak News</a>.
  &copy; WHO {datetime.now(timezone.utc).year}, licensed under
  <a href="https://www.who.int/about/policies/publishing/copyright" target="_blank" rel="noopener">CC BY-NC-SA 3.0 IGO</a>
  (non-commercial reuse with attribution). Content is retrieved, not adapted; not endorsed by WHO.</p>
  <p>Standalone prototype demo &mdash; no AROHA application files were used or modified.
  Regenerate: <code>python who_latest_demo.py</code> (refresh data first with
  <code>python who_outbreaks.py</code>).</p>
</footer>
<script>{JS}</script>
</body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Render latest WHO DON records to HTML.")
    parser.add_argument("--latest", type=int, default=15, help="how many records (default 15)")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="output HTML path")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="normalized JSON path")
    parser.add_argument("--country", default=None,
                        help="country view: reports whose title names this country (e.g. India)")
    parser.add_argument("--include-overview", action="store_true",
                        help="with --country: also include reports mentioning the country in the overview")
    args = parser.parse_args()

    records = load_records(Path(args.input))

    if args.country:
        chosen, title_count, mention_only = match_country(
            records, args.country, args.include_overview)
        stats = stats_html(chosen, args.country, title_count, mention_only,
                           args.include_overview) if chosen else ""
        page = build_page(chosen, len(records), country=args.country, stats=stats)
        overview_note = (f" + {mention_only} overview-only" if args.include_overview
                         else f", {mention_only} overview-only excluded")
        scope = f" [{args.country}: {title_count} title matches{overview_note}]"
    else:
        chosen = latest_records(records, args.latest)
        page = build_page(chosen, len(records))
        scope = ""

    out = Path(args.out)
    out.write_text(page, encoding="utf-8")

    newest = chosen[0] if chosen else {}
    print(f"Wrote {out} ({len(chosen)} records of {len(records)} total){scope}")
    print(f"Newest: {newest.get('publication_date', '?')} | "
          f"{newest.get('don_id', '?')} | {(newest.get('title') or '')[:70]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
