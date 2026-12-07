"""Packets for writing search queries by hand-off to Claude Opus agents, and collecting what they write.

A query set for the search benchmark should sound like a person looking for a book on a subject, without
leaning toward any catalog card we compare. So the writer sees what stays the same on every card (title,
author, the book's own words) and none of what we swap between real, removed and filled (class, subject
headings, summary). Per book: title and author (not to be used in queries), the ToC, intro and conclusion
the dataset extracted, and 10 pages spread evenly through the full text (from data/raw/full-texts/).

Run: python -m metadata.query_packets build     (writes cache/query_writing/packet_XX.json, 10 books each)
     python -m metadata.query_packets collect   (reads answers_XX.json, writes cache/queries_opus.jsonl)
"""
import json
import re
import sys

from metadata.data import CACHE, ROOT, Books

sys.path.insert(0, str(ROOT / "ingestion"))  # ingest.py imports its sibling by bare name
from download_full_texts import FULL_TEXTS  # noqa: E402
from ingest import strip_boilerplate  # noqa: E402

DIR = CACHE / "query_writing"
OUT = CACHE / "queries_opus.jsonl"
PER_PACKET = 10
PAGE = 2000  # characters per page
CAPS = {"table_of_contents": 5000, "introduction": 6000, "conclusion": 3000}
KINDS = {"whole_1": "thematic", "whole_2": "thematic", "topic": "specific"}


def pages(text: str, n: int = 10) -> list[str]:
    """n pages spread evenly from 10% to 95% of the text (front and back matter skipped)."""
    lo, hi = int(len(text) * 0.10), max(int(len(text) * 0.95) - PAGE, int(len(text) * 0.10))
    starts = [lo + (hi - lo) * k // max(n - 1, 1) for k in range(n)]
    return [text[s:s + PAGE] for s in starts]


def packet(record: dict) -> dict:
    """What the query writer sees for one book: nothing we compare between catalog cards."""
    gid = record["gutenberg_id"]
    raw = (FULL_TEXTS / f"{gid}.txt").read_text(encoding="utf-8")
    authors = "; ".join(c["name"] for c in record.get("contributors") or [] if c.get("role") == "Author")
    parts = {k: str(record.get(k) or "")[:cap] for k, cap in CAPS.items()}
    return {"book": gid, "title": record.get("title"), "author": authors or "unknown", "language": record.get("language"),
            **{k: v for k, v in parts.items() if v.strip()}, "pages": pages(strip_boilerplate(raw) or raw)}


def build() -> None:
    books = Books()
    DIR.mkdir(exist_ok=True)
    rows = [packet(books.records[i]) for i in books.sample if (FULL_TEXTS / f"{books.ids[i]}.txt").exists()]
    for b in range(0, len(rows), PER_PACKET):
        (DIR / f"packet_{b // PER_PACKET:02d}.json").write_text(json.dumps(rows[b:b + PER_PACKET], ensure_ascii=False, indent=1))
    print(len(rows), "books,", -(-len(rows) // PER_PACKET), "packets")


def names_author(query: str, record: dict) -> bool:
    """Whether the query contains an author's surname (longer than 3 letters, as a whole word)."""
    names = [c["name"] for c in record.get("contributors") or [] if c.get("role") == "Author" and c.get("name")]
    surnames = [n.split(",")[0].strip() for n in names]
    return any(len(s) > 3 and re.search(rf"\b{re.escape(s)}\b", query, re.I) for s in surnames)


def collect() -> None:
    """All answers into one query file (one right book each), dropping queries that name the author."""
    books = Books()
    row = {int(g): i for i, g in enumerate(books.ids)}
    out, dropped = [], 0
    for f in sorted(DIR.glob("answers_*.json")):
        for a in json.loads(f.read_text()):
            rec = books.records[row[int(a["book"])]]
            for kind, qtype in KINDS.items():
                q = (a.get(kind) or {}).get("query", "").strip()
                if not q:
                    continue
                if names_author(q, rec):
                    dropped += 1
                    continue
                out.append({"query_id": f"o_{a['book']}_{kind}", "query": q, "query_type": qtype,
                            "source_part": (a.get(kind) or {}).get("from", ""),
                            "expected_gutenberg_ids": [int(a["book"])], "language": rec.get("language")})
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(len(out), "queries,", dropped, "dropped for naming the author")


if __name__ == "__main__":
    {"build": build, "collect": collect}[sys.argv[1]]()
