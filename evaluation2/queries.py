"""Search queries for the retrieval-strategy benchmark, written by LLM agents from each book's own pages.

The writer sees only pages of the book's body text (never the summary, subjects, class, table of contents,
introduction or conclusion), so no strategy is favored by having embedded what the queries were written from.
Four kinds: summary (the whole book), topic (one or two pages), facts (one page, away from the 6 passages the
sections strategy embeds) and connection (two random books from the same LCC subclass). Titles and author names
are not allowed.

Run: python -m evaluation2.queries build     (writes cache/packets/{single,pair}_XX.json and WRITER.md)
     (agents read a packet and write cache/packets/answers_{single,pair}_XX.json)
     python -m evaluation2.queries collect   (checks the answers and writes evaluation2/queries.jsonl)
"""
import hashlib
import json
import re
import sys
from pathlib import Path

from evaluation2.embed import CACHE, english_books, book_text

DIR = CACHE / "packets"
OUT = Path(__file__).resolve().parent / "queries.jsonl"
SINGLES, PAIRS, PER_PACKET = 100, 100, 10
PAIR_PAGES, PAIRS_PER_PACKET = 3, 25  # kept small: query writing is the expensive step
PAGE = 2000  # characters per page
MIN_CHARS = 40_000  # shorter books can't fill 10 pages

WRITER = """# Writing search queries for a library search benchmark

You get a packet of books from Project Gutenberg (nonfiction, English). For each, you see its title and author
and some numbered pages of its text. Write search queries that a real person might type into a library's
search box when looking for a book like this, without knowing it exists.

Rules for every query:
- Never use the title, the author's name, or a distinctive phrase from the title.
- Write like a searcher, not like a catalog: plain words, usually 5 to 15 words, no quotation marks.
- Describe what the book is about or contains; don't say "a book that ...".
- Use only the pages you were given.

## Single books (`single_XX.json`)

For each book write three queries:
- `summary`: what the whole book is about, as someone would describe the kind of book they want. Base it on
  all the pages together.
- `topic`: one specific topic, argument or theme treated in one or two pages (give their numbers in `pages`),
  narrower than the summary.
- `facts`: a concrete name, event, place, scene or fact from one page (give its number in `page`), something a
  person remembers and searches for. Copy the sentence it comes from, word for word, into `evidence`.

Answer with a JSON list, one object per book:
{"book": 123, "summary": {"query": "..."}, "topic": {"query": "...", "pages": [4, 5]},
 "facts": {"query": "...", "page": 7, "evidence": "..."}}

## Pairs (`pair_XX.json`)

Each item is two random books from the same Library of Congress subclass, with three pages of each. Write one
`connection` query: something specific a person might search for that both books genuinely answer. It must be
narrower than the subject area they share ("British history", "zoology" are too broad), so that it picks these
two out from other books on the same subject. Explain the link in `why` in one sentence, naming the pages that
support it. If the two books have no specific connection, leave `query` empty rather than forcing one.

Work straight from the packet: don't write scripts or helper files.

Answer with a JSON list, one object per pair:
{"pair": [123, 456], "connection": {"query": "...", "why": "..."}}
"""


def order(gid: int) -> str:
    """A fixed random order of the books, different from the one that picked the dataset."""
    return hashlib.sha256(f"evaluation2-{gid}".encode()).hexdigest()


def pages(text: str, n: int) -> list[str]:
    """n pages spread evenly from 10% to 95% of the text (front and back matter skipped)."""
    lo, hi = int(len(text) * 0.10), int(len(text) * 0.95) - PAGE
    return [text[lo + (hi - lo) * k // max(n - 1, 1):][:PAGE] for k in range(n)]


def authors(book: dict) -> str:
    return "; ".join(c["name"] for c in book.get("contributors") or [] if c.get("role") == "Author") or "unknown"


def build() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    def entry(b, text, n):
        return {"book": b["gutenberg_id"], "title": b["title"], "author": authors(b),
                "pages": {str(i + 1): p for i, p in enumerate(pages(text, n))}}

    # The first SINGLES books with enough text get single-book queries; after them, each book waits for the next
    # one in its LCC subclass ("QL", "DA", ...), and the two become a pair. Random pairs across the whole
    # collection almost never share a real topic (13 queries from 100 such pairs).
    singles, pairs, waiting = [], [], {}
    for b in sorted(english_books(), key=lambda b: order(b["gutenberg_id"])):
        cls = (b.get("locc") or [""])[0]
        if len(singles) == SINGLES and not cls:
            continue
        text = book_text(b["gutenberg_id"])
        if not text or len(text) < MIN_CHARS:
            continue
        if len(singles) < SINGLES:
            singles.append(entry(b, text, 10))
        elif cls in waiting:
            pairs.append({"pair": [waiting.pop(cls), entry(b, text, PAIR_PAGES)], "lcc": cls})
        else:
            waiting[cls] = entry(b, text, PAIR_PAGES)
        print(f"\r{len(singles)} books, {len(pairs)} pairs", end="", file=sys.stderr)
        if len(pairs) == PAIRS:
            break
    print(file=sys.stderr)
    for name, rows, size in (("single", singles, PER_PACKET), ("pair", pairs, PAIRS_PER_PACKET)):
        for k in range(0, len(rows), size):
            (DIR / f"{name}_{k // size:02d}.json").write_text(
                json.dumps(rows[k:k + size], ensure_ascii=False, indent=1), encoding="utf-8")
    (DIR / "WRITER.md").write_text(WRITER, encoding="utf-8")
    print(f"{len(singles)} books, {len(pairs)} pairs in {DIR}")


def words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def leaks_name(query: str, book: dict) -> bool:
    """Whether the query has an author's surname or the main title (before any colon or semicolon) in it."""
    q = " ".join(words(query))
    surnames = [c["name"].split(",")[0] for c in book.get("contributors") or [] if c.get("role") == "Author"]
    title = " ".join(words(re.split(r"[:;]", book["title"])[0]))
    return any(len(s) > 3 and re.search(rf"\b{re.escape(s.lower())}\b", q) for s in surnames) or \
        (len(title.split()) >= 2 and title in q)


def in_sections(evidence: str, book: dict) -> bool:
    """Whether most of the evidence sentence is also in a field the sections strategy embeds."""
    fields = " ".join([book.get("introduction") or "", book.get("conclusion") or "", book.get("description") or "",
                       " ".join(book.get("table_of_contents") or []), " ".join(book.get("index_terms") or []),
                       *(book.get("passages") or [])])
    have = set(zip(*[words(fields)[i:] for i in range(4)]))
    grams = list(zip(*[words(evidence)[i:] for i in range(4)]))
    return bool(grams) and sum(g in have for g in grams) / len(grams) > 0.5


def collect() -> None:
    books = {b["gutenberg_id"]: b for b in english_books()}
    out, dropped = [], {"names title or author": 0, "fact is in an embedded section": 0, "no connection": 0}
    for f in sorted(DIR.glob("answers_single_*.json")):
        for a in json.loads(f.read_text(encoding="utf-8")):
            book = books[int(a["book"])]
            for kind in ("summary", "topic", "facts"):
                q = (a.get(kind) or {}).get("query", "").strip()
                if leaks_name(q, book):
                    dropped["names title or author"] += 1
                elif kind == "facts" and in_sections(a[kind].get("evidence", ""), book):
                    dropped["fact is in an embedded section"] += 1
                elif q:
                    out.append({"query_id": f"{kind}_{book['gutenberg_id']}", "query_type": kind, "query": q,
                                "expected_gutenberg_ids": [book["gutenberg_id"]]})
    for f in sorted(DIR.glob("answers_pair_*.json")):
        for a in json.loads(f.read_text(encoding="utf-8")):
            ids = [int(g) for g in a["pair"]]
            q = (a.get("connection") or {}).get("query", "").strip()
            if not q:
                dropped["no connection"] += 1
            elif any(leaks_name(q, books[g]) for g in ids):
                dropped["names title or author"] += 1
            else:
                out.append({"query_id": f"connection_{ids[0]}_{ids[1]}", "query_type": "connection", "query": q,
                            "expected_gutenberg_ids": ids})
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    counts = {t: sum(r["query_type"] == t for r in out) for t in ("summary", "topic", "facts", "connection")}
    print(f"{len(out)} queries {counts}; dropped {dropped}")


if __name__ == "__main__":
    {"build": build, "collect": collect}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
