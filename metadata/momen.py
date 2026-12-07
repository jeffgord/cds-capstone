"""Replicates the best year method of Momen, Schaaf and Mehler (Findings of ACL 2025) on our books.

Their setup, kept as published: the model gets title, author, the book's first 5,000 and last 5,000
tokens, and their prompt (Appendix C.2); the answer is the oldest 4-digit year in the reply. Their gold,
Gutenberg's "Original Publication" line, is ours here too (587 of our books, released 2022+).

Differences: gemma-2-9b is no longer served, so we run gemma-3-12b (the same family, next generation)
and Claude Haiku 5.5. Tokens are approximated as 4 characters (1 character for Chinese).

Run: python -m metadata.momen MODEL [--edition]   (first run downloads the texts, ~15 min; cached)
--edition asks for the year of the edition given instead of the original publishing year; --json asks
for one year as JSON instead of taking the oldest year in a free reply.
--undated runs the edition + JSON question on the books with no year anywhere in their record (no answer
key), showing only the first 5,000 tokens (title page and front matter): how many can an LLM date from the
printed pages when our title-page rule found nothing?
"""
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

from metadata.data import CACHE, ROOT, Books

sys.path.insert(0, str(ROOT / "ingestion"))  # ingest.py imports its sibling by bare name
from download_full_texts import download_text  # noqa: E402
from ingest import strip_boilerplate  # noqa: E402

from metadata.llm import call, parse  # noqa: E402
from metadata.score import original_years  # noqa: E402

TEXTS = CACHE / "firstlast.json"  # only the first and last pages are kept, not whole books
FRONT = CACHE / "front_pages.json"  # first pages of the undated books
PROMPT = ("You are a great accurate AI assistant that can figure out the original publishing year of any book, "
          "you will get the title and author(s) of the book, and extracted text of the book, and based on this "
          "information only, you should figure out the year of publishing this book. If you don't know the answer, "
          "please respond with 'no answer'. What is the original date of publishing the Book: {title} by {author}? "
          "Extracted Book Content: {content}")
# The same task asked about the edition we hold (what catalogs and our gold record), not the work's first appearance
EDITION_PROMPT = PROMPT.replace("the original publishing year of any book", "the publishing year of the edition of a book you are given") \
    .replace("the year of publishing this book", "the year this edition of the book was published") \
    .replace("What is the original date of publishing the Book", "In what year was this edition of the Book published")
# Same, with a fixed answer format: one year in JSON, so no rule has to pick among years the reply mentions
JSON_SUFFIX = ' Answer with JSON only, nothing else: {{"year": 1890}}, or {{"year": null}} if you don\'t know.'
TOKENS = 5000


def first_last(text: str, lang: str) -> str:
    n = TOKENS * (1 if lang == "zh" else 4)
    return text if len(text) <= 2 * n else text[:n] + "\n...\n" + text[-n:]


def front(text: str, lang: str) -> str:
    return text[:TOKENS * (1 if lang == "zh" else 4)]


def fetch_texts(books: Books, rows: list[int], cut=first_last, cache=TEXTS) -> dict[str, str]:
    """First (and last) pages of each book, from the Gutenberg mirror (cached)."""
    got = json.loads(cache.read_text()) if cache.exists() else {}
    for n, i in enumerate(rows):
        gid = str(books.ids[i])
        if gid in got:
            continue
        raw = download_text(int(gid))
        body = strip_boilerplate(raw) if raw else None
        got[gid] = cut(body or raw or "", books.lang[i])
        if n % 25 == 0:
            cache.write_text(json.dumps(got, ensure_ascii=False))
            print(n, len(rows), flush=True)
    cache.write_text(json.dumps(got, ensure_ascii=False))
    return got


def oldest_year(reply: str) -> int | None:
    years = [int(y) for y in re.findall(r"\b(\d{4})\b", reply or "")]
    return min(years) if years else None


def main(model: str, edition: bool = False, as_json: bool = False, undated: bool = False) -> None:
    books = Books()
    if undated:
        rows = [i for i, r in enumerate(books.records) if r.get("published_year_source") is None]
        texts = fetch_texts(books, rows, front, FRONT)
        out = CACHE / "undated-front-pages" / model.replace("/", "_")
    else:
        rows = [i for i, y in enumerate(original_years(books)) if y != -9999]
        texts = fetch_texts(books, rows)
        out = CACHE / (("momen-edition" if edition else "momen") + ("-json" if as_json else "")) / model.replace("/", "_")
    out.mkdir(parents=True, exist_ok=True)
    key = os.environ["OPENROUTER_API_KEY"]

    def one(i):
        path = out / f"{books.ids[i]}.json"
        if path.exists():
            return
        r = books.records[i]
        authors = [c["name"] for c in r.get("contributors") or [] if c.get("role") == "Author"]
        msg = ((EDITION_PROMPT if edition else PROMPT) + (JSON_SUFFIX if as_json else "")).format(title=r.get("title"), author="; ".join(authors) or "unknown", content=texts[str(books.ids[i])])
        res = call(model, [{"role": "user", "content": msg}], key)
        reply = res["choices"][0]["message"].get("content") or ""
        year = (parse(reply) or {}).get("year") if as_json else oldest_year(reply)
        year = int(year) if isinstance(year, (int, float)) or (isinstance(year, str) and year.lstrip("-").isdigit()) else None
        path.write_text(json.dumps({"year": year, "raw": reply, "usage": res.get("usage")}))

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, rows))
    print(len(rows), "books done")


if __name__ == "__main__":
    undated = "--undated" in sys.argv  # always the edition question with a JSON answer
    main(sys.argv[1], edition=undated or "--edition" in sys.argv, as_json=undated or "--json" in sys.argv, undated=undated)
