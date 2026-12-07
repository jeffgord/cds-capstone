"""Writes our own summary for every book, to compare with Gutenberg's auto-generated one.

The model gets what Gutenberg's generator had (title and author) plus the book's own words (ToC, intro,
conclusion, passages), never Gutenberg's summary. Length (150 to 200 words) and language (English for
every book) match Gutenberg's, so the comparison is about content: theirs mostly describes the opening
of the book, ours draws on excerpts from the whole book. DeepSeek V3.2
writes them, so the Claude judge isn't rating its own model family's text.

Run: python -m metadata.summaries [--limit N]   (~3,500 calls, about $1; cached)
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

from metadata.data import CACHE, Books
from metadata.llm import call, excerpt

MODEL = "deepseek/deepseek-v3.2"
OUT = CACHE / "summaries" / MODEL.replace("/", "_")
PROMPT = """You are a library cataloger writing the summary note of a catalog record. From the title, author
and excerpts of a book below, write a summary of the whole book in English, 150 to 200 words: what it is
about, its scope, what kind of book it is, and the main people, places, events and periods it covers.
Use only what the title and excerpts support. Answer with the summary only.

Title: {title}
Author: {author}

Book excerpts:

{text}"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    key = os.environ["OPENROUTER_API_KEY"]
    books = Books()
    OUT.mkdir(parents=True, exist_ok=True)

    def one(i):
        path = OUT / f"{books.ids[i]}.json"
        if path.exists():
            return 0.0
        r = books.records[i]
        authors = "; ".join(c["name"] for c in r.get("contributors") or [] if c.get("role") == "Author") or "unknown"
        msg = PROMPT.format(title=r.get("title"), author=authors, text=excerpt(r))
        res = call(MODEL, [{"role": "user", "content": msg}], key)
        text = (res["choices"][0]["message"].get("content") or "").strip()
        path.write_text(json.dumps({"summary": text, "usage": res.get("usage")}, ensure_ascii=False))
        return float((res.get("usage") or {}).get("cost") or 0)

    with ThreadPoolExecutor(32) as pool:
        cost = sum(pool.map(one, range(len(books.ids))[: args.limit]))
    print(f"${cost:.3f} this run")


if __name__ == "__main__":
    main()
