"""Fetches the "Original Publication" line from gutenberg.org for books released in 2022 or later.

Gutenberg added this field to book pages in 2022, so only newer releases have it. It's written by the
volunteers from the source edition ("New York: Charles Scribner's Sons, 1892."), so it is a year gold
that doesn't depend on our own title-page extractor. One request per second, as gutenberg.org asks.

Run: python -m metadata.original_publication   (~11 min for ~630 books; cached, safe to rerun)
"""
import html
import json
import re
import time

import requests

from metadata.data import CACHE, Books

OUT = CACHE / "original_publication.json"
PAGE = "https://www.gutenberg.org/ebooks/{}"


def fetch(gid: int) -> str | None:
    r = requests.get(PAGE.format(gid), headers={"User-Agent": "cds-capstone research"}, timeout=30)
    m = re.search(r"<th>Original Publication</th>\s*<td>(.*?)</td>", r.text, re.S)
    return html.unescape(m.group(1)).strip() if m else None


def main() -> None:
    books = Books()
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    todo = [int(g) for g, r in zip(books.ids, books.records) if (r.get("issued") or "")[:4] >= "2022"
            and str(g) not in done]
    for n, gid in enumerate(todo):
        done[str(gid)] = fetch(gid)
        if n % 25 == 0:
            OUT.write_text(json.dumps(done, ensure_ascii=False, indent=0))
            print(n, len(todo))
        time.sleep(1)
    OUT.write_text(json.dumps(done, ensure_ascii=False, indent=0))
    print(len(done), "books,", sum(v is not None for v in done.values()), "with the field")


if __name__ == "__main__":
    main()
