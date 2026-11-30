"""Choose which Gutenberg books we use, fetch their texts, and save full texts for inspecting the data.

The subset is nonfiction in the languages in LIMITS, in a fixed random order (books are ordered by a
hash of their ID), so a larger --limit keeps the same books and adds more. This script saves the first
N of each language to data/raw/full-texts/{id}.txt, skipping books already saved. ingest.py imports the subset and text
fetching from here, and reads texts from that folder when present instead of downloading them again.

Usage: python ingestion/download_full_texts.py [--limit 25]
"""

import argparse
import csv
import hashlib
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from tqdm import tqdm

CATALOG_URL = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv"
# Gutenberg asks bulk downloaders to use mirrors rather than gutenberg.org.
MIRROR = "https://mirrors.xmission.com/gutenberg"

DATA = Path(__file__).resolve().parent.parent / "data"
RAW = DATA / "raw"
FULL_TEXTS = RAW / "full-texts"

# Most books per language. English, French and German have more nonfiction than this; the rest are
# taken whole (about 220-370 each; Chinese ~130 and Greek ~36).
LIMITS = {"en": 1000, "fr": 400, "de": 400, "nl": 400, "fi": 400, "it": 400, "es": 400, "pt": 400, "zh": 400, "el": 400}

# Volume, part or chapter numbers in titles, e.g. "Vol. 2", "t. 3/4", "Tome II", "Band 2", "Deel 2",
# "Hoofdstuk 02", "Tomo 2", "parte 2". Spelled-out ordinals ("Zweiter Band") aren't caught. Up to 3
# digits, so Finnish "v. 1808" (a year) isn't read as a volume.
LATER_VOLUME = re.compile(
    r"\b(?:vol(?:ume|\.)?|v\.|t\.|tome|tomo|band|teil|buch|deel|hoofdstuk|kapitel|osa|parte)\s+([0-9]{1,3}|[ivxlc]+)\b",
    re.I,
)


def download(url):
    """Fetch `url`, retrying twice (after 10s, then 60s) on server and network errors. A 404 is raised
    right away: it means the file doesn't exist, which callers handle."""
    req = urllib.request.Request(url, headers={"User-Agent": "gutenberg-ingest"})
    for wait in (10, 60, None):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if wait is None or getattr(e, "code", None) == 404:
                raise
            tqdm.write(f"[Retrying in {wait}s] {url}: {e}")
            time.sleep(wait)
    time.sleep(0.5)  # be polite to the server
    return data


def fetch(url, path):
    """Download `url` to `path` unless it's already cached. Returns the path."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(download(url))
    return path


def wanted(row):
    """Nonfiction books in our languages, excluding periodicals and volumes after the first."""
    if row["Type"] != "Text" or row["Language"] not in LIMITS:
        return False
    # LoC class P is language & literature (novels, poetry, drama).
    if any(c.strip().startswith("P") for c in row["LoCC"].split(";")):
        return False
    if re.search(r"\bfiction\b", row["Subjects"], re.I) or re.search(r"\bperiodicals\b", row["Subjects"], re.I):
        return False
    # Greek volumes are numbered with letters or words: "Τόμος Δ", "Τόμος τρίτος"; only the first counts.
    greek = re.search(r"\bτόμος\s+(\S+)", row["Title"], re.I)
    if greek and greek.group(1).lower().rstrip(".") not in ("1", "α", "a", "α'", "i", "πρώτος", "πρώτον", "πρωτος"):
        return False
    # Any number that isn't 1: "Deel 1, Hoofdstuk 02" is a later part.
    return all(n.lower() == "i" or n.isdigit() and int(n) == 1 for n in LATER_VOLUME.findall(row["Title"]))


def load_subset():
    """Catalog rows for the books we want, in a fixed random order."""
    catalog = fetch(CATALOG_URL, RAW / "pg_catalog.csv")
    with open(catalog, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if wanted(r)]
    # A hash of the ID gives a random order that stays the same as the catalog grows.
    rows.sort(key=lambda r: hashlib.sha256(r["Text#"].encode()).hexdigest())
    return rows


def download_text(book_id):
    """Read a book's plain text from data/raw/full-texts/ if it's there, otherwise fetch it from the mirror
    without saving it. Returns None if the mirror doesn't have it."""
    saved = FULL_TEXTS / f"{book_id}.txt"
    if saved.exists():
        return saved.read_text(encoding="utf-8")
    digits = str(book_id)
    folder = "/".join(digits[:-1]) or "0"  # mirror layout: 2701 -> 2/7/0/2701/
    # {id}-0.txt is UTF-8. Older books have {id}-8.txt in Latin-1 and/or {id}.txt, which for non-English
    # books is often ASCII with the accents stripped, so -8 comes first.
    for filename in (f"{digits}-0.txt", f"{digits}-8.txt", f"{digits}.txt"):
        try:
            data = download(f"{MIRROR}/{folder}/{digits}/{filename}")
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            continue
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            return data.decode("latin-1")
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=25, help="number of books to save per language (default: 25)")
    args = parser.parse_args()

    FULL_TEXTS.mkdir(parents=True, exist_ok=True)
    saved = dict.fromkeys(LIMITS, 0)
    progress = tqdm(total=args.limit * len(LIMITS), unit="book")
    for row in load_subset():
        if saved[row["Language"]] >= args.limit:
            continue
        book_id = int(row["Text#"])
        path = FULL_TEXTS / f"{book_id}.txt"
        if not path.exists():
            text = download_text(book_id)
            if text is None:
                tqdm.write(f"[Skipped] {book_id}: no plain text on mirror")
                continue
            path.write_text(text, encoding="utf-8")
        saved[row["Language"]] += 1
        progress.update()
    progress.close()

    print(f"Done. {sum(saved.values())} full texts in {FULL_TEXTS}")


if __name__ == "__main__":
    main()
