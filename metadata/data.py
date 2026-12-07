"""The books, the three fields we try to recover, and the splits every method shares.

- LCC main class: the first letter of the book's first call number ("D"), 20 classes with 10+ books.
- Publication year: the year read off the title page by ingestion (the 165 years taken from the summary
  are left out, since the summary is not something we let the methods read).
- Subject headings (LCSH), scored at two levels like the subject-indexing literature: the full heading
  ("Portugal -- Economic conditions -- 19th century") and the main heading before the first "--"
  ("Portugal"). 4,713 full and 2,928 main headings, most used by one book only, so methods rank
  headings rather than train one classifier per heading (except over the 216 main headings on 5+ books).

What the methods may read is only the book's own words: table of contents, introduction, conclusion and
the 6 passages. Title, author and the Gutenberg summary come back only in ablations. For the year there is
also a masked version of the text, with every year and roman-numeral date replaced, to separate reading a
printed date from dating the content.

Splits: 5 folds grouped by first author, so no author is in both train and test (same-author books
share classes and subjects, which would flatter nearest-neighbour methods). The LLM test sample is a
fixed set of books drawn from all folds, stratified by language.
"""
import json
import re
from collections import Counter
from functools import cached_property
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

ROOT = Path(__file__).resolve().parent.parent
BOOKS_DIR = ROOT / "data" / "books"
CACHE = Path(__file__).resolve().parent / "cache"
MIN_CLASS = 10  # LCC classes smaller than this can't be split across 5 folds
MIN_HEADING = 5  # main headings on this many books get a trained classifier
N_FOLDS = 5
SAMPLE = 500  # books the LLMs see; the trained methods are scored on the same books too
NO_GROUP = {"Anonymous", "Various", "Unknown"}  # not one person, so each such book is its own group
YEAR_RE = r"(\d{1,4})\??\s*(BCE?)?"


def author_dates(name: str) -> tuple[int | None, int | None]:
    """Birth and death years from a catalog name like "Plato, 428? BCE-348? BCE" (BCE as negative)."""
    m = re.search(rf",\s*(?:{YEAR_RE})?\s*-\s*(?:{YEAR_RE})?\s*$", name)
    if not m:
        return None, None
    def year(num, bce):
        return None if num is None else -int(num) if bce else int(num)
    return year(m.group(1), m.group(2)), year(m.group(3), m.group(4))


def first_author(record: dict) -> str | None:
    authors = [c["name"] for c in record.get("contributors") or [] if c.get("role") == "Author"]
    return authors[0] if authors else None


YEAR_TOKEN = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9])\b")
ROMAN_DATE = re.compile(r"\bM{1,2}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})\b")


def mask_dates(text: str) -> str:
    """Hides printed years (1000-2029) and roman-numeral dates (MDCCCXC), so only content is left to date."""
    return ROMAN_DATE.sub("[DATE]", YEAR_TOKEN.sub("[YEAR]", text))


NAME = re.compile(r"\b[A-ZÀ-ÖØ-ÞΑ-Ω][\w'’-]*")
_LOWER: Counter | None = None


def _lowercase_counts() -> Counter:
    """How often each word appears in lowercase across all books' text, to tell names from words."""
    global _LOWER
    if _LOWER is None:
        _LOWER = Counter()
        for path in BOOKS_DIR.glob("*.json"):
            r = json.loads(path.read_text(encoding="utf-8"))
            text = " ".join([*(r.get("passages") or []), r.get("introduction") or "", r.get("conclusion") or ""])
            _LOWER.update(w for w in re.findall(r"\b[a-zà-öø-ÿα-ω][\w'’-]*", text))
    return _LOWER


def mask_names(text: str, record: dict) -> str:
    """Hides names: the title's and author's own words, and capitalized words that are almost never
    written in lowercase anywhere in the corpus (people, places, works; "Livingstone" goes, "Position"
    stays). Chinese has no capitals, so there only the title and author go."""
    lower = _lowercase_counts()
    own = {w.lower() for w in re.findall(r"\w{3,}", (record.get("title") or "") + " " +
                                         " ".join(c.get("name", "") for c in record.get("contributors") or []))}
    own -= {w for w in own if lower[w] >= 50}  # common title words like "history" stay

    def repl(m):
        w = m.group(0)
        return "[NAME]" if w.lower() in own or lower[w.lower()] < 3 else w

    text = NAME.sub(repl, text)
    for w in own:  # title and author words in scripts without capitals (Chinese)
        if not w.isascii():
            text = text.replace(w, "[NAME]")
    return text


def book_parts(record: dict, masked: bool = False) -> dict[str, str]:
    """The book's own words, by section, optionally with dates masked. Empty sections are left out."""
    toc = record.get("table_of_contents") or []
    parts = {"toc": "; ".join(toc), "introduction": record.get("introduction") or "",
             "conclusion": record.get("conclusion") or ""}
    for i, p in enumerate(record.get("passages") or []):
        parts[f"passage {i + 1}"] = p
    parts = {k: v.strip() for k, v in parts.items() if v and v.strip()}
    return {k: mask_dates(v) for k, v in parts.items()} if masked else parts


def headings(record: dict) -> tuple[list[str], list[str]]:
    """The book's full LCSH headings and its main headings (before the first "--"), deduplicated."""
    full = list(dict.fromkeys(h.strip() for h in record.get("topic_subjects") or [] if h.strip()))
    return full, list(dict.fromkeys(h.split(" -- ")[0].strip() for h in full))


class Books:
    """All books plus their targets, as arrays aligned with `records`."""

    def __init__(self):
        self.records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(BOOKS_DIR.glob("*.json"))]
        self.ids = np.array([int(r["gutenberg_id"]) for r in self.records])
        self.lang = np.array([r.get("language") or "" for r in self.records])
        codes = [[c for c in r.get("locc") or [] if c] for r in self.records]
        first = [cs[0][0] if cs else None for cs in codes]
        counts = Counter(c for c in first if c)
        self.classes = sorted(c for c, n in counts.items() if n >= MIN_CLASS)
        self.lcc = np.array([self.classes.index(c) if c in self.classes else -1 for c in first])
        self.lcc_all = [{c[0] for c in cs} for cs in codes]  # a book can sit in 2+ classes
        # LCC subclass of the first call number ("BJ"), for the Chou and Chu (2022) subclass filter
        self.subclass = np.array([re.match(r"[A-Z]+", cs[0]).group(0) if cs else "" for cs in codes])
        self.year = np.array([r["published_year"] if r.get("published_year_source") == "title_page" else -9999
                              for r in self.records])
        pairs = [headings(r) for r in self.records]
        self.full_headings = [f for f, _ in pairs]
        self.main_headings = [m for _, m in pairs]
        counts = Counter(h for hs in self.main_headings for h in hs)
        self.frequent_main = sorted(h for h, n in counts.items() if n >= MIN_HEADING)
        self.author = [first_author(r) for r in self.records]

    @property
    def has_lcc(self) -> np.ndarray:
        return self.lcc >= 0

    @property
    def has_year(self) -> np.ndarray:
        return self.year != -9999

    @property
    def has_headings(self) -> np.ndarray:
        return np.array([bool(h) for h in self.full_headings])

    @cached_property
    def groups(self) -> np.ndarray:
        """One group per first author; anonymous and author-less books are each their own group."""
        keys = [a if a and a.split(",")[0] not in NO_GROUP else f"book-{i}" for i, a in enumerate(self.author)]
        index = {k: n for n, k in enumerate(dict.fromkeys(keys))}
        return np.array([index[k] for k in keys])

    @cached_property
    def fold(self) -> np.ndarray:
        """Each book's test fold (0..4), grouped by author and balanced on LCC class and language. Books without a
        usable class still get a fold, so the year and subject tasks use the same splits."""
        langs = sorted(set(self.lang))
        y = np.where(self.has_lcc, self.lcc, len(self.classes)) * len(langs) + [langs.index(x) for x in self.lang]
        fold = np.empty(len(y), int)
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=0)
        for k, (_, test) in enumerate(cv.split(np.zeros(len(y)), y, self.groups)):
            fold[test] = k
        return fold

    @cached_property
    def random_fold(self) -> np.ndarray:
        """Plain random folds, to show how much same-author books inflate the scores."""
        return np.random.default_rng(0).permutation(np.arange(len(self.ids)) % N_FOLDS)

    @cached_property
    def sample(self) -> np.ndarray:
        """The LLM test books: SAMPLE books with an LCC class, stratified by language."""
        idx = np.flatnonzero(self.has_lcc)
        picked, _ = train_test_split(idx, train_size=SAMPLE, stratify=self.lang[idx], random_state=0)
        return np.sort(picked)


if __name__ == "__main__":
    b = Books()
    s = b.sample
    print(f"{len(b.ids)} books; LCC {b.has_lcc.sum()} in {len(b.classes)} classes; year {b.has_year.sum()}; "
          f"headings {b.has_headings.sum()} books, {len(b.frequent_main)} main headings on {MIN_HEADING}+ books")
    print(f"sample {len(s)}: year {b.has_year[s].sum()}, headings {b.has_headings[s].sum()}, "
          f"langs {dict(Counter(b.lang[s]))}")
    print("fold sizes", np.bincount(b.fold), "authors", len(set(b.groups)))
    dates = [author_dates(a) if a else (None, None) for a in b.author]
    print("authors with a death year", sum(d is not None for _, d in dates))
