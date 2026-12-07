"""LLM in-filling: one call per book returns all three fields as JSON.

Conditions (same instructions each time, different context):
- text:       the book's own words (ToC, intro, conclusion, passages)
- masked:     the same with every year and roman-numeral date hidden: dating content, not reading a date
- title:      title and author only, no text. A memorization probe: whatever it gets right, it recalled
- text+title: the book's words plus title and author
- anon:       text with names blanked out (title and author words, capitalized non-initial words)
- text-alt:   text, with the instructions reworded and reordered (prompt-sensitivity check, 200 books)
- rag:        text plus the labels of the 10 most similar books from the training folds (never the
              test book's own fold), found with an embedding model
Subject headings are written freely, as a cataloger would, then checked against real headings.

Calls go through OpenRouter (key from OPENROUTER_API_KEY), temperature 0, and every answer is cached
in metadata/cache/llm/, so a rerun costs nothing and the results can be rebuilt exactly.

Run: python -m metadata.llm MODEL CONDITION [--limit N] [--all]   e.g. anthropic/claude-haiku-5.5 text --limit 5
"""
import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

from api import books as B
from metadata.data import CACHE, Books, book_parts, mask_names
from metadata.embed import book_vectors
from metadata.heads import knn_index

URL = "https://openrouter.ai/api/v1/chat/completions"
RAG_MODEL = "bge-m3"  # which embedder finds the neighbours for the rag condition
# Characters kept per section, so a prompt is ~2,000 tokens whatever the book
LIMITS = {"toc": 1000, "introduction": 1500, "conclusion": 800}
PASSAGE_CHARS = 400
# LCC calls both E and F "History of the Americas"; the model needs to tell them apart
CLASS_NOTES = {"E": "America in general and the United States as a whole",
               "F": "Local U.S. history (states, cities), Canada, Latin America"}

INSTRUCTIONS = """You are a library cataloger. From the excerpts of a book below, fill in three catalog fields.

1. lcc: the Library of Congress Classification main class, one letter from this list:
{classes}

2. year: the year this edition was published (a single integer).

3. lcsh: up to 5 Library of Congress Subject Headings for the book, most important first, written as in a
catalog record, with " -- " between subdivisions (e.g. "France -- History -- Revolution, 1789-1799").

Answer with JSON only, no other text:
{{"lcc": "D", "year": 1890, "lcsh": ["France -- History -- Revolution, 1789-1799", "Paris (France) -- Description and travel"]}}"""


# Prompt-sensitivity check ("text-alt"): the same task and information, reworded and reordered
ALT_INSTRUCTIONS = """Catalog the book whose excerpts follow. Give three things.

Subject headings ("lcsh"): the Library of Congress Subject Headings a cataloger would assign, at most 5,
most important first, subdivisions separated by " -- ".

Class ("lcc"): the single Library of Congress Classification main class letter that fits best. Allowed letters:
{classes}

Year ("year"): when the edition these excerpts come from was published, as one integer.

Reply with a JSON object and nothing else, e.g.
{{"lcsh": ["Italy -- Description and travel"], "lcc": "D", "year": 1902}}"""


# Ranked-class check ("top3"): only the class, as the 3 most likely letters, so LLMs can be scored on
# "right class in the top 3" like the ranking methods
TOP3_INSTRUCTIONS = """You are a library cataloger. From the excerpts of a book below, give the 3 most likely Library of
Congress Classification main classes for the book, most likely first, from this list:
{classes}

Answer with JSON only, no other text:
{{"lcc": ["D", "H", "B"]}}"""


# Subclass question ("subclass"): the 3 most likely LCC subclasses (BL, DS, QH...), most likely first; the
# level Gutenberg records and the one Chou and Chu's classifier predicts. The outline file lacks these subclasses our books use; names from LC's outline.
MISSING_SUBCLASSES = {
    "DJ": "Netherlands (Holland)", "DK": "Russia. Soviet Union. Former Soviet Republics. Poland",
    "DL": "Northern Europe. Scandinavia", "DP": "Spain. Portugal", "DQ": "Switzerland", "DR": "Balkan Peninsula",
    "DS": "Asia", "DT": "Africa", "DU": "Oceania (South Seas)", "DX": "Romanies",
    "E": "History of the Americas: America in general and the United States as a whole",
    "F": "History of the Americas: local U.S. history, Canada, Latin America",
    "KBM": "Jewish law", "KD": "Law of the United Kingdom and Ireland", "KJ": "Law of Europe",
    "KN": "Law of Asia and Eurasia, Africa, Pacific Area, and Antarctica"}
SUBCLASS_INSTRUCTIONS = """You are a library cataloger. From the excerpts of a book below, give the 3 most likely
Library of Congress Classification subclasses for the book, most likely first, from this list:
{classes}

Answer with JSON only, no other text, giving the codes you chose (the example codes are not a hint):
{{"subclass": ["<code>", "<code>", "<code>"]}}"""


def subclass_list() -> str:
    outline = B.load_lcc()
    names = {sc: B._clean_label(v.get("title") or sc) for c in outline.values()
             for sc, v in (c.get("children") or {}).items() if v.get("type") == "subclass"}
    names.update(MISSING_SUBCLASSES)
    return "\n".join(f"{c}: {n}" for c, n in sorted(names.items()))


def class_list(books: Books) -> str:
    outline = B.load_lcc()
    names = {c: CLASS_NOTES.get(c) or B._clean_label((outline.get(c) or {}).get("title") or c) for c in books.classes}
    return "\n".join(f"{c}: {n}" for c, n in names.items())


def excerpt(record: dict, masked: bool = False, anon: bool = False) -> str:
    out = []
    for name, text in book_parts(record, masked).items():
        text = mask_names(text, record) if anon else text
        limit = LIMITS.get(name, PASSAGE_CHARS)
        out.append(f"[{name}]\n{text[:limit]}")
    return "\n\n".join(out) or "(no text)"


def neighbours_note(books: Books, i: int, nb: np.ndarray) -> str:
    """The rag hint: each neighbour's class, title-page year and headings (whatever is known)."""
    lines = []
    for j in nb:
        year = books.year[j] if books.has_year[j] else "unknown"
        lines.append(f"- lcc {books.classes[books.lcc[j]]}, year {year}, lcsh {books.full_headings[j]}")
    return "The 10 most similar books in the catalog (by text) are cataloged as:\n" + "\n".join(lines)


def prompt(books: Books, i: int, condition: str, nb: np.ndarray | None) -> list[dict]:
    record = books.records[i]
    template = {"text-alt": ALT_INSTRUCTIONS, "top3": TOP3_INSTRUCTIONS, "subclass": SUBCLASS_INSTRUCTIONS}.get(condition, INSTRUCTIONS)
    system = template.format(classes=subclass_list() if condition == "subclass" else class_list(books))
    user = ""
    if condition in ("title", "text+title"):
        authors = [c["name"] for c in record.get("contributors") or [] if c.get("role") == "Author"]
        user += f"Title: {record.get('title')}\nAuthor: {'; '.join(authors) or 'unknown'}\n\n"
    if condition != "title":
        user += "Book excerpts:\n\n" + excerpt(record, masked=condition == "masked", anon=condition == "anon")
    if condition == "rag":
        user += "\n\n" + neighbours_note(books, i, nb)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse(text: str) -> dict | None:
    """The JSON object in the answer (models sometimes wrap it in a code fence)."""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def call(model: str, messages: list[dict], key: str) -> dict:
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": 1500,
            "reasoning": {"enabled": False}}
    for wait in (5, 20, 60, None):
        r = requests.post(URL, json=body, headers={"Authorization": f"Bearer {key}"}, timeout=120)
        if r.ok and "choices" in r.json():
            return r.json()
        if wait is None:
            raise RuntimeError(f"{r.status_code}: {r.text[:200]}")
        time.sleep(wait)


def out_dir(model: str, condition: str) -> Path:
    return CACHE / "llm" / model.replace("/", "_") / condition


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("condition", choices=["text", "masked", "title", "text+title", "rag", "text-alt", "anon", "top3", "subclass"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--all", action="store_true", help="every book, not just the 500-book sample (for imputing the whole catalog)")
    args = ap.parse_args()
    key = os.environ["OPENROUTER_API_KEY"]
    books = Books()
    todo = (np.arange(len(books.ids)) if args.all else books.sample)[: args.limit]
    nbs = {}
    if args.condition == "rag":
        x = book_vectors(RAG_MODEL, books)
        for i in todo:
            train = np.flatnonzero(books.has_lcc & (books.fold != books.fold[i]))
            nbs[i] = knn_index(x, train, np.array([i]))[0][0]
    folder = out_dir(args.model, args.condition)
    folder.mkdir(parents=True, exist_ok=True)

    def one(i):
        path = folder / f"{books.ids[i]}.json"
        if path.exists():
            return 0.0
        res = call(args.model, prompt(books, i, args.condition, nbs.get(i)), key)
        text = res["choices"][0]["message"].get("content") or ""
        path.write_text(json.dumps({"answer": parse(text), "raw": text, "usage": res.get("usage")}, ensure_ascii=False))
        return float((res.get("usage") or {}).get("cost") or 0)

    with ThreadPoolExecutor(32) as pool:
        cost = sum(pool.map(one, todo))
    print(f"{len(todo)} books, ${cost:.3f} this run")


if __name__ == "__main__":
    main()
