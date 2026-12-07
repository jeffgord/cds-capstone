"""Builds the blind subject-heading judging packets, and scores the judge's ratings.

220 test books, stratified by language. For each book the judge sees the title, author and the same
excerpts the methods saw, plus a shuffled, unlabelled list of every distinct heading the compared
methods suggested (top 5 each). The book's real catalog headings are mixed in, unlabelled, as a check
on the judge. The judge rates each heading Y (a cataloger would assign it), I (related but too broad,
too narrow or secondary) or N (wrong). A second pass shows the judge each method's list next to the
catalog record and asks Chou and Chu's (2022) question: totally, partially or not matched.

Run: python -m metadata.judge build   (writes packets)   |   python -m metadata.judge score
build-extend writes full-context packets for the rest of the 500 test books (prefix "e"); score-500 scores the
Opus ratings on all 500 (full-context rounds "f" and "e").
"""
import json
import random
import sys
from collections import Counter

import numpy as np
from sklearn.model_selection import train_test_split

from metadata.data import CACHE, Books
from metadata.llm import excerpt
from metadata.score import load_heads, load_llm, norm

N_BOOKS = 220
PER_BATCH = 20
DIR = CACHE / "judge"
METHODS = {  # label (whose approach) -> (where it comes from, key)
    "DeepSeek free (ours)": ("llm", "LLM deepseek_deepseek-v3.2 · text"),
    "DeepSeek mapped to nearest LCSH (ours, adapted from Liu et al. 2025)": ("llm", "LLM deepseek_deepseek-v3.2__grounded · text"),
    "DeepSeek two-step LLM (adapted from DNB-AI, SemEval-2025 LLMs4Subjects)": ("llm", "LLM deepseek_deepseek-v3.2__select · text"),
    "Haiku free (ours)": ("llm", "LLM anthropic_claude-haiku-5.5 · text"),
    "Haiku mapped to nearest LCSH (ours, adapted from Liu et al. 2025)": ("llm", "LLM anthropic_claude-haiku-5.5__grounded · text"),
    "Haiku two-step LLM (adapted from DNB-AI, SemEval-2025 LLMs4Subjects)": ("llm", "LLM anthropic_claude-haiku-5.5__select · text"),
    "Qwen free (ours)": ("llm", "LLM qwen_qwen3-32b · text"),
    "kNN on bge-m3 (copies similar books' headings)": ("heads", "knn · bge-m3"),
    "kNN + subclass filter (Chou & Chu 2022)": ("heads", "chou-chu · bge-m3"),
}


def books_to_judge(books: Books) -> np.ndarray:
    s = books.sample
    picked, _ = train_test_split(s, train_size=N_BOOKS, stratify=books.lang[s], random_state=1)
    return np.sort(picked)


def suggestions(books: Books) -> dict[str, list]:
    llm, heads = load_llm(books), load_heads(books)
    out = {}
    for label, (src, key) in METHODS.items():
        p = (llm if src == "llm" else heads).get(key)
        if p is None:
            continue
        out[label] = p["full"] if p.get("full") is not None else p["main"]
    return out


def rated(rounds: tuple[str, ...] = ("", "d")) -> dict[tuple[str, str], str]:
    """Every rating so far, by (book id, normalised heading), from the given judging rounds
    ("" and "d": short excerpts; "f": full context; "g": full context, second judge)."""
    out = {}
    for prefix in rounds:
        keyfile = DIR / f"{prefix}key.json"
        if not keyfile.exists():
            continue
        key = json.loads(keyfile.read_text())
        for f in DIR.glob(f"{prefix}ratings_*.json"):
            for book in json.loads(f.read_text()):
                for x in book["ratings"]:
                    h = key.get(str(book["book"]), {}).get(str(x["n"]))
                    if h and x.get("rating") in ("Y", "I", "N"):
                        out[(str(book["book"]), h)] = x["rating"]
    return out


def build(prefix: str = "", full: bool = False, extend: bool = False) -> None:
    """Packets of the headings not rated yet (all of them on the first round), shuffled per book.
    `full`: rate every heading again with the full context the methods saw (all excerpts) plus
    Gutenberg's summary, so the judge understands the book better; still blind to the record."""
    books = Books()
    rows = books_to_judge(books)
    if extend:  # the test books not judged yet
        rows = np.setdiff1d(books.sample, rows)
    sugg = suggestions(books)
    done = {} if full else rated()
    DIR.mkdir(exist_ok=True)
    key, packets = {}, []
    rng = random.Random(0 if not prefix else 7)
    for r in rows:
        rec, gid = books.records[r], str(books.ids[r])
        pool = {}
        for lists in list(sugg.values()) + [{r: books.full_headings[r]}]:
            for h in (lists[r] or [])[:5]:
                if (gid, norm(h)) not in done:
                    pool.setdefault(norm(h), h)
        if not pool:
            continue
        items = list(pool.items())
        rng.shuffle(items)
        authors = "; ".join(c["name"] for c in rec.get("contributors") or [] if c.get("role") == "Author") or "unknown"
        packet = {"book": int(gid), "title": rec.get("title"), "author": authors,
                  "excerpts": excerpt(rec) if full else excerpt(rec)[:3500]}
        if full:
            packet["gutenberg_summary"] = rec.get("description") or ""
        packets.append({**packet, "headings": [{"n": k + 1, "heading": h} for k, (_, h) in enumerate(items)]})
        key[gid] = {str(k + 1): n for k, (n, _) in enumerate(items)}
    per = 55 if prefix == "d" else PER_BATCH
    for b in range(0, len(packets), per):
        (DIR / f"{prefix}packet_{b // per:02d}.json").write_text(json.dumps(packets[b:b + per], ensure_ascii=False, indent=1))
    (DIR / f"{prefix}key.json").write_text(json.dumps(key))
    print(len(packets), "books,", sum(len(p["headings"]) for p in packets), "headings to rate,", -(-len(packets) // per), "packets")


def score(rounds: tuple[str, ...] = ("", "d"), out_name: str = "judge_scores.json", all_test: bool = False) -> None:
    """Y / I / N shares per method over its top 5 headings on the judged books (and the catalog's own)."""
    books = Books()
    rows = np.sort(books.sample) if all_test else books_to_judge(books)
    sugg = suggestions(books)
    done = rated(rounds)
    per = {}
    for r in rows:
        gid = str(books.ids[r])
        for label, lists in list(sugg.items()) + [("Real catalog headings (check)", {r: books.full_headings[r]})]:
            for h in dict.fromkeys(norm(x) for x in (lists[r] or [])[:5]):
                if (gid, h) in done:
                    per.setdefault(label, Counter())[done[(gid, h)]] += 1
    out = {s: {"rated": sum(c.values()), **{k: round(c[k] / sum(c.values()), 3) for k in "YIN"}} for s, c in per.items()}
    (DIR / out_name).write_text(json.dumps(out, indent=1))
    for s, v in sorted(out.items(), key=lambda kv: -kv[1]["Y"]):
        print(f"{s:48s} {v}")


if __name__ == "__main__":
    {"build": build, "build-delta": lambda: build("d"), "build-full": lambda: build("f", full=True),
     "score": score, "score-full": lambda: score(("f",), "judge_scores_full.json"),
     "score-second": lambda: score(("g",), "judge_scores_second.json"),
     "build-extend": lambda: build("e", full=True, extend=True),
     "score-500": lambda: score(("f", "e"), "judge_scores_500.json", all_test=True)}[sys.argv[1]]()
