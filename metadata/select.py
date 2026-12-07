"""Generate, retrieve, select: the LLM picks real LCSH headings from candidates its own guesses retrieved.

Close to the DNB-AI system (SemEval-2025 LLMs4Subjects, best in the human evaluation): free LLM
headings are mapped into the vocabulary, then an LLM decides among real terms.
1. Each heading the model wrote freely (llm.py, text condition) adds itself if its main heading is real
   (LCSH or an LC name), plus its main heading swapped for the 5 nearest LCSH main headings with its
   subdivisions kept, as catalogers build headings (pool ~25 to 50 per book).
2. The same model sees the book excerpts and the numbered pool (~50 after removing duplicates) and
   picks up to 5 by number, so it can't invent a heading.

Run: python -m metadata.select MODEL   (500 calls on the test sample; cached)
"""
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from metadata.data import CACHE, Books
from metadata.embed import MODELS
from metadata.ground import Vocabulary, nearest_for, spaced, split
from metadata.llm import call, excerpt, parse

PER_HEADING = 5
OUT = CACHE / "selected"
PROMPT = """You are a library cataloger. Below are excerpts from a book and a numbered list of Library of
Congress Subject Headings. Choose the headings that best describe the book, up to 5, most important
first. Choose only from the list. Answer with JSON only: {{"picks": [3, 17, 8]}}

Headings:
{pool}

Book excerpts:

{text}"""


def pools(model, books: Books, folder) -> dict[str, list[str]]:
    """Each test book's candidate pool, built from the headings the model wrote for it: per heading, the
    heading itself if its main heading is real, plus its main heading swapped for each of the 5 nearest
    LCSH main headings, subdivisions kept (matching whole strings let shared subdivisions decide)."""
    vocab = Vocabulary(model)
    test = {str(books.ids[i]) for i in books.sample}
    answers = {p.stem: json.loads(p.read_text()).get("answer") or {} for p in folder.glob("*.json") if p.stem in test}
    near = nearest_for(answers, vocab, k=PER_HEADING)
    out = {}
    for gid, a in answers.items():
        pool = []
        for h in a.get("lcsh") or []:
            if not isinstance(h, str) or not h.strip():
                continue
            main, subs = split(h)
            options = ([spaced(h)] if vocab.is_real(main) else []) + [m + subs for m, _ in near[main]]
            for c in options:
                if c not in pool:
                    pool.append(c)
        out[gid] = pool
    return out


def main(llm: str) -> None:
    from sentence_transformers import SentenceTransformer

    books = Books()
    key = os.environ["OPENROUTER_API_KEY"]
    src = CACHE / "llm" / llm.replace("/", "_") / "text"
    model = SentenceTransformer(MODELS["bge-m3"][0], device="mps")
    model.max_seq_length = 64
    candidates = pools(model, books, src)
    out = OUT / f"{llm.replace('/', '_')}__select" / "text"
    out.mkdir(parents=True, exist_ok=True)
    row = {str(g): i for i, g in enumerate(books.ids)}

    def one(gid):
        path = out / f"{gid}.json"
        pool = candidates[gid]
        if path.exists() or not pool:
            return
        listing = "\n".join(f"{n + 1}. {h}" for n, h in enumerate(pool))
        res = call(llm, [{"role": "user", "content": PROMPT.format(pool=listing, text=excerpt(books.records[row[gid]]))}], key)
        a = parse(res["choices"][0]["message"].get("content") or "") or {}
        picks = [int(p) for p in a.get("picks") or [] if re.fullmatch(r"\d+", str(p)) and 1 <= int(p) <= len(pool)]
        original = json.loads((src / f"{gid}.json").read_text()).get("answer") or {}
        chosen = list(dict.fromkeys(pool[p - 1] for p in picks))[:5]
        path.write_text(json.dumps({"answer": {**original, "lcsh": chosen}, "pool": pool, "usage": res.get("usage")},
                                   ensure_ascii=False))

    with ThreadPoolExecutor(32) as pool:
        list(pool.map(one, candidates))
    print(llm, len(candidates), "books")


if __name__ == "__main__":
    main(sys.argv[1])
