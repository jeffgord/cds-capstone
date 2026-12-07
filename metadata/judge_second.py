"""A second, independent judge from another model family (GPT-5.4) on the same full-context packets.

Same instructions and packets as the Claude judge (judge.py build-full), one call per book. Agreement
between the two judges tells how much the ratings depend on which model judges.

Run: python -m metadata.judge_second   (220 calls, about $2; then python -m metadata.judge score-second)
"""
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

from metadata.data import CACHE
from metadata.llm import call, parse

MODEL = "openai/gpt-5.4"
DIR = CACHE / "judge"
PROMPT = """You are an expert library cataloger rating subject headings for one book. You get its title, author,
excerpts (table of contents, introduction, conclusion, passages), a machine-written summary (context only, may
contain errors), and numbered candidate Library of Congress Subject Headings from several unnamed sources.

For EVERY numbered heading give one rating, judging only whether it describes this book (the subject, not
exact LCSH punctuation or authority form):
- Y: a cataloger would reasonably assign it: the book really is about this, at a sensible level of specificity.
- I: related but not a good assignment: too broad or too narrow, minor or peripheral, or the right topic with a
  wrong period, place or subdivision.
- N: wrong: the book isn't about this, a wrong person, place or period, or nonsense.
Be consistent and fairly strict: Y means you'd be happy to see it in the catalog record.

Answer with JSON only: {{"ratings": [{{"n": 1, "rating": "Y"}}, {{"n": 2, "rating": "I"}}]}}

Book:
{book}"""


def main() -> None:
    key = os.environ["OPENROUTER_API_KEY"]
    shutil.copy(DIR / "fkey.json", DIR / "gkey.json")
    for packet in sorted(DIR.glob("fpacket_*.json")):
        out = DIR / packet.name.replace("fpacket_", "gratings_")
        if out.exists():
            continue
        books = json.loads(packet.read_text())

        def one(book):
            res = call(MODEL, [{"role": "user", "content": PROMPT.format(book=json.dumps(book, ensure_ascii=False))}], key)
            a = parse(res["choices"][0]["message"].get("content") or "") or {}
            return {"book": book["book"], "ratings": a.get("ratings") or [], "usage": res.get("usage")}

        with ThreadPoolExecutor(10) as pool:
            rated = list(pool.map(one, books))
        out.write_text(json.dumps(rated))
        cost = sum(float((r["usage"] or {}).get("cost") or 0) for r in rated)
        missing = sum(len(b["headings"]) - len(r["ratings"]) for b, r in zip(books, rated))
        print(packet.name, f"${cost:.3f}", "missing ratings", missing, flush=True)


if __name__ == "__main__":
    main()
