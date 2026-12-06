"""Bar chart of the books per main LCC class (the first letter of each book's first call number) in data/books/, small classes grouped as "Other". Writes figs/topics.png."""

import json
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
COLOR, OTHER_COLOR = "#9fc2e3", "#d5d9de"
MIN_SHARE = 0.02  # classes below this go into "Other"

outline = json.loads((ROOT / "embedding/lcc_outline.json").read_text())


def name(c):
    if c == "G":
        return "Geography, Anthropology"  # outline: "... Recreation", too long for a label
    # "PHILOSOPHY. PSYCHOLOGY. RELIGION" -> "Philosophy, Psychology, Religion"
    title = outline[c]["title"].rstrip(",. ")
    if title.isupper():
        title = re.sub(r"\b(And|Of|The)\b", lambda m: m[0].lower(), title.title())
    return title.replace(". ", ", ")


books = [json.loads(p.read_text()) for p in (ROOT / "data/books").glob("*.json")]
# F (local history of the Americas) is counted with E (history of the Americas).
counts = Counter({"F": "E"}.get(b["locc"][0][0], b["locc"][0][0]) for b in books if b["locc"])
total = counts.total()
shown = [(name(c), n) for c, n in counts.most_common() if n / total >= MIN_SHARE]
rest = [n for n in counts.values() if n / total < MIN_SHARE]
rows = ([("Other", sum(rest))] + shown[::-1])  # bottom to top: Other, then smallest to biggest

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.barh([label for label, _ in rows], [n for _, n in rows], color=[OTHER_COLOR] + [COLOR] * len(shown))
ax.bar_label(bars, labels=[f"{n:,} ({n / total:.0%})" for _, n in rows], padding=3, fontsize=9)
ax.margins(y=0.01)
ax.set_xlabel("Books")
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(ROOT / "figs/topics.png", dpi=200, bbox_inches="tight")
