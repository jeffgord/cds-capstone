"""Pie chart of the books per language in data/books/, non-Latin scripts highlighted. Writes figs/languages.png."""

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
NAMES = {"en": "English", "fr": "French", "de": "German", "nl": "Dutch", "fi": "Finnish", "it": "Italian", "es": "Spanish", "pt": "Portuguese", "zh": "Chinese", "el": "Greek"}
NON_LATIN = {"zh", "el"}
LATIN_COLOR, NON_LATIN_COLOR = "#9fc2e3", "#e8898b"
NON_LATIN_TEXT = "#b9474a"  # darker than the slice so the labels read on white

counts = Counter(json.loads(p.read_text())["language"] for p in (ROOT / "data/books").glob("*.json"))
langs, sizes = zip(*counts.most_common())
total = sum(sizes)
non_latin = sum(n for l, n in zip(langs, sizes) if l in NON_LATIN)

fig, ax = plt.subplots(figsize=(7, 7))
wedges, _ = ax.pie(
    sizes,
    colors=[NON_LATIN_COLOR if l in NON_LATIN else LATIN_COLOR for l in langs],
    startangle=0,
    counterclock=False,
    wedgeprops={"edgecolor": "white"},
)
# Labels go inside the slice; slices too thin for one (Chinese, Greek) get it just outside.
for l, n, wedge in zip(langs, sizes, wedges):
    angle = np.deg2rad((wedge.theta1 + wedge.theta2) / 2)
    style = {"color": NON_LATIN_TEXT, "fontweight": "bold"} if l in NON_LATIN else {}
    if n / total >= 0.05:
        ax.text(0.76 * np.cos(angle), 0.76 * np.sin(angle), f"{NAMES[l]}\n{n:,} ({n / total:.0%})", ha="center", va="center", fontsize=9, **style)
    else:
        ax.text(1.06 * np.cos(angle), 1.06 * np.sin(angle), f"{NAMES[l]} {n:,} ({n / total:.0%})", ha="left", va="center", **style)
ax.legend(
    handles=[Patch(color=LATIN_COLOR, label=f"Latin script {total - non_latin:,} ({(total - non_latin) / total:.0%})"), Patch(color=NON_LATIN_COLOR, label=f"Non-Latin script {non_latin:,} ({non_latin / total:.0%})")],
    loc="upper center",
    bbox_to_anchor=(0.5, 0.02),
    ncol=2,
    frameon=False,
)
fig.savefig(ROOT / "figs/languages.png", dpi=200, bbox_inches="tight")
