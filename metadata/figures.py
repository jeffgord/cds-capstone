"""Figures for the metadata in-filling results, drawn from the cached scores. Writes PNGs to
metadata/results/figures/.

- search.png:   search quality with the catalog card real, fields removed, or filled by machine (our queries)
- summaries.png: Gutenberg's summary vs ours, each searched alone
- year.png:     median error of the publication-year guess, by method
- lcc.png:      LCC class macro-F1, by method
- judges.png:   share of headings each blind judge would assign, by source
- worldcat.png: share of WorldCat records that have each field (published numbers, OCLC 2009 snapshot)

Run: python -m metadata.figures   (after score.py, analysis.py and judge.py score-full / score-second)
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager


from metadata.data import CACHE, ROOT

OUT = ROOT / "metadata" / "results" / "figures"
# Checked with the dataviz validator: grey is the neutral reference, the two hues pass CVD and contrast checks.
GREY, ORANGE, BLUE = "#8a929c", "#d0643f", "#2f6fb5"
FAMILY = {"Baseline": GREY, "Embedding": ORANGE, "LLM": BLUE}
# Manrope, if installed. Matplotlib doesn't scan ~/Library/Fonts, so register its files directly.
for font in Path.home().glob("Library/Fonts/Manrope-*.ttf"):
    font_manager.fontManager.addfont(str(font))
plt.rcParams["font.family"] = "Manrope"
# Bold words inside a label ($\\bf{...}$) also in Manrope.
plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Manrope", "mathtext.bf": "Manrope:bold"})
# Short row labels for the judge chart (and which methods it shows); other groups' methods keep their origin.
SHORT = {"Real catalog headings (check)": "Real catalog",
         "Haiku mapped to nearest LCSH (ours, adapted from Liu et al. 2025)": "Haiku mapped to LCSH (ours)",
         "DeepSeek mapped to nearest LCSH (ours, adapted from Liu et al. 2025)": "DeepSeek mapped to LCSH (ours)",
         "Haiku two-step LLM (adapted from DNB-AI, SemEval-2025 LLMs4Subjects)": "Haiku two-step (DNB-AI)",
         "DeepSeek two-step LLM (adapted from DNB-AI, SemEval-2025 LLMs4Subjects)": "DeepSeek two-step (DNB-AI)",
         "kNN on bge-m3 (copies similar books' headings)": "kNN (bge-m3)",
         "kNN + subclass filter (Chou & Chu 2022)": "kNN + filter (Chou & Chu 2022)"}
LLMS = {"Qwen3-32B": "qwen_qwen3-32b", "Claude Haiku 5.5": "anthropic_claude-haiku-5.5", "DeepSeek V3.2": "deepseek_deepseek-v3.2"}


def style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)


def title(fig, text: str, sub: str = "") -> None:
    """Title at the top left, above everything else, with an optional grey subtitle under it.
    Positions are fixed in inches above the figure's top edge so they never collide."""
    w, h = fig.get_size_inches()
    fig.canvas.draw()
    box = fig.get_tightbbox()  # everything drawn so far, in inches
    x, top = box.x0 / w, box.y1 / h  # line up with the row labels; sit just above the plot and its legend
    fig.text(x, top + (0.38 if sub else 0.2) / h, text, ha="left", va="bottom", fontsize=13, fontweight="bold")
    if sub:
        fig.text(x, top + 0.12 / h, sub, ha="left", va="bottom", fontsize=9.5, color="#5b636d")


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def bars(rows: list[tuple[str, str, float]], xlabel: str, name: str, fmt: str, head: tuple[str, str]) -> None:
    """Horizontal bars, top to bottom in the order given, colored by family, value at the bar end."""
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(rows) + 0.8))
    b = ax.barh([r[0] for r in rows], [r[2] for r in rows], color=[FAMILY[r[1]] for r in rows], height=0.6)
    ax.bar_label(b, labels=[fmt.format(r[2]) for r in rows], padding=3, fontsize=9)
    ax.set_xlabel(xlabel)
    style(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY.values()]
    ax.legend(handles, FAMILY, frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16 * 7 / len(rows)))
    title(fig, *head)
    save(fig, name)


def sample_scores() -> dict:
    return json.loads((CACHE / "results.json").read_text())["sample"]


def year() -> None:
    r = sample_scores()
    err = lambda k: round(r[k]["year_titlepage"]["median_err"], 1)
    rows = [("Author dates rule", "Baseline", err("author · none")),
            ("kNN (bge-m3)", "Embedding", err("knn · bge-m3"))]
    rows += [(name, "LLM", err(f"LLM {key} · text")) for name, key in LLMS.items()]
    bars(rows, "Median error, years (n = 354)", "year.png", "{:g} yrs", ("LLMs halve the year error",))


def lcc() -> None:
    r = sample_scores()
    f1 = lambda k: r[k]["lcc"]["macro_f1"]
    rows = [("Biggest class", "Baseline", f1("baseline · none")),
            ("kNN (bge-m3)", "Embedding", f1("knn · bge-m3")),
            ("Logistic regression (bge-m3)", "Embedding", f1("linear · bge-m3"))]
    rows += [(name, "LLM", f1(f"LLM {key} · text")) for name, key in LLMS.items()]
    bars(rows, "Macro-F1 (n = 500)", "lcc.png", "{:.2f}", ("LLMs are good at extracting LCC",))


def grouped(groups: list[str], series: list[tuple[str, list[float], str]], ylabel: str, name: str, head: tuple) -> None:
    """Vertical bars: one cluster per group, one bar per series, value on top; no group labels for one group."""
    fig, ax = plt.subplots(figsize=(6.5 if len(groups) > 1 else 4.6, 3.6))
    w = 0.26
    for j, (label, vals, color) in enumerate(series):
        xs = [i + (j - (len(series) - 1) / 2) * (w + 0.02) for i in range(len(groups))]
        b = ax.bar(xs, vals, width=w, color=color, label=label)
        ax.bar_label(b, labels=[f"{v:.2f}" for v in vals], padding=2, fontsize=9)
    ax.set_xticks(range(len(groups)), groups if len(groups) > 1 else [""])
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=9, ncol=len(series), loc="upper center", bbox_to_anchor=(0.5, 1.12))
    style(ax)
    title(fig, *head)
    save(fig, name)


def search() -> None:
    """Our queries: MRR with the catalog card real / removed / filled."""
    s = json.loads((CACHE / "analysis.json").read_text())["search_sets"]["ours"]
    conds = [("Current catalog", "real", GREY), ("All 3 fields removed", "none", ORANGE), ("With 3 generated fields (DeepSeek V3.2)", "imputed-all", BLUE)]
    grouped(["ours"], [(label, [s[key]["mrr"]], color) for label, key, color in conds], "MRR", "search.png",
            ("Retrieval performance of auto-generated metadata", "LCC, LCSH, and summary generated by an LLM"))


def summaries() -> None:
    """Gutenberg's summary vs ours, searched alone (our queries), on three ranking metrics."""
    s = json.loads((CACHE / "analysis.json").read_text())["search_sets"]["ours"]
    metrics = [("MRR", "mrr"), ("Right book first", "hit@1"), ("Right book in top 5", "hit@5")]
    series = [(label, [s[key][m] for _, m in metrics], color)
              for label, key, color in [("Gutenberg's summary", "summary-gutenberg", GREY), ("Our summary", "summary-ours", BLUE)]]
    grouped([m for m, _ in metrics], series, "Score", "summaries.png",
            ("Our summaries find the book more often than Gutenberg's", "Each summary searched alone, no title or text"))


def judges() -> None:
    """Dot plot: each judge's Yes rate per source (two judges, one row per source)."""
    j = CACHE / "judge"
    opus = json.loads((j / "judge_scores_500.json").read_text())
    gpt = json.loads((j / "judge_scores_second.json").read_text())
    order = sorted([k for k in opus if k in SHORT], key=lambda k: opus[k]["Y"])  # the methods compared in the results
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(order) + 0.8))
    for i, k in enumerate(order):
        ax.plot([opus[k]["Y"], gpt[k]["Y"]], [i, i], color="#d5d9de", lw=2, zorder=1)
    ax.scatter([opus[k]["Y"] for k in order], range(len(order)), s=60, color=BLUE, label="Claude Opus 5.5", zorder=2)
    ax.scatter([gpt[k]["Y"] for k in order], range(len(order)), s=60, color=ORANGE, marker="D", label="GPT-5.4", zorder=2)
    ax.set_yticks(range(len(order)), [SHORT.get(k, k) for k in order])
    ax.set_xlim(0, 0.8)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("Headings judged a good fit (Claude Opus: 500 books; GPT-5.4: 220)")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    style(ax)
    title(fig, "Judges accept LLM headings, not borrowed ones")
    save(fig, "judges.png")


def worldcat() -> None:
    """How often each field is present in WorldCat; the fields we fill in are blue."""
    # Smith-Yoshimura et al. 2010 (OCLC Research), WorldCat as of Sept 2009, 145.7M records.
    rows = [("Title", 100.0, False), (r"Imprint (place, publisher, $\bf{publication\ date}$)", 96.0, True),
            ("Subject headings (LCSH)", 46.0, True), ("Library of Congress Classification (LCC)", 19.8, True),
            ("Summary", 5.95, True), ("Genre/form", 4.27, False)][::-1]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    b = ax.barh([r[0] for r in rows], [r[1] for r in rows], color=[BLUE if r[2] else GREY for r in rows], height=0.6)
    ax.bar_label(b, labels=[f"{r[1]:.0f}%" for r in rows], padding=3, fontsize=9)
    ax.set_xlim(0, 110)
    ax.set_xlabel("Share of records")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=BLUE)], ["Fields we fill in"], frameon=False, fontsize=9, loc="lower right")
    style(ax)
    title(fig, "Share of WorldCat records with each field", "145.7M records, OCLC 2009 snapshot")
    save(fig, "worldcat.png")


def main() -> None:
    for draw in (search, summaries, year, lcc, judges, worldcat):
        draw()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
