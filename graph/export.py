"""Exports the graph variants for the UI's graph page (web/graph.html) to web/graph-data/.

- index.json: the books (title, author, cover, LCC main classes, language), class and language names, and
  the variants with their scores from graph/cache/results.json
- {variant}.json: a 2D position and the 10 nearest books (best first) for every book

Positions are t-SNE on that variant's own similarities, so books the variant finds similar sit
together as islands. The LCC network is exported the same way, as the reference to compare against.

Run: python graph/export.py   (after experiments.py; under a minute, mostly the t-SNE layouts)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.manifold import TSNE

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import similarity as S  # noqa: E402
from features import CACHE, load_records, mean_by_owner  # noqa: E402
from metrics import B, Labels  # noqa: E402

OUT = HERE.parent / "web" / "graph-data"
K = 10
# Both multilingual models, with plain cosine and the measure that helped most
SHOWN_MODELS = ("bge-m3", "mpnet-ml")
LANGUAGES = {"en": "English", "de": "German", "fr": "French", "nl": "Dutch", "fi": "Finnish", "it": "Italian",
             "es": "Spanish", "pt": "Portuguese", "zh": "Chinese", "el": "Greek"}
# LCC calls both E and F "History of the Americas"; on a map they need different names. E is America in
# general and the United States as a whole, F is local U.S. history (states, regions, cities), Canada and
# Latin America.
CLASS_NAMES = {"E": "U.S. History", "F": "Local U.S. History, Canada, Latin America"}
MEASURES = {"cosine": "Cosine", "shared neighbours": "Shared neighbors"}


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def pca_start(sim: np.ndarray) -> np.ndarray:
    """Starting positions for t-SNE: the 2 main directions of the similarity matrix (PCA done on the
    similarities, which for cosine equals PCA of the vectors), shrunk the way t-SNE's own PCA start is."""
    centred = sim - sim.mean(0) - sim.mean(1)[:, None] + sim.mean()
    vals, vecs = np.linalg.eigh(centred)
    xy = vecs[:, -2:][:, ::-1] * np.sqrt(np.clip(vals[-2:][::-1], 0, None))
    return xy / xy[:, 0].std().clip(1e-12) * 1e-4


def layout(sim: np.ndarray) -> list[list[int]]:
    """t-SNE on 'how far apart' (the top similarity minus each similarity), scaled to 0..1000. Scaled by
    the 1st to 99th percentile so a few far-off books don't squeeze everything else into the middle.

    It starts from PCA rather than random positions: on 3 runs (bge-m3, cosine) that kept the same share of
    each book's true neighbours (38%), placed classes slightly more faithfully (class links .84 vs .82,
    energy distance .59 vs .56), and gives the same map on every run. UMAP and PaCMAP kept fewer
    neighbours (26% and 21%); see graph/README.md."""
    d = sim.max() - sim
    np.fill_diagonal(d, 0)
    xy = TSNE(2, metric="precomputed", init=pca_start(sim), perplexity=30, random_state=0).fit_transform(d)
    lo, hi = np.percentile(xy, 1, axis=0), np.percentile(xy, 99, axis=0)
    xy = ((xy - lo) / (hi - lo).clip(1e-9)).clip(-0.02, 1.02)
    return np.round(xy * 1000).astype(int).tolist()


def neighbours(sim: np.ndarray) -> list[list[int]]:
    """Each book's K most similar books, most similar first."""
    s = sim.copy()
    np.fill_diagonal(s, -np.inf)
    top = np.argpartition(-s, K, axis=1)[:, :K]
    order = np.argsort(-np.take_along_axis(s, top, axis=1), axis=1)
    return np.take_along_axis(top, order, axis=1).tolist()


def variants(labels: Labels) -> list[dict]:
    """(model, measure, key, similarity) for every variant the page offers: a short list, since the other
    models and measures score within a few points of these (graph/results.md has them all)."""
    owner = np.load(CACHE / "owner.npy")
    n = len(labels.primary)
    out = []
    for short in SHOWN_MODELS:
        cos = S.cosine(mean_by_owner(np.load(CACHE / f"chunks_{short}.npy"), owner, n))
        sims = {"cosine": cos, "shared neighbours": S.shared_neighbours(cos)}
        out += [{"model": short, "measure": m, "key": f"{short} · {m}", "sim": s} for m, s in sims.items()]
    texts = json.loads((CACHE / "texts.json").read_text())
    out.append({"model": "TF-IDF word overlap", "measure": "cosine", "key": "TF-IDF word overlap · cosine",
                "sim": S.tfidf_cosine(texts, owner, n)})
    best = json.loads((CACHE / "results.json").read_text())["best_model"].split(" · ")[0]
    x = mean_by_owner(np.load(CACHE / f"chunks_{best}.npy"), owner, n)
    lcc = S.lcc_similarity(labels.trails)
    # Books with the same call number tie exactly, and t-SNE collapses ties into single dots. For the
    # picture only, a little text similarity spreads them out by content; the neighbour lists stay pure LCC.
    out.append({"model": "LCC", "measure": "shared hierarchy levels", "key": "LCC itself (reference)",
                "sim": lcc, "layout_sim": lcc / lcc.max() + 0.25 * S.cosine(x)})
    return out


def book_list(records: list[dict], labels: Labels) -> list[dict]:
    """What the page's side card shows for a book, built with the API's own card()."""
    outline = B.load_lcc()
    out = []
    for rec, main in zip(records, labels.main):
        c = B.card(rec, outline)
        out.append({"id": int(rec["gutenberg_id"]), "title": c["title"],
                    "author": ", ".join(a["display"] for a in c["authors"][:2]),
                    # The app's own copy, even if this machine lacks it: the server has every cover
                    # (ingestion/download_covers.py), and the page shows a letter when one is missing.
                    "cover": f"/covers/{rec['gutenberg_id']}.jpg", "classes": sorted(main),
                    "lang": rec.get("language") or ""})
    return out


def main() -> None:
    records = load_records()
    labels = Labels([int(r["gutenberg_id"]) for r in records])
    results = json.loads((CACHE / "results.json").read_text())
    scores = results["similarity"] | results["learning"]
    OUT.mkdir(exist_ok=True)
    for old in OUT.glob("*.json"):
        old.unlink()
    listing = []
    for v in variants(labels):
        name = slug(v["key"])
        data = {"pos": layout(v.get("layout_sim", v["sim"])), "nb": neighbours(v["sim"])}
        (OUT / f"{name}.json").write_text(json.dumps(data, separators=(",", ":")))
        listing.append({"file": name, "model": v["model"], "measure": MEASURES.get(v["measure"], v["measure"]),
                        "scores": scores.get(v["key"], {})})
        print("exported", v["key"])
    outline = B.load_lcc()
    classes = {c: CLASS_NAMES.get(c) or B._clean_label((outline.get(c) or {}).get("title") or c)
               for c in sorted({c for m in labels.main for c in m})}
    index = {"books": book_list(records, labels), "classes": classes, "languages": LANGUAGES, "variants": listing,
             "random": results["similarity"]["random"]}  # the floor, for the leaderboard
    (OUT / "index.json").write_text(json.dumps(index, separators=(",", ":"), ensure_ascii=False))


if __name__ == "__main__":
    main()
