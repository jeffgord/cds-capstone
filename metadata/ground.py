"""Generate, then ground: makes LLM-written subject headings use real LCSH, without changing their meaning.

Catalogers build a heading from an authorized main heading ("Samoan Islands") plus standard
subdivisions ("-- Description and travel"), so only the main heading needs to exist at LC. For each
heading an LLM wrote:
- if its main heading exists (in LCSH, or as an LC name heading per validity.py), keep it as written;
- else replace only the main heading with the nearest LCSH main heading (bge-m3 cosine), keeping the
  subdivisions, if the match is at least THRESHOLD; otherwise keep the heading as written.
Matching main headings alone matters: comparing whole strings lets the shared subdivisions decide, which
swapped "Samoan Islands -- Description and travel" for "Faroe Islands -- Description and travel".

The threshold is tuned once on dev books (DeepSeek's headings for the ~2,970 books outside the 500-book
test sample), by main-heading F1@5, then applied unchanged to every model on the test books.

Run: python -m metadata.ground [--all]   (the LCSH vectors are cached in metadata/cache/lcsh/; a few minutes)
--all grounds every book, not just the test sample (the threshold is still tuned on DeepSeek's dev books,
so DeepSeek's grounded scores on those books are slightly optimistic).
"""
import gzip
import json
import re
import sys

import numpy as np

from metadata.data import CACHE
from metadata.embed import MODELS

LCSH_DIR = CACHE / "lcsh"
SOURCE = LCSH_DIR / "subjects.skosrdf.nt.gz"  # https://id.loc.gov/download/ (subjects, SKOS, N-Triples)
THRESHOLDS = (0.80, 0.85, 0.90, 0.95)
OUT = CACHE / "grounded"
LABEL = re.compile(r'<http://www\.w3\.org/2004/02/skos/core#prefLabel> "(.*)"@en \.$')


def lcsh_labels() -> list[str]:
    """Every authorized LCSH heading, as LC writes it ("France--History--Revolution, 1789-1799")."""
    path = LCSH_DIR / "labels.json"
    if not path.exists():
        labels = set()
        with gzip.open(SOURCE, "rt", encoding="utf-8") as f:
            for line in f:
                m = LABEL.search(line)
                if m:
                    labels.add(m.group(1).encode().decode("unicode_escape").encode("latin-1").decode("utf-8"))
        path.write_text(json.dumps(sorted(labels), ensure_ascii=False))
    return json.loads(path.read_text())


def spaced(h: str) -> str:
    """Our format: " -- " between subdivisions, as in the book records."""
    return re.sub(r"\s*--\s*", " -- ", h).strip()


def split(h: str) -> tuple[str, str]:
    """Main heading and the subdivisions after it (with their leading " -- ")."""
    parts = spaced(h).split(" -- ", 1)
    return parts[0], (" -- " + parts[1] if len(parts) > 1 else "")


class Vocabulary:
    """LCSH main headings (no subdivisions) with their vectors, and which main headings are real."""

    def __init__(self, model):
        labels = lcsh_labels()
        vecs = np.load(LCSH_DIR / "labels_bge-m3.npy")
        main = [i for i, h in enumerate(labels) if "--" not in h]
        self.mains = [labels[i] for i in main]
        self.vecs = vecs[main].astype(np.float32)
        self.exact = {h.lower() for h in self.mains}
        self.known = json.loads((CACHE / "lc_labels.json").read_text())
        self.model = model

    def is_real(self, main: str) -> bool:
        return main.lower() in self.exact or self.known.get(main, False)

    def nearest(self, mains: list[str], k: int = 1) -> dict[str, list[tuple[str, float]]]:
        """The k nearest LCSH main headings for each main heading, with cosines."""
        out = {}
        for b in range(0, len(mains), 1024):
            batch = mains[b:b + 1024]
            sims = self.model.encode(batch, batch_size=256, normalize_embeddings=True) @ self.vecs.T
            for m, s in zip(batch, sims):
                top = np.argsort(-s)[:k]
                out[m] = [(self.mains[j], float(s[j])) for j in top]
        return out


def ground(answers: dict[str, dict], vocab: Vocabulary, near: dict, t: float) -> dict[str, list[str]]:
    """Each book's headings after grounding at threshold t."""
    out = {}
    for gid, a in answers.items():
        kept = []
        for h in a.get("lcsh") or []:
            if not isinstance(h, str) or not h.strip():
                continue
            main, subs = split(h)
            if not vocab.is_real(main) and near[main][0][1] >= t:
                h = near[main][0][0] + subs
            if spaced(h) not in kept:
                kept.append(spaced(h))
        out[gid] = kept
    return out


def nearest_for(answers: dict, vocab: Vocabulary, k: int = 1) -> dict:
    mains = sorted({split(h)[0] for a in answers.values() for h in a.get("lcsh") or [] if isinstance(h, str) and h.strip()})
    todo = [m for m in mains if not vocab.is_real(m)]
    return vocab.nearest(todo, k) | {m: [(m, 1.0)] for m in mains if vocab.is_real(m)}


def tune(books, vocab: Vocabulary) -> float:
    """Picks the threshold on DEV books only, by main-heading F1@5 (a changed topic scores as a miss)."""
    from metadata.score import heading_metrics
    folder = CACHE / "llm" / "deepseek_deepseek-v3.2" / "text"
    test = {str(books.ids[i]) for i in books.sample}
    row = {str(g): i for i, g in enumerate(books.ids)}
    answers = {p.stem: json.loads(p.read_text()).get("answer") or {} for p in folder.glob("*.json") if p.stem not in test}
    answers = {g: a for g, a in answers.items() if books.main_headings[row[g]]}
    near = nearest_for(answers, vocab)
    scores = {}
    for t in THRESHOLDS:
        g = ground(answers, vocab, near, t)
        mains = [[split(h)[0] for h in v] for v in g.values()]
        scores[t] = heading_metrics([books.main_headings[row[k]] for k in g], mains)["f1@5"]
        print(f"dev ({len(g)} books) threshold {t:.2f}: main-heading F1@5 {scores[t]:.4f}")
    chosen = max(scores, key=lambda t: (scores[t], t))  # ties go to the stricter threshold
    (CACHE / "ground_threshold.json").write_text(json.dumps({"threshold": chosen, "dev_main_f1@5": scores}))
    return chosen


def main() -> None:
    import shutil

    from sentence_transformers import SentenceTransformer

    from metadata.data import Books

    books = Books()
    model = SentenceTransformer(MODELS["bge-m3"][0], device="mps")
    model.max_seq_length = 64
    vocab = Vocabulary(model)
    print(len(vocab.mains), "LCSH main headings")
    t = tune(books, vocab)
    print("threshold", t)
    shutil.rmtree(OUT, ignore_errors=True)
    rows = range(len(books.ids)) if "--all" in sys.argv else books.sample
    test = {str(books.ids[i]) for i in rows}
    for folder in sorted((CACHE / "llm").glob("*/*")):
        answers = {p.stem: json.loads(p.read_text()).get("answer") or {} for p in folder.glob("*.json") if p.stem in test}
        near = nearest_for(answers, vocab)
        out = OUT / f"{folder.parent.name}__grounded" / folder.name
        out.mkdir(parents=True, exist_ok=True)
        grounded = ground(answers, vocab, near, t)
        written = sum(len([h for h in a.get("lcsh") or [] if isinstance(h, str) and h.strip()]) for a in answers.values())
        changed = sum(len(set(map(spaced, [h for h in answers[g].get("lcsh") or [] if isinstance(h, str)])) - set(v)) for g, v in grounded.items())
        for gid, kept in grounded.items():
            (out / f"{gid}.json").write_text(json.dumps({"answer": {**answers[gid], "lcsh": kept}}, ensure_ascii=False))
        print(folder.parent.name, folder.name, f"{changed} of {written} headings changed")


if __name__ == "__main__":
    main()
