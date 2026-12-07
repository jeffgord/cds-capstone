"""LCC subclass (BL, DS, QH...): one level below the main class, the deepest level Gutenberg records.

Same author-grouped folds as heads.py, so no method sees a book by the same author. Every method gives its
3 most likely subclasses, most likely first:
- baseline: the 3 most common subclasses in the training books
- knn:      the 10 most similar books vote, weighted by similarity
- svm:      a linear SVM on the book vector (Chou and Chu's 2022 subclass classifier), ranked by its scores
- sage:     GraphSAGE on the 10-nearest-neighbour book graph, ranked by its probabilities
- LLMs:     llm.py's "subclass" condition (the model lists its 3 most likely subclasses)
Scores, over the books with a subclass: accuracy (first pick), macro-F1, first pick matches any of the book's
subclasses (some books carry two), right subclass in the top 3, and invalid answers (not a real LCC subclass).

Run: python -m metadata.subclass   (a few minutes; GraphSAGE trains once per fold)
"""
import json
import re

import numpy as np
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC

from metadata.data import CACHE, Books
from metadata.embed import book_vectors
from metadata.heads import N_FOLDS, knn_index, mean_adj, train_net
from metadata.llm import subclass_list

EMBEDDER = "bge-m3"
LLMS = {"Claude Haiku 5.5": "anthropic_claude-haiku-5.5", "DeepSeek V3.2": "deepseek_deepseek-v3.2"}


def top3(scores: np.ndarray) -> np.ndarray:
    return np.argsort(-scores, 1)[:, :3]


def local(method: str, x: np.ndarray, y: np.ndarray, labelled: np.ndarray, folds: np.ndarray, adj) -> np.ndarray:
    """Out-of-fold top 3 subclass indices for every book (y = subclass index, -1 where unknown)."""
    out = np.full((len(y), 3), -1)
    n_classes = y.max() + 1
    for k in range(N_FOLDS):
        train, test = np.flatnonzero(labelled & (folds != k)), np.flatnonzero(folds == k)
        if method == "baseline":
            out[test] = np.argsort(-np.bincount(y[train], minlength=n_classes))[:3]
        elif method == "knn":
            nb, sim = knn_index(x, train, test)
            votes = np.zeros((len(test), n_classes))
            for r in range(len(test)):
                np.add.at(votes[r], y[nb[r]], sim[r])
            out[test] = top3(votes)
        elif method == "svm":
            svm = LinearSVC(C=1.0).fit(x[train], y[train])
            out[test] = svm.classes_[top3(svm.decision_function(x[test]))]
        else:
            out[test] = top3(train_net("class", x, np.where(labelled, y, 0), train, adj)[test])
    return out


def llm_answers(books: Books, model: str, codes: list[str]) -> tuple[np.ndarray, np.ndarray] | None:
    """Each book's 3 LLM subclasses as indices into codes (-1: missing or not in our books), and whether
    any of the 3 isn't a real LCC subclass."""
    folder = CACHE / "llm" / model / "subclass"
    if not folder.exists():
        return None
    real = {line.split(":")[0] for line in subclass_list().splitlines()}
    index, row = {c: j for j, c in enumerate(codes)}, {int(g): i for i, g in enumerate(books.ids)}
    out, invalid = np.full((len(books.ids), 3), -1), np.zeros(len(books.ids), bool)
    for path in folder.glob("*.json"):
        answer = (json.loads(path.read_text()).get("answer") or {}).get("subclass") or []
        picks = [str(a).strip().upper() for a in (answer if isinstance(answer, list) else [answer])][:3]
        i = row[int(path.stem)]
        out[i, :len(picks)] = [index.get(p, -1) for p in picks]
        invalid[i] = not picks or any(p not in real for p in picks)
    return out, invalid


def all_subclasses(books: Books, codes: list[str]) -> list[set[int]]:
    """Every subclass a book's record lists (letters of each call number, e.g. F3401 -> F)."""
    index = {c: j for j, c in enumerate(codes)}
    return [{index[m.group(0)] for code in r.get("locc") or [] if (m := re.match(r"[A-Z]+", code)) and m.group(0) in index}
            for r in books.records]


def scores(pred: np.ndarray, y: np.ndarray, rows: np.ndarray, every: list[set[int]], invalid: np.ndarray | None) -> dict:
    p, t = pred[rows], y[rows]
    return {"n": int(len(rows)), "accuracy": float(np.mean(p[:, 0] == t)),
            "macro_f1": float(f1_score(t, p[:, 0], average="macro", labels=np.unique(t))),
            "matches_any": float(np.mean([p_[0] in every[i] for p_, i in zip(p, rows)])),
            "top3": float(np.mean([t_ in p_ for p_, t_ in zip(p, t)])),
            "invalid": float(invalid[rows].mean()) if invalid is not None else 0.0}


def main() -> None:
    books = Books()
    codes = sorted(set(books.subclass) - {""})
    y = np.array([codes.index(s) if s else -1 for s in books.subclass])
    labelled = y >= 0
    rows = np.flatnonzero(labelled)
    every = all_subclasses(books, codes)
    x = book_vectors(EMBEDDER, books)
    adj = mean_adj(x)
    results = {}
    for method in ("baseline", "knn", "svm", "sage"):
        results[method] = scores(local(method, x, y, labelled, books.fold, adj if method == "sage" else None), y, rows, every, None)
    for name, model in LLMS.items():
        got = llm_answers(books, model, codes)
        if got is not None:
            results[name] = scores(got[0], y, rows, every, got[1])
    (CACHE / "subclass_scores.json").write_text(json.dumps(results, indent=1))
    for name, r in results.items():
        print(f"{name:18s}", {m: round(v, 3) for m, v in r.items()})


if __name__ == "__main__":
    main()
