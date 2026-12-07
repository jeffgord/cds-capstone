"""Scores every saved prediction and writes metadata/cache/results.json.

Two views: all labelled books (out-of-fold, non-LLM methods only) and the 500-book LLM sample, where
every method is scored on the same books, with 95% bootstrap intervals on the sample.

- LCC: accuracy, macro-F1, balanced accuracy, top-3 accuracy (where a method ranks classes), and
  "any": right if the guess is any of the book's classes (132 books have two or more)
- year: median and mean absolute error, share within 10, 25 and 50 years, share exact. Two golds: the
  title-page year (ingestion), and Gutenberg's "Original Publication" line (books released 2022+)
- headings: P, R and F1 at 1, 3 and 5 and nDCG@5 per book, at the main-heading and full-heading
  level, exact match after normalising case, spacing and a trailing period; plus Chou and Chu's (2022)
  micro/macro P/R/F1 on each method's whole suggested set

Run: python -m metadata.score
"""
import json
import re

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score

from metadata.data import CACHE, Books

N_BOOT = 1000
KS = (1, 3, 5)


def norm(h: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\s*-{2,}\s*", " -- ", h)).strip().rstrip(".").lower()


def original_years(books: Books) -> np.ndarray:
    """The first year in each book's "Original Publication" line, or -9999."""
    path = CACHE / "original_publication.json"
    lines = json.loads(path.read_text()) if path.exists() else {}
    out = np.full(len(books.ids), -9999)
    for i, g in enumerate(books.ids):
        m = re.search(r"\b(1[0-9]{3}|20[0-2][0-9])\b", lines.get(str(g)) or "")
        if m:
            out[i] = int(m.group(1))
    return out


def lcc_metrics(books: Books, pred: np.ndarray, idx: np.ndarray, probs: np.ndarray | None = None) -> dict:
    y = books.lcc[idx]
    out = {"acc": float(np.mean(pred == y)),
           "macro_f1": float(f1_score(y, pred, average="macro", labels=range(len(books.classes)))),
           "balanced_acc": float(balanced_accuracy_score(y, pred)),
           "any": float(np.mean([p >= 0 and books.classes[p] in books.lcc_all[i] for p, i in zip(pred, idx)])),
           "invalid": float(np.mean(pred < 0))}
    if probs is not None:
        top3 = np.argsort(-probs, 1)[:, :3]
        out["top3"] = float(np.mean([t in row for t, row in zip(y, top3)]))
    return out


def year_metrics(gold: np.ndarray, pred: np.ndarray, idx: np.ndarray) -> dict:
    err = np.abs(pred - gold[idx])
    return {"n": int(len(idx)), "median_err": float(np.median(err)), "mean_err": float(np.mean(err)),
            "within_10": float(np.mean(err <= 10)), "within_25": float(np.mean(err <= 25)),
            "within_50": float(np.mean(err <= 50)), "exact": float(np.mean(err == 0))}


def heading_metrics(truth: list[list[str]], guesses: list[list[str]]) -> dict:
    out = {}
    for k in KS:
        p, r = [], []
        for t, g in zip(truth, guesses):
            t, g = {norm(h) for h in t}, [norm(h) for h in (g or [])][:k]
            hit = len(set(g) & t)
            p.append(hit / k)
            r.append(hit / len(t))
        p, r = float(np.mean(p)), float(np.mean(r))
        out[f"p@{k}"], out[f"r@{k}"], out[f"f1@{k}"] = p, r, 2 * p * r / (p + r) if p + r else 0.0
    ndcg = []
    for t, g in zip(truth, guesses):
        t, g = {norm(h) for h in t}, list(dict.fromkeys(norm(h) for h in (g or [])))[:5]
        dcg = sum(1 / np.log2(n + 2) for n, h in enumerate(g) if h in t)
        ideal = sum(1 / np.log2(n + 2) for n in range(min(len(t), 5)))
        ndcg.append(dcg / ideal)
    out["ndcg@5"] = float(np.mean(ndcg))
    out.update(set_metrics(truth, guesses))
    return out


def set_metrics(truth: list[list[str]], guesses: list[list[str]]) -> dict:
    """Chou and Chu's (2022) metrics on the whole suggested set: micro P/R/F1 (counts pooled over books)
    and macro F1 (averaged over headings), so our numbers line up with theirs."""
    tp, n_guess, n_true = 0, 0, 0
    per = {}
    for t, g in zip(truth, guesses):
        t, g = {norm(h) for h in t}, {norm(h) for h in (g or [])}
        tp, n_guess, n_true = tp + len(t & g), n_guess + len(g), n_true + len(t)
        for h in t | g:
            c = per.setdefault(h, [0, 0, 0])
            c[0] += h in t and h in g
            c[1] += h in g
            c[2] += h in t
    p, r = tp / max(n_guess, 1), tp / max(n_true, 1)
    f1s = [2 * c[0] / (c[1] + c[2]) for c in per.values() if c[2]]
    return {"set_micro_p": p, "set_micro_r": r, "set_micro_f1": 2 * p * r / (p + r) if p + r else 0.0,
            "set_macro_f1": float(np.mean(f1s)) if f1s else 0.0, "set_size": n_guess / len(truth)}


def main_of(headings: list[str] | None) -> list[str]:
    return list(dict.fromkeys(h.split("--")[0].strip() for h in headings or []))


def score_all(books: Books, preds: dict, idx_by_task: dict) -> dict:
    """preds: name -> {"lcc": (pred, probs) | None, "year": array | None, "main"/"full": lists | None},
    each aligned with books (rows outside the scored set are ignored)."""
    gold_op = original_years(books)
    res = {}
    for name, p in preds.items():
        r = {}
        if p.get("lcc") is not None:
            pred, probs = p["lcc"]
            idx = idx_by_task["lcc"]
            r["lcc"] = lcc_metrics(books, pred[idx], idx, None if probs is None else probs[idx])
        if p.get("year") is not None:
            idx = idx_by_task["year"]
            r["year_titlepage"] = year_metrics(books.year, p["year"][idx], idx)
            op = np.intersect1d(idx_by_task["all"], np.flatnonzero(gold_op != -9999))
            if len(op):
                r["year_original"] = year_metrics(gold_op, p["year"][op], op)
        for level, truth in (("main", books.main_headings), ("full", books.full_headings)):
            if p.get(level) is not None:
                idx = idx_by_task["headings"]
                r[f"headings_{level}"] = heading_metrics([truth[i] for i in idx], [p[level][i] for i in idx])
        res[name] = r
    return res


def load_heads(books: Books) -> dict:
    """Out-of-fold predictions from heads.py, grouped by method and embedder."""
    preds = {}
    for path in sorted(CACHE.glob("pred_*")):
        task, method, emb = path.stem[5:].split("__")
        entry = preds.setdefault(f"{method} · {emb}", {})
        if task == "lcc":
            probs = np.load(path)
            entry["lcc"] = (probs.argmax(1), probs)
        elif task == "year":
            entry["year"] = np.load(path).astype(float)
        else:
            d = json.loads(path.read_text())
            entry["main"], entry["full"] = d["main"], d["full"] if d["full"][0] is not None else None
    return preds


def load_llm(books: Books) -> dict:
    """Cached LLM answers. Unparseable or out-of-list answers count as wrong; a missing year counts as
    the median title-page year, so every book is scored."""
    preds = {}
    row = {int(g): i for i, g in enumerate(books.ids)}
    fallback = float(np.median(books.year[books.has_year]))
    # raw LLM answers, and the same answers with headings grounded to real LCSH (ground.py)
    # and the headings the model picked from real LCSH candidates (select.py)
    for folder in sorted([*(CACHE / "llm").glob("*/*"), *(CACHE / "grounded").glob("*/*"), *(CACHE / "selected").glob("*/*")]):
        n = len(books.ids)
        lcc, year, full = np.full(n, -1), np.full(n, fallback), [None] * n
        for path in folder.glob("*.json"):
            i = row[int(path.stem)]
            a = json.loads(path.read_text()).get("answer") or {}
            letter = str(a.get("lcc") or "").strip().upper()[:1]
            lcc[i] = books.classes.index(letter) if letter in books.classes else -1
            m = re.search(r"-?\d{1,4}", str(a.get("year") or ""))
            year[i] = float(m.group(0)) if m else fallback
            full[i] = [h for h in a.get("lcsh") or [] if isinstance(h, str)]
        preds[f"LLM {folder.parent.name} · {folder.name}"] = {
            "lcc": (lcc, None), "year": year, "full": full, "main": [main_of(f) for f in full]}
    return preds


def bootstrap(books: Books, p: dict, idx_by_task: dict, task: str, key: str) -> tuple[float, float]:
    """95% interval of one metric over the sample, resampling books."""
    rng = np.random.default_rng(0)
    base = idx_by_task[task.split("_")[0] if task.startswith(("headings", "year")) else task]
    vals = []
    for _ in range(N_BOOT):
        s = rng.choice(base, len(base))
        sub = dict(idx_by_task, **{k: s for k in ("lcc", "year", "headings")})
        vals.append(score_all(books, {"x": p}, sub)["x"][task][key])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> None:
    books = Books()
    allidx = np.arange(len(books.ids))
    full_view = {"all": allidx, "lcc": np.flatnonzero(books.has_lcc), "year": np.flatnonzero(books.has_year),
                 "headings": np.flatnonzero(books.has_headings)}
    s = books.sample
    sample_view = {"all": s, **{k: np.intersect1d(s, v) for k, v in full_view.items() if k != "all"}}
    heads = load_heads(books)
    llm = load_llm(books)
    results = {"all": score_all(books, heads, full_view), "sample": score_all(books, heads | llm, sample_view)}
    (CACHE / "results.json").write_text(json.dumps(results, indent=1))
    print(f"scored {len(heads)} non-LLM and {len(llm)} LLM runs")


if __name__ == "__main__":
    main()
