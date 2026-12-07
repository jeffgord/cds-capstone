"""The analyses around the main tables: per language, confusions, the undated books, confidence and
agreement, combining methods, errors by era, prompt sensitivity, the date filter's gain, suspected
catalog errors, tokens, the contamination slice, the three query sets, and worked examples.

Everything here reuses saved outputs (no new model calls). Combination weights are picked by 5-fold
cross-validation inside the 500 test books, so a weight is never scored on the books it was picked on.

Run: python -m metadata.analysis   (after score.py's inputs exist; writes metadata/cache/analysis.json)
"""
import itertools
import json
import re
from collections import Counter

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold

from metadata.data import CACHE, ROOT, Books, author_dates
from metadata.score import heading_metrics, load_heads, load_llm, norm, original_years

LLMS = {"DeepSeek V3.2": "deepseek_deepseek-v3.2", "Claude Haiku 5.5": "anthropic_claude-haiku-5.5",
        "Qwen3-32B": "qwen_qwen3-32b"}
BEST_HEAD = "linear · bge-m3"  # the strongest embedding method on LCC; picked from results.json
ERAS = [(-9999, 1799, "before 1800"), (1800, 1849, "1800-1849"), (1850, 1899, "1850-1899"),
        (1900, 1929, "1900-1929"), (1930, 9999, "1930 and later")]


def llm(preds, model, cond="text"):
    return preds[f"LLM {LLMS[model]} · {cond}"]


def year_err(books, pred, idx):
    return np.abs(pred[idx] - books.year[idx])


def summary_stats(err):
    return {"n": int(len(err)), "median_err": float(np.median(err)) if len(err) else None,
            "within_10": float(np.mean(err <= 10)) if len(err) else None}


def per_language(books, methods, sample):
    """LCC accuracy, year error and heading F1@5 per language, on the test sample."""
    out = {}
    for lang in sorted(set(books.lang)):
        s = sample[books.lang[sample] == lang]
        row = {"books": int(len(s))}
        for name, p in methods.items():
            r = {}
            i = s[books.has_lcc[s]]
            if p.get("lcc") is not None and len(i):
                r["lcc_acc"] = float(np.mean(p["lcc"][0][i] == books.lcc[i]))
            i = s[books.has_year[s]]
            if p.get("year") is not None and len(i):
                r["year"] = summary_stats(year_err(books, p["year"], i))
            i = s[books.has_headings[s]]
            if p.get("main") is not None and len(i):
                r["main_f1@5"] = heading_metrics([books.main_headings[j] for j in i], [p["main"][j] for j in i])["f1@5"]
            row[name] = r
        out[lang] = row
    return out


def confusions(books, pred, idx, top=12):
    pairs = Counter((books.classes[t], books.classes[p] if p >= 0 else "invalid")
                    for t, p in zip(books.lcc[idx], pred[idx]) if t != p)
    return [{"true": t, "predicted": p, "books": n} for (t, p), n in pairs.most_common(top)]


def era_bucket(years):
    out = np.full(len(years), "", dtype=object)
    for lo, hi, name in ERAS:
        out[(years >= lo) & (years <= hi)] = name
    return out


def undated_books(books, methods, sample):
    """How the undated books differ, and test-book scores reweighted to look like them (language x
    author era). Chinese has no dated books at all, so it can't be reweighted: reported separately."""
    undated = ~books.has_year
    death = np.array([(author_dates(a)[1] if a else None) or -1 for a in books.author])
    era = np.select([death < 0, death < 1700, death < 1800, death < 1900], ["unknown", "<1700", "1700s", "1800s"], "1900+")
    cell = np.char.add(books.lang.astype(str), "|" + era.astype(str))

    def share(m, key):
        c = Counter(key[m])
        return {k: round(v / m.sum(), 3) for k, v in c.most_common()}

    test = sample[books.has_year[sample]]
    target = Counter(cell[undated])
    have = Counter(cell[test])
    w = np.array([target[c] / undated.sum() / (have[c] / len(test)) for c in cell[test]])
    rew = {}
    for name, p in methods.items():
        if p.get("year") is None:
            continue
        e = year_err(books, p["year"], test)
        order = np.argsort(e)
        cum = np.cumsum(w[order]) / w.sum()
        rew[name] = {"plain_median_err": float(np.median(e)),
                     "reweighted_median_err": float(e[order][np.searchsorted(cum, 0.5)]),
                     "plain_within_10": float(np.mean(e <= 10)),
                     "reweighted_within_10": float(np.sum(w * (e <= 10)) / w.sum())}
    unsupported = sum(v for c, v in target.items() if have[c] == 0)
    return {"undated": int(undated.sum()), "language_undated": share(undated, books.lang),
            "language_dated": share(books.has_year, books.lang),
            "author_era_undated": share(undated, era), "author_era_dated": share(books.has_year, era),
            "undated_share_with_no_dated_lookalike": round(unsupported / undated.sum(), 3),
            "reweighted": rew}


def coverage_curve(correct, confidence, steps=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3)):
    """Accept only the most confident share of predictions: how accurate is that share?"""
    order = np.argsort(-confidence)
    return [{"accepted": s, "accuracy": float(np.mean(correct[order][: max(1, int(s * len(order)))]))} for s in steps]


def agreement(books, preds, heads, sample):
    """When should a cataloger trust a prediction? Model confidence and agreement between models."""
    i = sample[books.has_lcc[sample]]
    votes = np.stack([llm(preds, m)["lcc"][0][i] for m in LLMS])
    truth = books.lcc[i]
    same = (votes == votes[0]).all(0)
    two = np.array([max(Counter(v).values()) >= 2 for v in votes.T])
    majority = np.array([Counter(v).most_common(1)[0][0] for v in votes.T])
    knn = heads["knn · bge-m3"]["lcc"][0][i]
    out = {"lcc_llm_agreement": {
        "all_3_agree": {"share": float(same.mean()), "accuracy": float(np.mean(votes[0][same] == truth[same]))},
        "exactly_2_agree": {"share": float((two & ~same).mean()),
                            "majority_accuracy": float(np.mean(majority[two & ~same] == truth[two & ~same]))},
        "all_differ": {"share": float((~two).mean()),
                       "deepseek_accuracy": float(np.mean(votes[0][~two] == truth[~two]))},
        "3_llms_and_knn_agree": {"share": float((same & (knn == votes[0])).mean()),
                                 "accuracy": float(np.mean(votes[0][same & (knn == votes[0])] == truth[same & (knn == votes[0])]))}}}
    probs = heads[BEST_HEAD]["lcc"][1]
    a = np.flatnonzero(books.has_lcc)
    out["lcc_confidence_curve_" + BEST_HEAD] = coverage_curve(probs[a].argmax(1) == books.lcc[a], probs[a].max(1))
    j = sample[books.has_year[sample]]
    years = np.stack([llm(preds, m)["year"][j] for m in LLMS])
    spread = years.max(0) - years.min(0)
    err = np.abs(np.median(years, 0) - books.year[j])
    out["year_llm_spread"] = [{"spread": name, "share": float(m.mean()), "within_10": float(np.mean(err[m] <= 10)),
                               "median_err": float(np.median(err[m])) if m.any() else None}
                              for name, m in (("models within 5 years of each other", spread <= 5),
                                              ("6 to 25 years apart", (spread > 5) & (spread <= 25)),
                                              ("more than 25 years apart", spread > 25))]
    return out


def tuned(cands, score_fn, n, higher=True):
    """5-fold CV inside the sample: pick the candidate best on 4 folds, score it on the 5th."""
    per_book = np.zeros(n, dtype=object)
    picks = []
    for tr, te in KFold(5, shuffle=True, random_state=0).split(np.arange(n)):
        best = (max if higher else min)(cands, key=lambda c: score_fn(c, tr))
        picks.append(best)
        per_book[te] = [(best, k) for k in te]
    return picks, per_book


def combinations(books, preds, heads, sample):
    """Votes, averages and weighted mixes of methods, weights picked by cross-validation."""
    out = {}
    # LCC: weighted class votes from the 3 LLMs plus the embedding classifier's probabilities
    i = sample[books.has_lcc[sample]]
    k = len(books.classes)
    srcs = [np.eye(k)[np.clip(llm(preds, m)["lcc"][0][i], 0, None)] * (llm(preds, m)["lcc"][0][i] >= 0)[:, None] for m in LLMS]
    srcs.append(heads[BEST_HEAD]["lcc"][1][i])
    truth = books.lcc[i]
    grid = [w for w in itertools.product((0, 0.5, 1, 2), repeat=4) if any(w)]

    def lcc_pred(w, rows):
        return sum(wi * s[rows] for wi, s in zip(w, srcs)).argmax(1)

    def lcc_score(w, rows):
        return f1_score(truth[rows], lcc_pred(w, rows), average="macro", labels=range(k))

    pred = np.empty(len(i), int)
    picks = []
    for tr, te in KFold(5, shuffle=True, random_state=0).split(i):
        w = max(grid, key=lambda w: lcc_score(w, tr))
        picks.append(w)
        pred[te] = lcc_pred(w, te)
    names = [*LLMS, "embedding classifier"]
    out["lcc"] = {"majority_vote_of_3_llms": {"acc": float(np.mean(lcc_pred((1, 1, 1, 0), np.arange(len(i))) == truth)),
                                              "macro_f1": float(lcc_score((1, 1, 1, 0), np.arange(len(i))))},
                  "tuned_mix": {"acc": float(np.mean(pred == truth)),
                                "macro_f1": float(f1_score(truth, pred, average="macro", labels=range(k))),
                                "weights_per_fold": [dict(zip(names, w)) for w in picks]}}
    # Year: weighted mean of the 3 LLMs, the author rule and the best embedding regressor
    j = sample[books.has_year[sample]]
    ys = [llm(preds, m)["year"][j] for m in LLMS] + [heads["author · none"]["year"][j], heads["linear · bge-m3"]["year"][j]]
    gold = books.year[j]
    ygrid = [w for w in itertools.product((0, 1, 2), repeat=5) if any(w)]

    def y_pred(w, rows):
        return sum(wi * y[rows] for wi, y in zip(w, ys)) / sum(w)

    def y_score(w, rows):
        return -np.median(np.abs(y_pred(w, rows) - gold[rows]))

    yp = np.empty(len(j))
    ypicks = []
    for tr, te in KFold(5, shuffle=True, random_state=0).split(j):
        w = max(ygrid, key=lambda w: y_score(w, tr))
        ypicks.append(w)
        yp[te] = y_pred(w, te)
    med3 = np.median(np.stack(ys[:3]), 0)
    ynames = [*LLMS, "author dates", "embedding regressor"]
    out["year"] = {"median_of_3_llms": summary_stats(np.abs(med3 - gold)),
                   "tuned_mix": {**summary_stats(np.abs(yp - gold)), "weights_per_fold": [dict(zip(ynames, w)) for w in ypicks]}}
    # Headings (main level): weighted reciprocal-rank fusion of ranked lists
    h = sample[books.has_headings[sample]]
    lists = {**{m: llm(preds, m)["main"] for m in LLMS}, "kNN (bge-m3)": heads["knn · bge-m3"]["main"],
             "Chou-Chu (bge-m3)": heads["chou-chu · bge-m3"]["main"]}
    hn = list(lists)
    hgrid = [w for w in itertools.product((0, 1, 2), repeat=len(hn)) if any(w)]

    def fuse(w, rows):
        res = []
        for r in rows:
            sc = Counter()
            for wi, name in zip(w, hn):
                for rank, x in enumerate((lists[name][h[r]] or [])[:10]):
                    sc[norm(x)] += wi / (rank + 1)
            res.append([x for x, _ in sc.most_common(5)])
        return res

    def h_score(w, rows):
        return heading_metrics([books.main_headings[h[r]] for r in rows], fuse(w, rows))["f1@5"]

    hp = [None] * len(h)
    hpicks = []
    for tr, te in KFold(5, shuffle=True, random_state=0).split(h):
        w = max(hgrid, key=lambda w: h_score(w, tr))
        hpicks.append(w)
        for r, x in zip(te, fuse(w, te)):
            hp[r] = x
    truth_h = [books.main_headings[x] for x in h]
    out["headings_main"] = {"equal_fusion_of_all": heading_metrics(truth_h, fuse((1,) * len(hn), range(len(h)))),
                            "tuned_fusion": {**heading_metrics(truth_h, hp), "weights_per_fold": [dict(zip(hn, w)) for w in hpicks]}}
    return out


def by_era(books, methods, sample):
    j = sample[books.has_year[sample]]
    eras = era_bucket(books.year[j])
    out = {}
    for lo, hi, name in ERAS:
        m = eras == name
        row = {"books": int(m.sum())}
        for mname, p in methods.items():
            r = {}
            if p.get("year") is not None and m.any():
                r["year"] = summary_stats(year_err(books, p["year"], j[m]))
            if p.get("lcc") is not None and m.any():
                jj = j[m][books.has_lcc[j[m]]]
                r["lcc_acc"] = float(np.mean(p["lcc"][0][jj] == books.lcc[jj])) if len(jj) else None
            row[mname] = r
        out[name] = row
    return out


def prompt_sensitivity(books, preds, sample):
    out = {}
    for model, folder in LLMS.items():
        key = f"LLM {folder} · text-alt"
        if key not in preds:
            continue
        alt, base = preds[key], preds[f"LLM {folder} · text"]
        rows = np.array(sorted(r for r in sample if (CACHE / "llm" / folder / "text-alt" / f"{books.ids[r]}.json").exists()))
        lc = rows[books.has_lcc[rows]]
        yr = rows[books.has_year[rows]]
        hd = rows[books.has_headings[rows]]
        jac = [len({norm(x) for x in base["main"][r]} & {norm(x) for x in alt["main"][r]}) /
               max(1, len({norm(x) for x in base["main"][r]} | {norm(x) for x in alt["main"][r]})) for r in hd]
        out[model] = {
            "books": int(len(rows)),
            "same_lcc_answer": float(np.mean(base["lcc"][0][lc] == alt["lcc"][0][lc])),
            "lcc_acc": {"original": float(np.mean(base["lcc"][0][lc] == books.lcc[lc])), "reworded": float(np.mean(alt["lcc"][0][lc] == books.lcc[lc]))},
            "same_year_answer": float(np.mean(base["year"][yr] == alt["year"][yr])),
            "year_median_err": {"original": float(np.median(year_err(books, base["year"], yr))), "reworded": float(np.median(year_err(books, alt["year"], yr)))},
            "main_heading_overlap": float(np.mean(jac)),
            "main_f1@5": {"original": heading_metrics([books.main_headings[r] for r in hd], [base["main"][r] for r in hd])["f1@5"],
                          "reworded": heading_metrics([books.main_headings[r] for r in hd], [alt["main"][r] for r in hd])["f1@5"]}}
    return out


def date_filter_gain(books, preds, sample):
    """What the app's date filter gains: undated books (no year at all) that get a year, and how often a
    predicted year lands in the right decade on test books."""
    none = np.array([not r.get("published_year") for r in books.records])
    ds = preds["LLM deepseek_deepseek-v3.2 · text"]["year"]
    files = {int(p.stem) for p in (CACHE / "llm" / "deepseek_deepseek-v3.2" / "text").glob("*.json")}
    got = np.array([int(g) in files for g in books.ids]) & none
    j = sample[books.has_year[sample]]
    out = {"books_without_any_year": int(none.sum()), "filled_by_deepseek_text": int(got.sum()),
           "decade_histogram_of_filled": dict(sorted(Counter(int(y // 10 * 10) for y in ds[got]).items()))}
    for model in LLMS:
        y = llm(preds, model)["year"]
        out[f"right_decade_on_test_{model}"] = float(np.mean(y[j] // 10 == books.year[j] // 10))
    return out


def suspected_catalog_errors(books, preds, heads, sample):
    """Test books where all 3 LLMs and the kNN vote agree on a class the catalog doesn't have."""
    rows = []
    for r in sample[books.has_lcc[sample]]:
        v = {llm(preds, m)["lcc"][0][r] for m in LLMS} | {heads["knn · bge-m3"]["lcc"][0][r]}
        if len(v) == 1 and (c := v.pop()) >= 0 and books.classes[c] not in books.lcc_all[r]:
            rec = books.records[r]
            rows.append({"id": int(books.ids[r]), "title": rec.get("title"), "language": books.lang[r],
                         "catalog": sorted(books.lcc_all[r]), "catalog_codes": rec.get("locc"), "all_methods_say": books.classes[c],
                         "lcsh": books.full_headings[r][:3]})
    return {"count": len(rows), "of": int(books.has_lcc[sample].sum()), "books": rows}


def tokens(books):
    """Tokens per book per LLM run (from the API's own counts) and per embedding pass (tokenizer counts)."""
    out = {}
    for folder in sorted((CACHE / "llm").glob("*/*")):
        u = [json.loads(p.read_text()).get("usage") or {} for p in folder.glob("*.json")]
        u = [x for x in u if x]
        if u:
            out[f"{folder.parent.name} · {folder.name}"] = {
                "calls": len(u), "median_prompt_tokens": float(np.median([x.get("prompt_tokens", 0) for x in u])),
                "median_completion_tokens": float(np.median([x.get("completion_tokens", 0) for x in u])),
                "total_tokens": int(sum(x.get("total_tokens", 0) for x in u)),
                "cost_usd": float(sum(x.get("cost") or 0 for x in u))}
    for name, root in (("summaries", CACHE / "summaries"), ("momen", CACHE / "momen"), ("select", CACHE / "selected")):
        for folder in sorted(root.glob("*")):
            u = [json.loads(p.read_text()).get("usage") or {} for p in folder.rglob("*.json")]
            u = [x for x in u if x]
            if u:
                out[f"{name} · {folder.name}"] = {
                    "calls": len(u), "median_prompt_tokens": float(np.median([x.get("prompt_tokens", 0) for x in u])),
                    "median_completion_tokens": float(np.median([x.get("completion_tokens", 0) for x in u])),
                    "total_tokens": int(sum(x.get("total_tokens", 0) for x in u)),
                    "cost_usd": float(sum(x.get("cost") or 0 for x in u))}
    from transformers import AutoTokenizer

    texts = json.loads((CACHE / "emb_texts.json").read_text())
    owner = np.load(CACHE / "emb_owner.npy")
    tok = AutoTokenizer.from_pretrained("BAAI/bge-m3")
    n = np.array([min(256, len(t)) for t in tok(texts, add_special_tokens=True)["input_ids"]])
    per_book = np.bincount(owner, weights=n)
    out["embedding (bge-m3), per book"] = {"median_tokens": float(np.median(per_book)), "total_tokens": int(n.sum())}
    return out


def contamination(books, preds, sample):
    """Books released on Gutenberg in 2025 or later vs earlier (newer than much of the models' data)."""
    new = np.array([(r.get("issued") or "")[:4] >= "2025" for r in books.records])
    out = {}
    for model in LLMS:
        for cond in ("text", "title"):
            p = llm(preds, model, cond)
            row = {}
            for name, m in (("released 2025+", new), ("released before 2025", ~new)):
                i = sample[m[sample] & books.has_lcc[sample]]
                j = sample[m[sample] & books.has_year[sample]]
                row[name] = {"books": int(len(i)), "lcc_acc": float(np.mean(p["lcc"][0][i] == books.lcc[i])),
                             "year": summary_stats(year_err(books, p["year"], j))}
            out[f"{model} · {cond}"] = row
    return out


def search_sets():
    """Search results on the app's seed queries, ours, and both together, with paired tests vs the real catalog
    (overall and per query type). Detail ("passage") queries are left out: only the book's text answers them."""
    r = json.loads((CACHE / "retrieval" / "ranks.json").read_text())

    def ranks(sets, c):
        rk = np.concatenate([r[s][c]["rank"] for s in sets])
        types = np.array(sum((r[s][c]["types"] for s in sets), []))
        return rk[types != "passage"], types[types != "passage"]

    def test(a, b):
        return float(wilcoxon(1 / a, 1 / b).pvalue) if (a != b).any() else 1.0

    out = {}
    for name in ("seed", "ours", "both", "multi"):
        sets = ["seed", "ours"] if name == "both" else [name]
        real, types = ranks(sets, "real")
        rows = {}
        for c in r[sets[0]]:
            rk, _ = ranks(sets, c)
            base = ranks(sets, "summary-gutenberg")[0] if c == "summary-ours" else real
            rows[c] = {"queries": int(len(rk)), "hit@1": float(np.mean(rk == 1)), "hit@5": float(np.mean(rk <= 5)),
                       "mrr": float(np.mean(1 / rk)), "by_type": {}}
            if c != "real" and c != "summary-gutenberg":
                rows[c]["p"] = test(base, rk)  # vs real; summary-ours vs summary-gutenberg
            for t in sorted(set(types)):
                m = types == t
                rows[c]["by_type"][t] = {"n": int(m.sum()), "mrr": float(np.mean(1 / rk[m]))}
                if "p" in rows[c]:
                    rows[c]["by_type"][t]["p"] = test(base[m], rk[m])
        out[name] = rows
    out["multi_by_language"] = multi_by_language(r)
    return out


def multi_by_language(r: dict) -> dict:
    """The multilingual query set (each query in its book's language) per language: catalog card current,
    removed and filled, and each summary searched alone, with paired tests. Detail queries left out."""
    langs = [json.loads(line)["source_lang"] for line in (ROOT / "sample_eval" / "all_queries_multilingual.jsonl").read_text().splitlines() if line.strip()]
    langs, types = np.array(langs), np.array(r["multi"]["real"]["types"])
    rank = {c: np.array(v["rank"]) for c, v in r["multi"].items()}
    out = {}
    for lang in ["all", "non-English", *sorted(set(langs))]:
        m = (types != "passage") & ((langs != "en") if lang == "non-English" else (langs == lang) if lang != "all" else True)
        mrr = {c: float(np.mean(1 / rank[c][m])) for c in ("real", "none", "imputed-all", "summary-gutenberg", "summary-ours")}
        test = lambda a, b: float(wilcoxon(1 / rank[a][m], 1 / rank[b][m]).pvalue) if (rank[a][m] != rank[b][m]).any() else 1.0
        out[lang] = {"queries": int(m.sum()), "mrr": mrr, "p_filled_vs_real": test("real", "imputed-all"),
                     "p_summary_ours_vs_gutenberg": test("summary-gutenberg", "summary-ours")}
    return out


def main() -> None:
    books = Books()
    sample = books.sample
    preds = load_llm(books)
    heads = load_heads(books)
    methods = {**{f"{m} (text)": llm(preds, m) for m in LLMS}, "kNN (bge-m3)": heads["knn · bge-m3"],
               "embedding classifier/regressor (bge-m3)": heads["linear · bge-m3"],
               "author dates": heads["author · none"]}
    res = {
        "per_language": per_language(books, methods, sample),
        "confusions": {"DeepSeek V3.2 (text)": confusions(books, llm(preds, "DeepSeek V3.2")["lcc"][0], sample[books.has_lcc[sample]]),
                       "embedding classifier (bge-m3)": confusions(books, heads[BEST_HEAD]["lcc"][0], sample[books.has_lcc[sample]])},
        "undated_books": undated_books(books, methods, sample),
        "agreement": agreement(books, preds, heads, sample),
        "combinations": combinations(books, preds, heads, sample),
        "by_era": by_era(books, methods, sample),
        "prompt_sensitivity": prompt_sensitivity(books, preds, sample),
        "date_filter_gain": date_filter_gain(books, preds, sample),
        "suspected_catalog_errors": suspected_catalog_errors(books, preds, heads, sample),
        "contamination": contamination(books, preds, sample),
        "search_sets": search_sets(),
        "tokens": tokens(books),
        "original_publication_books": int((original_years(books) != -9999).sum()),
    }
    (CACHE / "analysis.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    print("wrote analysis.json")


if __name__ == "__main__":
    main()
