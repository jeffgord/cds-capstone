"""Evaluate a FAISS index across the full 10x10 (source_lang, target_lang) matrix,
aggregate into monolingual / English-pivot / non-English cross-lingual buckets,
and measure same-language preference bias.
"""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from api.books import load_books, snippet
from api.searchers import best_per_book, load_searcher

DEFAULT_EVAL_PATH = ROOT_DIR / "all_queries_multilingual.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate multilingual FAISS index across source_lang x target_lang pairs."
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        required=True,
        help="Path to the FAISS index directory.",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="HuggingFace embedding model name (e.g., intfloat/multilingual-e5-base).",
    )
    parser.add_argument(
        "--query-prefix",
        type=str,
        default="",
        help='Optional query prefix (pass "query: " for E5 models).',
    )
    parser.add_argument(
        "--eval-path",
        type=Path,
        default=DEFAULT_EVAL_PATH,
        help="Path to unified multilingual queries JSONL.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path for output JSON results.",
    )
    return parser.parse_args()


def render_hit_snippet(record: dict, hit) -> str:
    try:
        return snippet(record, hit.doc_type, hit.passage_index, hit.text)
    except Exception:
        text = getattr(hit, "text", "") or ""
        return text[:300]


def load_eval_queries(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def classify_pair_bucket(source_lang: str, target_lang: str) -> str:
    if source_lang == target_lang:
        return "monolingual"
    if source_lang == "en" or target_lang == "en":
        return "en_cross_lingual"
    return "non_en_cross_lingual"


def evaluate_query(
    searcher,
    books: dict,
    book_langs: dict[int, str],
    row: dict,
    k: int = 10,
) -> dict:
    query = row["query"]
    source_raw = row.get("source_lang") if row.get("source_lang") is not None else row.get("query_lang", "en")
    source_lang = str(source_raw).lower().strip()
    target_lang = str(row.get("target_lang") or "en").lower().strip()
    pair_bucket = classify_pair_bucket(source_lang, target_lang)
    expected_ids = set(row["expected_gutenberg_ids"])

    hits = list(
        best_per_book(
            searcher,
            query,
            k,
            keep=lambda gid: gid in books,
            source_lang=source_lang,
        )[:k]
    )
    returned_ids = [h.gutenberg_id for h in hits]
    returned_langs = [book_langs.get(gid, "unknown") for gid in returned_ids]

    first_rank = None
    winning_hit = None
    for idx, h in enumerate(hits, start=1):
        if h.gutenberg_id in expected_ids:
            first_rank = idx
            winning_hit = h
            break

    hit_at_1 = 1.0 if (first_rank is not None and first_rank <= 1) else 0.0
    hit_at_5 = 1.0 if (first_rank is not None and first_rank <= 5) else 0.0
    hit_at_10 = 1.0 if (first_rank is not None and first_rank <= 10) else 0.0
    mrr_at_10 = (1.0 / first_rank) if first_rank is not None else 0.0

    same_lang_top10 = (
        sum(1 for lang in returned_langs if lang == source_lang) / len(returned_langs)
        if returned_langs
        else 0.0
    )

    top1 = hits[0] if hits else None
    top1_record = books.get(top1.gutenberg_id, {}) if top1 else {}

    return {
        "query_id": row.get("query_id", ""),
        "source_lang": source_lang,
        "target_lang": target_lang,
        "pair_bucket": pair_bucket,
        "query_type": row.get("query_type", "unknown"),
        "query": query,
        "expected_gutenberg_ids": sorted(expected_ids),
        "first_rank": first_rank,
        "hit@1": hit_at_1,
        "hit@5": hit_at_5,
        "hit@10": hit_at_10,
        "mrr@10": mrr_at_10,
        "same_lang_top10_rate": round(same_lang_top10, 4),
        "winning_doc_type": winning_hit.doc_type if winning_hit else None,
        "winning_score": round(float(winning_hit.score), 4) if winning_hit else None,
        "top1_gutenberg_id": top1.gutenberg_id if top1 else None,
        "top1_lang": book_langs.get(top1.gutenberg_id, "unknown") if top1 else None,
        "top1_title": top1_record.get("title", ""),
        "top1_doc_type": top1.doc_type if top1 else None,
        "top1_score": round(float(top1.score), 4) if top1 else None,
        "top1_snippet": render_hit_snippet(top1_record, top1) if top1 else "",
        "returned_top10_ids": returned_ids,
        "returned_top10_langs": returned_langs,
    }


def summarize(results: list[dict], corpus_lang_share: dict[str, float]) -> dict:
    def _agg(subset: list[dict], source_lang: str | None = None) -> dict:
        n = len(subset)
        if n == 0:
            return {"count": 0, "hit@1": 0.0, "hit@5": 0.0, "hit@10": 0.0, "mrr@10": 0.0}
        winning_scores = [r["winning_score"] for r in subset if r["winning_score"] is not None]
        out = {
            "count": n,
            "hit@1": round(sum(r["hit@1"] for r in subset) / n, 4),
            "hit@5": round(sum(r["hit@5"] for r in subset) / n, 4),
            "hit@10": round(sum(r["hit@10"] for r in subset) / n, 4),
            "mrr@10": round(sum(r["mrr@10"] for r in subset) / n, 4),
            "avg_winning_score": round(sum(winning_scores) / len(winning_scores), 4) if winning_scores else None,
        }
        if source_lang is not None:
            same_rate = sum(r["same_lang_top10_rate"] for r in subset) / n
            base_share = corpus_lang_share.get(source_lang, 0.0)
            out["same_lang_top10_rate"] = round(same_rate, 4)
            out["corpus_base_share"] = round(base_share, 4)
            out["same_lang_skew_ratio"] = round(same_rate / base_share, 2) if base_share > 0 else None
        return out

    by_source = defaultdict(list)
    by_target = defaultdict(list)
    by_bucket = defaultdict(list)
    by_type = defaultdict(list)
    matrix_10x10 = defaultdict(lambda: defaultdict(list))

    for r in results:
        s_lang = r["source_lang"]
        t_lang = r["target_lang"]
        by_source[s_lang].append(r)
        by_target[t_lang].append(r)
        by_bucket[r["pair_bucket"]].append(r)
        by_type[r["query_type"]].append(r)
        matrix_10x10[s_lang][t_lang].append(r)

    bucket_order = ["monolingual", "en_cross_lingual", "non_en_cross_lingual"]

    return {
        "overall": _agg(results),
        "by_pair_bucket": {
            b: _agg(by_bucket[b]) for b in bucket_order if b in by_bucket
        },
        "by_source_lang": {
            lang: _agg(rows, source_lang=lang) for lang, rows in sorted(by_source.items())
        },
        "by_target_lang": {
            lang: _agg(rows) for lang, rows in sorted(by_target.items())
        },
        "by_query_type": {
            qtype: _agg(rows) for qtype, rows in sorted(by_type.items())
        },
        "matrix_10x10": {
            s_lang: {
                t_lang: _agg(rows) for t_lang, rows in sorted(targets.items())
            }
            for s_lang, targets in sorted(matrix_10x10.items())
        },
    }


def main() -> None:
    args = parse_args()
    if not args.eval_path.exists():
        raise FileNotFoundError(f"Missing eval file: {args.eval_path}")

    os.environ["SEARCH_INDEX_DIR"] = str(args.index_dir)
    os.environ["SEARCH_MODEL"] = args.model
    os.environ["SEARCH_QUERY_PREFIX"] = args.query_prefix

    queries = load_eval_queries(args.eval_path)
    books = load_books()
    book_langs = {
        gid: str(rec.get("language") or "unknown").lower().strip()
        for gid, rec in books.items()
    }

    total_books = len(book_langs)
    corpus_lang_share = {
        lang: cnt / total_books for lang, cnt in Counter(book_langs.values()).items()
    }
    print(f"Loaded {total_books} books across {len(corpus_lang_share)} languages.", flush=True)

    searcher = load_searcher()
    print("Searcher info:", json.dumps(searcher.info()), flush=True)

    results = [
        evaluate_query(searcher, books, book_langs, row, k=10) for row in queries
    ]
    summary = summarize(results, corpus_lang_share)

    print("\n=== By Pair Bucket ===")
    print(f"{'BUCKET':<24} {'N':>6} {'H@1':>7} {'H@5':>7} {'H@10':>7} {'MRR@10':>8}")
    for bucket, m in summary["by_pair_bucket"].items():
        print(
            f"{bucket:<24} {m['count']:>6} {m['hit@1']:>6.1%} {m['hit@5']:>6.1%} "
            f"{m['hit@10']:>6.1%} {m['mrr@10']:>8.4f}"
        )

    print("\n=== By Source Language (Query Language) ===")
    print(f"{'SRC':<6} {'N':>6} {'H@1':>7} {'H@5':>7} {'H@10':>7} {'MRR@10':>8} {'SAME_L%':>8} {'BASE%':>7} {'SKEW':>6}")
    for lang, m in summary["by_source_lang"].items():
        skew = f"{m['same_lang_skew_ratio']:.2f}x" if m["same_lang_skew_ratio"] is not None else "  N/A"
        print(
            f"{lang:<6} {m['count']:>6} {m['hit@1']:>6.1%} {m['hit@5']:>6.1%} "
            f"{m['hit@10']:>6.1%} {m['mrr@10']:>8.4f} {m['same_lang_top10_rate']:>7.1%} "
            f"{m['corpus_base_share']:>6.1%} {skew:>6}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(
            {"searcher_info": searcher.info(), "summary": summary, "results": results},
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved detailed results to {args.output}")


if __name__ == "__main__":
    main()