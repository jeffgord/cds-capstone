"""Does metadata help search find the book, and does imputed metadata win back what missing metadata loses?

Each book is searched the way the app indexes it: a catalog document built by the app's own
format_book() ("Title | Author | Subjects | Classification | Summary") plus chunks of the book's own
words (ToC, intro, conclusion, passages; bge-m3 vectors cached by embed.py). A book's score is its best
document's cosine with the query, as in the API. Only the catalog document changes between conditions:

- real:          the catalog record as it is
- no-X:          field X removed (lcsh, lcc, summary), and none: all three removed
- imputed-X:     field X replaced by a machine-made one (DeepSeek, text only: LCC class, LCSH headings;
                 our summary from summaries.py); imputed-all: all three replaced
Plus two summary-only indexes (no title, no text), to compare the summaries by themselves:
- summary-gutenberg, summary-ours

Queries: known-item query files (one right book each), e.g. sample_eval/seed_eval.jsonl and
metadata/cache/queries_opus.jsonl (query_packets.py). Metrics: Hit@1, Hit@5 and MRR, per query type.

Run: python -m metadata.retrieval   (embeds ~3,500 catalog documents per condition with bge-m3; cached)
"""
import copy
import json
import sys

import numpy as np

from metadata.data import CACHE, ROOT, Books
from metadata.embed import MODELS

sys.path.insert(0, str(ROOT / "embedding"))
from preprocess import format_book  # noqa: E402

OUT = CACHE / "retrieval"
QUERY_FILES = {"seed": ROOT / "sample_eval" / "seed_eval.jsonl", "ours": CACHE / "queries_opus.jsonl",
               "multi": ROOT / "sample_eval" / "all_queries_multilingual.jsonl"}  # each in its book's language
FIELDS = ("lcsh", "lcc", "summary")


def imputed(books: Books) -> dict[str, dict[int, object]]:
    """Machine-made values per book row: DeepSeek's text-only LCC and LCSH, and our summary."""
    out = {f: {} for f in FIELDS}
    row = {int(g): i for i, g in enumerate(books.ids)}
    for path in (CACHE / "llm" / "deepseek_deepseek-v3.2" / "text").glob("*.json"):
        a = json.loads(path.read_text()).get("answer") or {}
        i = row[int(path.stem)]
        letter = str(a.get("lcc") or "").strip().upper()[:1]
        out["lcc"][i] = [letter] if letter.isalpha() else []
        out["lcsh"][i] = [h for h in a.get("lcsh") or [] if isinstance(h, str)]
    for path in (CACHE / "summaries" / "deepseek_deepseek-v3.2").glob("*.json"):
        out["summary"][row[int(path.stem)]] = json.loads(path.read_text()).get("summary") or ""
    return out


def catalog_text(record: dict, removed: set[str], replaced: dict[str, object]) -> str:
    """The app's catalog document with some fields removed or replaced."""
    r = copy.deepcopy(record)
    key = {"lcsh": "topic_subjects", "lcc": "locc", "summary": "description"}
    for f in removed:
        r[key[f]] = [] if f != "summary" else ""
    for f, value in replaced.items():
        r[key[f]] = value
    return format_book(r)


def conditions(books: Books, imp: dict) -> dict[str, list[str] | None]:
    """Catalog document texts per condition (None for a condition whose imputed values aren't ready)."""
    n = range(len(books.ids))
    recs = books.records
    out = {"real": [catalog_text(r, set(), {}) for r in recs],
           "none": [catalog_text(r, set(FIELDS), {}) for r in recs]}
    for f in FIELDS:
        out[f"no-{f}"] = [catalog_text(r, {f}, {}) for r in recs]
        ready = len(imp[f]) == len(recs)
        out[f"imputed-{f}"] = [catalog_text(recs[i], set(), {f: imp[f][i]}) for i in n] if ready else None
    all_ready = all(len(imp[f]) == len(recs) for f in FIELDS)
    out["imputed-all"] = [catalog_text(recs[i], set(), {f: imp[f][i] for f in FIELDS}) for i in n] if all_ready else None
    out["summary-gutenberg"] = [r.get("description") or "" for r in recs]
    out["summary-ours"] = [imp["summary"][i] for i in n] if len(imp["summary"]) == len(recs) else None
    return out


def encode(model, texts: list[str]) -> np.ndarray:
    return model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)


def book_scores(q: np.ndarray, catalog: np.ndarray, chunks: np.ndarray | None, owner: np.ndarray, n: int) -> np.ndarray:
    """Each book's best document score per query (queries x books)."""
    s = q @ catalog.T
    if chunks is not None:
        c = q @ chunks.T
        best = np.full((len(q), n), -np.inf, dtype=np.float32)
        for j in range(len(q)):
            np.maximum.at(best[j], owner, c[j])
        s = np.maximum(s, best)
    return s


def ranks(scores: np.ndarray, target: np.ndarray) -> np.ndarray:
    """1-based rank of the right book for each query."""
    return 1 + (scores > scores[np.arange(len(target)), target][:, None]).sum(1)


def main() -> None:
    from sentence_transformers import SentenceTransformer

    books = Books()
    OUT.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(MODELS["bge-m3"][0], device="mps")
    model.max_seq_length = 512
    chunks = np.load(CACHE / "emb_bge-m3.npy")
    owner, is_summary = np.load(CACHE / "emb_owner.npy"), np.load(CACHE / "emb_is_summary.npy")
    text_chunks, text_owner = chunks[~is_summary], owner[~is_summary]
    row = {int(g): i for i, g in enumerate(books.ids)}
    queries = {}
    for name, path in QUERY_FILES.items():
        if path.exists():
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            queries[name] = [r for r in rows if r["expected_gutenberg_ids"][0] in row]
    qvec = {name: encode(model, [r["query"] for r in rs]) for name, rs in queries.items()}
    results = {}
    for cond, texts in conditions(books, imputed(books)).items():
        if texts is None:
            print("skip", cond, "(imputed values not ready)")
            continue
        path = OUT / f"catalog_{cond}.npy"
        if not path.exists():
            np.save(path, encode(model, texts))
        catalog = np.load(path)
        with_text = not cond.startswith("summary-")
        for name, rs in queries.items():
            target = np.array([row[r["expected_gutenberg_ids"][0]] for r in rs])
            rk = ranks(book_scores(qvec[name], catalog, text_chunks if with_text else None, text_owner, len(books.ids)), target)
            results.setdefault(name, {})[cond] = {"rank": rk.tolist(), "types": [r["query_type"] for r in rs]}
            print(f"{name:5s} {cond:18s} hit@1 {np.mean(rk == 1):.3f} hit@5 {np.mean(rk <= 5):.3f} mrr {np.mean(1 / rk):.3f}")
    (OUT / "ranks.json").write_text(json.dumps(results))


if __name__ == "__main__":
    main()
