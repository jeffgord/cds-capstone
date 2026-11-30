"""Builds book vectors for the graph experiments and caches them in graph/cache/.

Every book in data/books/ (all languages), embedded leak-free: each book's own passages plus Gutenberg's
description, with no title, subjects or class. Saved per model as one vector per chunk plus which book it
belongs to, so the experiments can average them (one vector per book) or compare chunk to chunk.

Both models read all of the collection's languages, so a German and an English book on the same topic can
end up close. English-only models would mostly sort books by language instead.

Run: python graph/features.py   (~15 min on an M1 laptop for both models; cached models are skipped)
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BOOKS_DIR = ROOT / "data" / "books"
CACHE = Path(__file__).resolve().parent / "cache"
MODELS = {  # short name -> Hugging Face model
    "bge-m3": "BAAI/bge-m3",  # the multilingual search index's model
    "mpnet-ml": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
}


def normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


def load_records() -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(BOOKS_DIR.glob("*.json"))]


def book_texts(records: list[dict]) -> tuple[list[str], np.ndarray]:
    """Every chunk of a book's own words, and the row of the book each chunk belongs to."""
    texts, owner = [], []
    for i, r in enumerate(records):
        parts = [p.strip() for p in r.get("passages") or [] if p and p.strip()]
        if (r.get("description") or "").strip():
            parts.append(r["description"].strip())
        parts = parts or [r.get("title") or ""]  # title only when the book has no text at all
        texts += parts
        owner += [i] * len(parts)
    return texts, np.array(owner)


def mean_by_owner(chunks: np.ndarray, owner: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((n, chunks.shape[1]), dtype=np.float32)
    np.add.at(out, owner, chunks)
    return normalize(out)


def embed(model_name: str, texts: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    model.max_seq_length = 256  # chunks are ~400 characters; bge-m3's default 8,192 only wastes memory
    return model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)


def main() -> None:
    records = load_records()
    ids = [int(r["gutenberg_id"]) for r in records]
    CACHE.mkdir(exist_ok=True)
    (CACHE / "ids.json").write_text(json.dumps(ids))
    texts, owner = book_texts(records)
    np.save(CACHE / "owner.npy", owner)
    (CACHE / "texts.json").write_text(json.dumps(texts))  # for the TF-IDF baseline
    for short, name in MODELS.items():
        path = CACHE / f"chunks_{short}.npy"
        if not path.exists():
            np.save(path, embed(name, texts).astype(np.float32))
        print(short, np.load(path).shape)


if __name__ == "__main__":
    main()
