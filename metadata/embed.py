"""Embeds every book's own words (and, separately, its summary) with each multilingual model.

Each section (ToC, introduction, conclusion, each passage) is one chunk, cut to MAX_CHARS; a book's
vector is the mean of its chunks. The summary is its own chunk kind, used only in the ablation.

"bge-m3-masked" embeds the date-masked text with bge-m3, for the year task.

Run: python -m metadata.embed [names]   (about 20-40 min per model on an M1 Max; cached in metadata/cache/)
"""
import json
import sys

import numpy as np

from metadata.data import CACHE, Books, book_parts

MAX_CHARS = 1200  # ~256 tokens; longer text is cut by the models anyway
# short name: (model, prefix the model card asks for on symmetric tasks like classification)
MODELS = {
    "bge-m3": ("BAAI/bge-m3", ""),
    "mpnet-ml": ("sentence-transformers/paraphrase-multilingual-mpnet-base-v2", ""),
    "e5-large": ("intfloat/multilingual-e5-large", "query: "),
    "qwen3-emb": ("Qwen/Qwen3-Embedding-0.6B", ""),
}


def chunks(books: Books, masked: bool = False) -> tuple[list[str], np.ndarray, np.ndarray]:
    """All chunk texts, the row of the book each belongs to, and whether it is the summary."""
    texts, owner, is_summary = [], [], []
    for i, r in enumerate(books.records):
        parts = list(book_parts(r, masked).values()) or [r.get("title") or ""]  # 2 books have no text at all
        summary = (r.get("description") or "").strip()
        for t, s in [(p, False) for p in parts] + ([(summary, True)] if summary else []):
            texts.append(t[:MAX_CHARS])
            owner.append(i)
            is_summary.append(s)
    return texts, np.array(owner), np.array(is_summary)


def book_vectors(short: str, books: Books, summary: bool = False) -> np.ndarray:
    """Mean chunk vector per book, from the book's text (or from its summary only), unit length."""
    x = np.load(CACHE / f"emb_{short}.npy")
    owner, is_summary = np.load(CACHE / "emb_owner.npy"), np.load(CACHE / "emb_is_summary.npy")
    keep = is_summary if summary else ~is_summary
    out = np.zeros((len(books.ids), x.shape[1]), np.float32)
    np.add.at(out, owner[keep], x[keep])
    return out / np.linalg.norm(out, axis=1, keepdims=True).clip(1e-12)


def main(names: list[str]) -> None:
    from sentence_transformers import SentenceTransformer

    books = Books()
    texts, owner, is_summary = chunks(books)
    CACHE.mkdir(exist_ok=True)
    np.save(CACHE / "emb_owner.npy", owner)
    np.save(CACHE / "emb_is_summary.npy", is_summary)
    (CACHE / "emb_texts.json").write_text(json.dumps(texts, ensure_ascii=False))  # for TF-IDF
    print(len(texts), "chunks")
    for short in names:
        path = CACHE / f"emb_{short}.npy"
        if path.exists():
            continue
        name, prefix = MODELS[short.removesuffix("-masked")]
        model = SentenceTransformer(name, device="mps")
        model.max_seq_length = 256
        todo = chunks(books, masked=True)[0] if short.endswith("-masked") else texts
        x = model.encode([prefix + t for t in todo], batch_size=32, normalize_embeddings=True,
                         show_progress_bar=True)
        np.save(path, x.astype(np.float32))
        print(short, x.shape)


if __name__ == "__main__":
    main(sys.argv[1:] or list(MODELS))
