"""Embed the 1,000 English books three ways (metadata, sections, full text) for the retrieval-strategy benchmark.

Every strategy uses the same model and the same chunking (350-token windows, 50 tokens of overlap); they differ
only in which text gets embedded:
  metadata  title, author, subjects, LCC class and Gutenberg's summary (embedding/preprocess.py's format_book)
  sections  metadata + introduction, conclusion, table of contents, index terms and the 6 passages
  fulltext  the book's whole text between Gutenberg's START and END markers, nothing else

Writes evaluation2/cache/{strategy}.npz: one row per chunk (book ID and normalized float16 vector).

Run: python -m evaluation2.embed metadata
     python -m evaluation2.embed sections
     python -m evaluation2.embed fetch      (saves the English full texts to data/raw/full-texts/; on HPC, run it
                                             on the login node, since compute nodes have no internet)
     python -m evaluation2.embed fulltext   (~280k chunks: ~2.5 h on a Mac, minutes on a GPU)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ingestion"))  # ingest.py imports its sibling by bare name
sys.path.insert(0, str(ROOT))
from download_full_texts import FULL_TEXTS, download_text  # noqa: E402
from embedding.preprocess import format_book  # noqa: E402
from ingest import clean, strip_boilerplate  # noqa: E402

MODEL = "BAAI/bge-base-en-v1.5"
WINDOW, OVERLAP = 350, 50
CACHE = Path(__file__).resolve().parent / "cache"


def english_books() -> list[dict]:
    books = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT / "data" / "books").glob("*.json"))]
    return [b for b in books if b["language"] == "en"]


def book_text(gid: int) -> str | None:
    """The book's text without Gutenberg's header and footer, page markers or _italics_, one paragraph per line."""
    raw = download_text(gid)
    body = raw and strip_boilerplate(raw)
    if not body:
        return None
    paras = (" ".join(p.split()) for p in re.split(r"\n\s*\n", clean(body)))
    return "\n".join(p for p in paras if p)


def fields(book: dict, strategy: str) -> list[str]:
    if strategy == "fulltext":
        return [book_text(book["gutenberg_id"]) or ""]
    out = [format_book(book)]
    if strategy == "sections":
        out += [book.get("introduction") or "", book.get("conclusion") or "",
                " ; ".join(book.get("table_of_contents") or []), " ; ".join(book.get("index_terms") or []),
                *(book.get("passages") or [])]
    return [f for f in out if f.strip()]


def chunks(text: str, tokenizer) -> list[str]:
    """350-token windows of `text`, 50 tokens overlapping, cut from the original string so nothing is re-spelled."""
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)["offset_mapping"]
    step = WINDOW - OVERLAP
    return [text[offsets[i][0]:offsets[min(i + WINDOW, len(offsets)) - 1][1]]
            for i in range(0, max(len(offsets) - OVERLAP, 1), step)] if offsets else []


def main() -> None:
    strategy = sys.argv[1] if len(sys.argv) > 1 else ""
    books = english_books()
    if strategy == "fetch":
        FULL_TEXTS.mkdir(parents=True, exist_ok=True)
        for b in tqdm(books, unit="book"):
            path = FULL_TEXTS / f"{b['gutenberg_id']}.txt"
            if not path.exists():
                path.write_text(download_text(b["gutenberg_id"]) or "", encoding="utf-8")
        from sentence_transformers import SentenceTransformer
        SentenceTransformer(MODEL)  # into the Hugging Face cache, for compute nodes without internet
        return
    if strategy not in ("metadata", "sections", "fulltext"):
        sys.exit(__doc__)

    import torch
    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer(MODEL, device=device)
    texts, ids = [], []
    for b in tqdm(books, unit="book", desc="chunking"):
        for f in fields(b, strategy):
            for c in chunks(f, model.tokenizer):
                texts.append(c)
                ids.append(b["gutenberg_id"])
    print(f"{strategy}: {len(texts)} chunks from {len(set(ids))} of {len(books)} books on {device}", file=sys.stderr)
    vecs = model.encode(texts, batch_size=128 if device == "cuda" else 64, normalize_embeddings=True,
                        show_progress_bar=True, convert_to_numpy=True)
    CACHE.mkdir(exist_ok=True)
    np.savez(CACHE / f"{strategy}.npz", ids=np.array(ids, dtype=np.int32), vecs=vecs.astype(np.float16))


if __name__ == "__main__":
    main()
