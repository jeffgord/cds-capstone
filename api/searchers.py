"""Search backends. A backend turns a query into ranked chunk hits; the API does everything else
(dedupe by book, paging, snippets, cards). To plug in a new index, write a class with `search()` and
`info()` and return it from `load_searcher()`. See api/README.md."""
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass
class ChunkHit:
    """One vector hit. Only gutenberg_id and score are required; the rest makes "Why this book" richer."""
    gutenberg_id: int
    score: float  # higher = closer
    doc_type: str | None = None  # "summary", "passage", or whatever the index calls its chunks
    passage_index: int | None = None  # index into the book's `passages` list, if the chunk is one
    text: str | None = None  # the embedded text, if the index stores it


class Searcher(Protocol):
    """`similarity(query, texts) -> list[float]` is optional: with it, "Why this book" scores each
    sentence and each part of a book against the query with the search model itself."""

    def search(self, query: str, n: int, source_lang: str | None = None) -> list[ChunkHit]:
        """Up to n chunk hits, best first. Several hits per book are fine."""
        ...

    def info(self) -> dict:
        """Shown by /api/health: name, model, index_dir, n_vectors, score_kind."""
        return {
            "searcher": "langchain-faiss",
            "model": self.model_name,
            "index_dir": str(self.index_dir),
            "n_vectors": self.store.index.ntotal,
            "score_kind": "cosine",
            "query_prefix": self.query_prefix or None,
            "centered": self.lang_means is not None,
        }


class LangChainFaissSearcher:
    """Any index saved with LangChain's FAISS.save_local, as long as each Document's metadata has
    `gutenberg_id`. Reads `doc_type` and `passage_index` when they're there (build_index.py
    writes both)."""

    def __init__(self, index_dir: Path, model_name: str, query_prefix: str = ""):
        from langchain_community.vectorstores import FAISS
        from langchain_community.vectorstores.utils import DistanceStrategy
        from langchain_huggingface import HuggingFaceEmbeddings

        self.index_dir = index_dir
        self.model_name = model_name
        self.query_prefix = query_prefix
        embeddings = HuggingFaceEmbeddings(model_name=model_name, encode_kwargs={"normalize_embeddings": True})
        self.embeddings = embeddings
        # The index is a pickle: only load one you built yourself (it's gitignored, so it always is).
        self.store = FAISS.load_local(str(index_dir), embeddings, allow_dangerous_deserialization=True)
        # LangChain returns raw FAISS scores. Inner product is already a similarity; every other strategy
        # (EUCLIDEAN_DISTANCE, and COSINE, which LangChain also stores as IndexFlatL2) returns squared L2,
        # which on unit vectors is 2 - 2*cos, so cos = 1 - d/2.
        self.inner_product = self.store.distance_strategy == DistanceStrategy.MAX_INNER_PRODUCT
        means_path = index_dir / "lang_means.npz"
        self.lang_means = dict(np.load(means_path)) if means_path.exists() else None

    def search(self, query: str, n: int, source_lang: str | None = None) -> list[ChunkHit]:
        n = min(n, self.store.index.ntotal)
        if self.lang_means is not None:
            q = np.array(self.embeddings.embed_query(self.query_prefix + query), dtype="float32")
            if source_lang and source_lang.lower() in self.lang_means:
                q = q - self.lang_means[source_lang.lower()]
            q /= np.linalg.norm(q) + 1e-12
            raw_hits = self.store.similarity_search_with_score_by_vector(q.tolist(), k=n)
        else:
            raw_hits = self.store.similarity_search_with_score(self.query_prefix + query, k=n)

        hits = []
        for doc, raw in raw_hits:
            meta = doc.metadata
            passage_index = meta.get("passage_index")
            hits.append(ChunkHit(
                gutenberg_id=int(meta["gutenberg_id"]),
                score=float(raw) if self.inner_product else 1.0 - float(raw) / 2.0,
                doc_type=meta.get("doc_type"),
                passage_index=passage_index if isinstance(passage_index, int) and passage_index >= 0 else None,
                text=doc.page_content,
            ))
        return hits

    def similarity(self, query: str, texts: list[str]) -> list[float]:
        """Cosine similarity of the query to each text, with the model the index was built with."""
        q = self.embeddings.embed_query(self.query_prefix + query)
        return [sum(a * b for a, b in zip(q, d)) for d in self.embeddings.embed_documents(texts)]

    def info(self) -> dict:
        return {
            "searcher": "langchain-faiss",
            "model": self.model_name,
            "index_dir": str(self.index_dir),
            "n_vectors": self.store.index.ntotal,
            "score_kind": "cosine",
            "query_prefix": self.query_prefix or None,
        }


def load_searcher() -> Searcher:
    """Reads the env vars documented in api/README.md. Raises FileNotFoundError if there's no index."""
    index_dir = Path(os.getenv("SEARCH_INDEX_DIR", "gutenberg_faiss_test"))
    if not index_dir.is_absolute():
        index_dir = ROOT_DIR / index_dir
    if not (index_dir / "index.faiss").exists():
        raise FileNotFoundError(f"No index at {index_dir.name}/. Build it with: python build_index.py")
    return LangChainFaissSearcher(
        index_dir,
        model_name=os.getenv("SEARCH_MODEL", "BAAI/bge-base-en-v1.5"),
        query_prefix=os.getenv("SEARCH_QUERY_PREFIX", ""),
    )


def best_per_book(
    searcher: Searcher,
    query: str,
    n_books: int,
    keep=lambda gutenberg_id: True,
    source_lang: str | None = None,
) -> list[ChunkHit]:
    n_chunks = max(200, n_books * 8)
    while True:
        hits = searcher.search(query, n_chunks, source_lang=source_lang)
        best = {}
        for hit in hits:
            if keep(hit.gutenberg_id) and hit.gutenberg_id not in best:
                best[hit.gutenberg_id] = hit
        if len(best) >= n_books or len(hits) < n_chunks:
            return list(best.values())
        n_chunks *= 2