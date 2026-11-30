"""Build a cosine-similarity FAISS index for Project Gutenberg books by variant.

Supports three document variants (`baseline`, `sections`, and `fulltext`) from
`data/books`, routing `sections` and `fulltext` to `$SCRATCH` by default while
`baseline` writes to `gutenberg_faiss_test`, using `BAAI/bge-base-en-v1.5`
with normalized embeddings.

Examples:
    python build_index.py --variant baseline
    python build_index.py --variant sections --limit 50
    python build_index.py --variant fulltext --index-dir /scratch/$USER/gutenberg_faiss_fulltext
"""

import argparse
from pathlib import Path
import os

from embedding.create_embed_document import build_documents
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.faiss import DistanceStrategy
from langchain_huggingface import HuggingFaceEmbeddings

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data" / "books"
SCRATCH_DIR = Path(os.environ.get("SCRATCH") or f"/scratch/{os.environ.get('USER', 'user')}")

DEFAULT_DIRS = {
    "baseline": ROOT_DIR / "gutenberg_faiss_test",
    "sections": SCRATCH_DIR / "gutenberg_faiss_sections",
    "fulltext": SCRATCH_DIR / "gutenberg_faiss_fulltext",
}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a FAISS index for a document variant.")
    parser.add_argument(
        "--variant",
        choices=["baseline", "sections", "fulltext"],
        default="baseline",
        help="Document set to embed.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=None,
        help="Override output FAISS directory.",
    )
    parser.add_argument(
        "--model",
        default="BAAI/bge-base-en-v1.5",
        help="Embedding model (default: BAAI/bge-base-en-v1.5). The API must use the same one (SEARCH_MODEL).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of books for quick tests.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="Directory containing book JSON files (default: data/books).",
    )
    return parser.parse_args()


def load_docs_for_variant(variant: str, limit: int | None, model_name: str, data_dir: Path = DATA_DIR):
    if variant == "baseline":
        return build_documents(data_dir, limit=limit, model_name=model_name, include_sections=False, include_full_text=False)
    if variant == "sections":
        return build_documents(data_dir, limit=limit, model_name=model_name, include_sections=True, include_full_text=False)
    if variant == "fulltext":
        return build_documents(data_dir, limit=limit, model_name=model_name, include_sections=False, include_full_text=True)
    raise ValueError(f"Unknown variant: {variant}")

def main():
    args = parse_args()
    out_dir = args.index_dir or DEFAULT_DIRS[args.variant]

    # 1. Load documents for the selected variant
    limit = getattr(args, "limit", None)
    docs = load_docs_for_variant(args.variant, limit=limit, model_name=args.model, data_dir=args.data_dir)
    print(f"[{args.variant}] Total documents built: {len(docs)}")

    # 2. Initialize the embedding model (default bge-base: 512-token limit, 768 dims)
    embeddings = HuggingFaceEmbeddings(
        model_name=args.model,
        encode_kwargs={"normalize_embeddings": True},
        show_progress=True,
    )

    # 3. Embed all documents and build the FAISS index
    print(f"[{args.variant}] Embedding documents and building FAISS index...")
    vectorstore = FAISS.from_documents(
        docs,
        embeddings,
        distance_strategy=DistanceStrategy.COSINE,
    )

    # 4. Save the index to disk so the API and search_cli.py can load it instantly
    out_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(out_dir))
    print(f"[{args.variant}] Saved FAISS index to {out_dir}")


if __name__ == "__main__":
    main()