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
import re
import os
import shutil
import time
from pathlib import Path

import torch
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

DEFAULT_SHARD_SIZE = 2000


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
    parser.add_argument(
        "--language",
        nargs="+",
        default=None,
        help="Optional language code(s) to include, e.g. --language en or --language en fr.",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=DEFAULT_SHARD_SIZE,
        help=f"Documents per shard under <index-dir>/_shards before merging (default: {DEFAULT_SHARD_SIZE}).",
    )
    return parser.parse_args()


def load_docs_for_variant(
    variant: str,
    limit: int | None,
    model_name: str,
    data_dir: Path = DATA_DIR,
    languages: list[str] | None = None,
):
    if variant == "baseline":
        return build_documents(
            data_dir,
            limit=limit,
            model_name=model_name,
            include_sections=False,
            include_full_text=False,
            languages=languages,
        )
    if variant == "sections":
        return build_documents(
            data_dir,
            limit=limit,
            model_name=model_name,
            include_sections=True,
            include_full_text=False,
            languages=languages,
        )
    if variant == "fulltext":
        return build_documents(
            data_dir,
            limit=limit,
            model_name=model_name,
            include_sections=False,
            include_full_text=True,
            languages=languages,
        )
    raise ValueError(f"Unknown variant: {variant}")


def _doc_cache_dir_for_variant(
    variant: str,
    model_name: str,
    languages: list[str] | None = None,
) -> Path:
    include_sections = variant == "sections"
    include_full_text = variant == "fulltext"
    model_tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", model_name)
    normalized = sorted({lang.strip().lower() for lang in (languages or []) if lang and lang.strip()})
    lang_tag = "-".join(normalized) if normalized else "all"
    variant_tag = f"{model_tag}_s{int(include_sections)}_f{int(include_full_text)}_t350_o50_l{lang_tag}"
    return SCRATCH_DIR / "_doc_cache" / variant_tag


def _is_shard_complete(shard_dir: Path) -> bool:
    return (shard_dir / "index.faiss").is_file() and (shard_dir / "index.pkl").is_file()


def main():
    args = parse_args()
    out_dir = args.index_dir or DEFAULT_DIRS[args.variant]
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(
        f"[{args.variant}] Loading documents from {args.data_dir} (limit={args.limit}, languages={args.language}, device={device})...",
        flush=True,
    )

    # 1. Load documents for the selected variant
    limit = getattr(args, "limit", None)
    docs = load_docs_for_variant(
        args.variant,
        limit=limit,
        model_name=args.model,
        data_dir=args.data_dir,
        languages=args.language,
    )
    total_docs = len(docs)
    print(f"[{args.variant}] Total documents built: {total_docs} ({time.time() - t0:.1f}s)", flush=True)

    if total_docs == 0:
        raise RuntimeError(f"No documents built for variant '{args.variant}' from {args.data_dir}")

    # 2. Initialize the embedding model (default bge-base: 512-token limit, 768 dims)
    print(f"[{args.variant}] Initializing embedding model {args.model} on {device}...", flush=True)
    embeddings = HuggingFaceEmbeddings(
        model_name=args.model,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 64},
        show_progress=False,
    )

    # 3. Embed and save shards under out_dir/_shards so restarts skip completed shards
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    shard_size = max(1, args.shard_size)
    total_shards = (total_docs + shard_size - 1) // shard_size
    shard_paths: list[Path] = []

    for shard_idx, start in enumerate(range(0, total_docs, shard_size)):
        end = min(start + shard_size, total_docs)
        shard_path = shards_dir / f"shard_{shard_idx:04d}"
        tmp_shard_path = shards_dir / f".tmp_shard_{shard_idx:04d}"
        shard_paths.append(shard_path)

        if _is_shard_complete(shard_path):
            print(
                f"[{args.variant}] Skipping completed shard {shard_idx + 1}/{total_shards} ({shard_path.name})",
                flush=True,
            )
            continue

        if tmp_shard_path.exists():
            shutil.rmtree(tmp_shard_path)

        print(
            f"[{args.variant}] Embedding shard {shard_idx + 1}/{total_shards} (docs {start}..{end}/{total_docs}) ({time.time() - t0:.1f}s)...",
            flush=True,
        )
        shard_vs = FAISS.from_documents(
            docs[start:end],
            embeddings,
            distance_strategy=DistanceStrategy.COSINE,
        )
        shard_vs.save_local(str(tmp_shard_path))
        if shard_path.exists():
            shutil.rmtree(shard_path)
        tmp_shard_path.rename(shard_path)
        print(
            f"[{args.variant}] Saved shard {shard_idx + 1}/{total_shards} -> {shard_path.name} ({time.time() - t0:.1f}s)",
            flush=True,
        )

    # 4. Merge all completed shards into out_dir
    print(f"[{args.variant}] Merging {len(shard_paths)} shards into {out_dir}...", flush=True)
    merged = FAISS.load_local(
        str(shard_paths[0]),
        embeddings,
        allow_dangerous_deserialization=True,
        distance_strategy=DistanceStrategy.COSINE,
    )
    for sp in shard_paths[1:]:
        part = FAISS.load_local(
            str(sp),
            embeddings,
            allow_dangerous_deserialization=True,
            distance_strategy=DistanceStrategy.COSINE,
        )
        merged.merge_from(part)

    merged.distance_strategy = DistanceStrategy.COSINE
    merged.save_local(str(out_dir))
    if shards_dir.exists():
        shutil.rmtree(shards_dir)
    doc_cache_dir = _doc_cache_dir_for_variant(
        args.variant,
        model_name=args.model,
        languages=args.language,
    )
    if doc_cache_dir.exists():
        shutil.rmtree(doc_cache_dir)
    print(f"[{args.variant}] Saved FAISS index to {out_dir} and cleaned up intermediate files (total {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()