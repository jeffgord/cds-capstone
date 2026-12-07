import argparse
from pathlib import Path
import faiss
import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy

def center_langchain_faiss(src_dir: Path, dst_dir: Path):
    vs = FAISS.load_local(
        str(src_dir),
        embeddings=None,
        allow_dangerous_deserialization=True,
        distance_strategy=DistanceStrategy.COSINE,
    )

    ntotal = vs.index.ntotal
    dim = vs.index.d
    vecs = vs.index.reconstruct_n(0, ntotal)  # exact float32 vectors (N, D)

    langs = np.array([
        (vs.docstore.search(vs.index_to_docstore_id[i]).metadata.get("language") or "unknown").lower()
        for i in range(ntotal)
    ])

    lang_means = {}
    centered = np.zeros_like(vecs)

    for lang in np.unique(langs):
        mask = (langs == lang)
        mean_vec = vecs[mask].mean(axis=0, keepdims=True)
        lang_means[lang] = mean_vec.squeeze(0)

        sub = vecs[mask] - mean_vec
        sub /= np.linalg.norm(sub, axis=1, keepdims=True) + 1e-12
        centered[mask] = sub

    # Rebuild IndexFlatL2 so 1.0 - d/2.0 in LangChainFaissSearcher works unchanged
    new_index = faiss.IndexFlatL2(dim)
    new_index.add(centered.astype("float32"))
    vs.index = new_index
    vs.distance_strategy = DistanceStrategy.COSINE

    dst_dir.mkdir(parents=True, exist_ok=True)
    vs.save_local(str(dst_dir))
    np.savez(dst_dir / "lang_means.npz", **lang_means)
    print(f"Saved centered index ({ntotal} chunks, {len(lang_means)} languages) -> {dst_dir}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--dst", type=Path, required=True)
    args = p.parse_args()
    center_langchain_faiss(args.src, args.dst)