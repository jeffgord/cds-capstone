"""Start the API + UI server. Run from the repo root:

    python -m api                  # English index: gutenberg_faiss_test/, BAAI/bge-base-en-v1.5
    python -m api --multilingual   # all eight languages: gutenberg_faiss_multilingual/, BAAI/bge-m3
    python -m api --reload         # restart on code changes

Build the multilingual index first with:
    python build_index.py --model BAAI/bge-m3 --index-dir gutenberg_faiss_multilingual

`uvicorn api.app:app` still works and is the same as running without --multilingual.
"""
import argparse
import os

import uvicorn

MULTILINGUAL = {"SEARCH_MODEL": "BAAI/bge-m3", "SEARCH_INDEX_DIR": "gutenberg_faiss_multilingual", "SEARCH_MULTILINGUAL": "1"}

parser = argparse.ArgumentParser(description="Start the search API and UI.")
parser.add_argument("--multilingual", action="store_true", help="use the multilingual index and model")
parser.add_argument("--reload", action="store_true", help="restart on code changes")
parser.add_argument("--port", type=int, default=8000)
args = parser.parse_args()

if args.multilingual:
    os.environ.update(MULTILINGUAL)  # read by api/searchers.py; only for this process
# On macOS, PyTorch and FAISS each bundle their own OpenMP, and with more than one thread the first
# search segfaults. One thread is plenty: FAISS searches ~23k vectors in about a millisecond.
os.environ.setdefault("OMP_NUM_THREADS", "1")
uvicorn.run("api.app:app", port=args.port, reload=args.reload)
