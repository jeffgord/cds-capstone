# Retrieval strategies benchmark

Research question: how to best index library books for retrieval on reasonable user queries? This folder compares three things to embed, on the same books, model and chunking, with queries written so that none of the three is favored. It replaces the earlier run (`eval_samples.py` on `sample_eval/seed_eval.jsonl`), whose "metadata" index also held the 6 passages, whose indexes may have covered different sets of books, and whose queries were mostly written from the Gutenberg summary or the embedded passages.

Results: [results.md](results.md).

## Setup

- Books: the 1,000 English books in `data/books/`. Model: `BAAI/bge-base-en-v1.5`, no query prefix (as in the app). Chunks: 350-token windows with 50 tokens of overlap, for every field of every strategy. A book's score is its best chunk's cosine similarity.
- Strategies (`embed.py`):
  - **Metadata:** title, author, subjects, LCC class, Gutenberg's summary (`format_book()` in `embedding/preprocess.py`).
  - **Sections:** Metadata + introduction, conclusion, table of contents, index terms, and the 6 evenly spaced passages.
  - **Full text:** the book's whole text between Gutenberg's START and END markers, without metadata.
- Queries (`queries.py`): Claude Opus subagents read numbered pages of a book's body text (10 pages of 2,000 characters spread from 10% to 95% of the book) with the title and author, which they may not use. They never see the summary, subjects, class, table of contents, introduction or conclusion. The instructions are `WRITER` in `queries.py`. Books are a fixed random sample of English books with at least 40,000 characters of text: 100 for the single-book queries, 200 more for 100 random pairs.
  - **Topic:** a topic, argument or theme from one or two pages.
  - **Facts:** a concrete name, scene or fact from one page. Dropped when the sentence it came from is mostly in a field Sections embeds (passages, intro, conclusion, ToC, index, summary), so it tests the rest of the book.
  - **Summary:** the whole book, from all ten pages.
  - **Connection:** something two random books both answer; the writer may skip a pair with no real link. A hit when either book is found; `both@5` is reported too.
  - Queries naming an author's surname or the main title are dropped.
- Metrics (`evaluate.py`): Hit@5 and MRR@10, with bootstrapped 95% intervals, and paired differences between strategies.

## Running it

```bash
python -m evaluation2.queries build       # packets of pages for the query writers (downloads ~300 texts in memory)
# agents write cache/packets/answers_*.json, following cache/packets/WRITER.md
python -m evaluation2.queries collect     # -> queries.jsonl (committed)
python -m evaluation2.embed metadata      # -> cache/metadata.npz, a minute on a Mac
python -m evaluation2.embed sections      # -> cache/sections.npz, a few minutes
python -m evaluation2.embed fulltext      # -> cache/fulltext.npz, ~280k chunks: ~2.5 h on a Mac, see HPC below
python -m evaluation2.evaluate            # -> results.md, scores whichever .npz files exist
```

`cache/` is gitignored. On this Mac, scripts that load both PyTorch and FAISS need `OMP_NUM_THREADS=1`; these use numpy only.

### Full text on NYU's Torch cluster

Compute nodes have no internet ([docs](https://services.rt.nyu.edu/docs/hpc/ml_ai_hpc/pytorch_intro/)), so download the texts and the model on the login node first, then embed on a GPU node ([docs](https://services.rt.nyu.edu/docs/hpc/submitting_jobs/slurm_submitting_jobs/); the project's Slurm account is `torch_pr_932_general`):

The Python environment is a conda overlay, `conda-overlay.ext3` in the repo root (gitignored), opened read-only inside Apptainer ([docs](https://services.rt.nyu.edu/docs/hpc/containers/apptainer_with_conda/)). From the repo root on the login node, inside `tmux`:

```bash
# login node, once: packages (pip without its cache, or the login node's memory limit kills it partway)
apptainer exec --fakeroot --overlay conda-overlay.ext3:rw /share/apps/images/cuda-13.3.1-ubuntu-26.04.sif /bin/bash -c "source /ext3/env.sh; pip install --no-cache-dir sentence-transformers==6.3.0 tqdm"
# login node: 1,000 texts into data/raw/full-texts/ (~25 min) + the model
apptainer exec --overlay conda-overlay.ext3:ro /share/apps/images/cuda-13.3.1-ubuntu-26.04.sif /bin/bash -c "source /ext3/env.sh; python -m evaluation2.embed fetch"
# GPU node (--nv passes the GPU into the container)
srun --account=torch_pr_932_general --gres=gpu:1 --cpus-per-task=4 --mem=32GB --time=0:20:00 apptainer exec --nv --overlay conda-overlay.ext3:ro /share/apps/images/cuda-13.3.1-ubuntu-26.04.sif /bin/bash -c "source /ext3/env.sh; HF_HUB_OFFLINE=1 python -m evaluation2.embed fulltext"
```

Then copy `evaluation2/cache/fulltext.npz` (~430 MB) back and run `evaluate.py` here, or run `evaluate.py` there with `queries.jsonl` and the other two `.npz` files.
