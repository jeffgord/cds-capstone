# API

A small FastAPI server that answers search queries and serves the UI in `web/`. It doesn't care how the books were embedded: any index that can map a hit back to a `gutenberg_id` plugs in through one adapter in `searchers.py`. Everything a result card shows comes from `data/books/{id}.json`, not from the index, so the UI keeps working when the model, chunking or embedded fields change.

## Run it

From the repo root, with the virtual environment active:

```sh
pip install -r api/requirements.txt   # plus the root requirements for the index (faiss-cpu, langchain-*, sentence-transformers)
python build_index.py                 # builds gutenberg_faiss_test/ once (~1 minute, 6,896 vectors)
uvicorn api.app:app --reload          # http://127.0.0.1:8000
python -m pytest tests/               # no model or index needed
```

All ten languages (English plus fr, de, nl, fi, it, es, pt, zh, el) need the multilingual index, built with `BAAI/bge-m3` into its own folder so the English one stays as is:

```sh
python build_index.py --model BAAI/bge-m3 --index-dir gutenberg_faiss_multilingual
python -m api --multilingual          # same server, pointed at that index and model; add --reload while developing
```

`python -m api` (`api/__main__.py`) starts the same server as `uvicorn api.app:app`; `--multilingual` just sets `SEARCH_MODEL` and `SEARCH_INDEX_DIR` for that process.

The server starts in about a second and loads the model in the background. Until it's ready, `/api/health` says `"loading": true` and the UI shows "Loading the search model". Without an index, the server still starts, and health and the UI say how to build one.

## Endpoints

### `GET /api/health`

```json
{ "ready": true, "loading": false, "error": null, "n_books": 1000,
  "searcher": "langchain-faiss", "model": "BAAI/bge-base-en-v1.5", "index_dir": "...",
  "n_vectors": 6896, "score_kind": "cosine", "query_prefix": null }
```

### `GET /api/search?q=&lang=&published_from=&published_to=&shelf=&lcc=&k=10&offset=0`

- `q` is trimmed and whitespace-collapsed.
- `shelf` (optional) is a Gutenberg bookshelf name, e.g. `Politics`. `lcc` (optional) is a Library of Congress class at any depth: a main class (`D`, every call number starting with D), a subclass (`DS`), the single-letter subclass itself (`B*`: B but not BC or BX), a number (`AC200`) or a range (`D501-680`). Case doesn't matter, and an unknown code just matches nothing. Both filters can be used together.
- With `q`, the semantic results are limited to books matching the filters. Without `q`, it lists the matching books by title, with `score: null`, `snippet: null` and a `total` count; this works even while the model is loading. The response echoes `shelf`, `lcc` and `lcc_label` (the class name, or `null` for an unknown code).
- `/api/health` has `multilingual: true` on a multilingual server, so the UI knows to show the language menu.
- `lang` (optional) limits results to one language (`en`, `fr`, `de`, `nl`, `fi`, `it`, `es`, `pt`, `zh`, `el`), or `all`. Without it, a multilingual server (`python -m api --multilingual`) limits a search to the query's detected language (`api/language.py`), and English when the detector isn't confident; browsing without `q` shows all languages. The English server doesn't detect, since its index only has English books. The response has `language` (the one used, `null` for all) and `detected_language` (`null` when nothing was detected). An unknown `lang` is a 400.
- `published_from` / `published_to` (optional years, inclusive; either can be left out) keep only books whose estimated `published_year` falls in the range, so books without a year drop out. They work with a query, with the other filters, or on their own for browsing a period. The response echoes both.
- `total` is how many books pass the filters (language, bookshelf, class, years). With a query every one of them is ranked, since there's no score cutoff, so it's the number of books the results come from, not a count of relevant ones.
- An empty `q` with no filter is a 400.
- `k` is 1 to 50 (larger values are clamped to 50). `offset` pages through results.
- Returns 503 while the model loads or when there's no index.

```json
{
  "query": "home remedies and herbal medicine", "language": "en", "detected_language": "en",
  "k": 10, "offset": 0, "took_ms": 19,
  "has_more": true, "score_kind": "cosine",
  "results": [{
    "rank": 1, "gutenberg_id": 12345, "score": 0.6671,
    "matched_via": "passage", "passage_index": 2, "n_passages": 6,
    "snippet": "text from the book that matched...",
    "book": {
      "title": "...", "subtitle": null, "language": "en",
      "authors": [{"name": "Sylvain, Adrien, 1826-1914", "display": "Adrien Sylvain (1826-1914)", "role": "Author"}],
      "added_year": 2009, "published_year": 1887, "published_year_source": "title_page", "description": "...", "subjects": ["..."], "topic_subjects": ["..."],
      "locc": [{"code": "BV", "label": "Practical Theology"}],
      "url": "https://www.gutenberg.org/ebooks/12345",
      "cover_url": "/covers/12345.jpg"
    }
  }]
}
```

| Field | Meaning |
|---|---|
| `score` | Similarity from the backend, higher is closer. With the current index it's cosine similarity. It's only comparable within one search. |
| `matched_via` | The kind of chunk that matched: `"summary"` or `"passage"` in the current index, or `null` if the index doesn't say. |
| `passage_index` | Which entry of the book's `passages` matched, if the chunk was one. |
| `snippet` | Text to quote in "Why this book". It's the book's own text, never the embedded string with its "Title: ... \| Excerpt:" header. |
| `added_year` | Year of the Gutenberg release (`issued`), not the original publication. |
| `published_year` | Estimated publication year, or `null` (about 25% of books). Exact about 85% of the time on a hand-checked sample; for translations and reprints it's often that edition's year. `published_year_source` says where it came from: `"summary"` (Gutenberg's summary states it) or `"title_page"`. |
| `description` | Gutenberg's auto-generated summary, or `null` (16 books have none). |
| `locc` | One trail per call number, from the main class down to the narrowest range that contains it, e.g. `D501` gives `D` World History, `D1-2027` History (General), `D501-680` World War I. Labels come from `embedding/lcc_hierarchy.json`. |
| `classes` | The Library of Congress main classes of the book's call numbers, e.g. `{"code": "J", "label": "Political Science"}`, from `embedding/lcc_hierarchy.json`. Used for the result chips and the `lcc` filter. |
| `cover_url` | `/covers/{id}.jpg` when the cover was saved with `ingestion/download_covers.py`, otherwise the gutenberg.org URL. The UI falls back to Gutenberg's mirror, then a letter placeholder. |

### `GET /api/published-years?lang=&shelf=&lcc=`

Books per decade of estimated publication year, for the UI's date histogram. Takes the same `lang`, `shelf` and `lcc` filters as search (no `lang` means every language; an unknown one is a 400). Needs no model.

```json
{ "decades": [{"decade": 1630, "count": 26}, {"decade": 1640, "count": 3}, ...], "unknown": 882 }
```

- Every decade on the axis is listed, empty ones included, and the axis is the same whatever the filters, so the chart doesn't jump.
- The axis runs from the decade of the earliest 1% of dated books to the latest 1%: the first bar also counts every earlier book and the last every later one.
- `unknown` counts the matching books with no estimated year.

### `GET /api/books/{id}`

The card fields plus `table_of_contents`, `introduction`, `passages` and `has_text` (false for the 7 books with no extracted text). 404 for an unknown id.

### `GET /api/books/{id}/why?q=&matched_via=&passage_index=`

The evidence behind "Why this book", computed when the box is opened so search stays fast (well under a second per book on CPU). Pass `matched_via` and `passage_index` from the search result. The search model scores each sentence of the result's `snippet` against the query.

```json
{ "gutenberg_id": 12345, "query": "women fighting for the right to vote", "took_ms": 60,
  "sentences": [{"text": "If the adult citizen, male or female, has a right to vote...", "score": 0.649}] }
```

- `sentences` joined with spaces give back the `snippet`, so the UI can highlight the best one in place.
- 400 for an empty `q`, 404 for an unknown id, 503 while the model loads, and 501 if the backend has no `similarity()`.

### `POST /api/feedback`

Is this result a good match for the search? A thumbs up or down on one result, saved as evaluation data. The body is JSON:

```json
{ "query": "history of rome", "gutenberg_id": 12345, "vote": "down", "reason_code": "off_topic",
  "reason": "About the empire, not the republic", "why_opened": true, "rank": 3, "score": 0.612, "language": "en" }
```

- `query`, `gutenberg_id` and `vote` (`"up"` or `"down"`) are required.
- `reason_code` is the main reason for a down vote, one of `off_topic`, `too_broad`, `too_narrow`, `wrong_language`, `wrong_period`, `wrong_details`, `other`. The UI requires one; the API accepts a down vote without. `other` also catches "I don't like this book", so those votes can be left out of relevance labels. `reason` is an optional comment (up to 1,000 characters). Both are dropped on an up vote.
- `why_opened`: whether "Why this book" was opened before voting.
- `rank`, `score` and `language` come from the search result, so a vote can be read without rerunning the search.
- Answers 201 `{"saved": true}`. 422 for a bad body, 404 for an unknown book.
- Each vote is one JSON line in `data/feedback.jsonl` (gitignored; `FEEDBACK_PATH` changes it), with the time and the search model added. Nothing about the person is stored: no IP, account or cookie.

## Plugging in a different index

A backend is any object with two methods (see `Searcher` in `searchers.py`):

```python
def search(self, query: str, n: int) -> list[ChunkHit]: ...  # up to n chunk hits, best first
def info(self) -> dict: ...                                     # shown by /api/health
```

`ChunkHit(gutenberg_id, score, doc_type=None, passage_index=None, text=None)`:
- **Required:** `gutenberg_id` and a `score` where higher is better. This is the one rule for index builders. If your chunks can't be mapped back to a book id, the API can't show them.
- **Optional:** `doc_type`, `passage_index` and `text` make the "Why this book" box more specific.
- **Optional method:** `similarity(query, texts) -> list[float]`, the same score as `search` for each text. With it, `/api/books/{id}/why` works; without it, the UI shows the matched text without the breakdown. The LangChain adapter uses the index's own embedding model.
- Return raw chunk hits. **The API dedupes by book** (the best chunk wins) and asks for more chunks if dedupe leaves a page short, so backends don't need any dedupe logic.

For a LangChain FAISS index, nothing needs code. Point the env vars at it:

| Variable | Default | |
|---|---|---|
| `SEARCH_INDEX_DIR` | `gutenberg_faiss_test` | Folder with `index.faiss` + `index.pkl`, relative to the repo root |
| `SEARCH_MODEL` | `BAAI/bge-base-en-v1.5` | Must be the model the index was built with |
| `SEARCH_QUERY_PREFIX` | empty | Prepended to every query. BGE recommends `"Represent this sentence for searching relevant passages: "` for short queries (untested here) |

The adapter converts scores from the store's distance strategy. Inner product is already a similarity. Euclidean, and LangChain's `COSINE` (which it also stores as an L2 index), return squared L2 distance, which on normalized vectors is `2 - 2cos`, so the score becomes `1 - d/2`. `search_cli.py` searches through the same code, so the terminal and the API always agree.

For anything else (a different vector store, a reranker, hybrid search later), write a class with `search()` and `info()` and return it from `load_searcher()`.

The index is a pickle, so `load_local` runs with `allow_dangerous_deserialization=True`. Only load indexes you built yourself. The folder is gitignored, so in this repo that's always the case.

## Hosting the UI separately

Locally one `uvicorn` process serves both the API and `web/`, so there's no CORS and one command to run. For a deployment, the two can be split, e.g. the UI on Cloudflare Pages and the API wherever a Python process with the model can run:

- **UI:** upload `web/` as static files and set `apiBase` in `web/config.js` to the API's URL.
- **API:** set `CORS_ORIGINS` to the UI's origin (comma-separated for several), e.g. `CORS_ORIGINS=https://our-site.pages.dev uvicorn api.app:app --host 0.0.0.0`. Without it, no CORS headers are sent. The API still serves `web/` at `/` either way.
- The host needs about 2 GB of RAM (PyTorch plus BGE-base) and the index folder. The index is gitignored, so build it on the host with `python build_index.py` or copy it there.

