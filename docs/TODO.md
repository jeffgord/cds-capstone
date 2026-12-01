# TODO

Open work on the search app. Reasons and history are in `decisions.md`.

## Now

- [ ] Agree the contract between the index and the API (which fields every index keeps).
- [ ] Test the setup from a fresh clone on a second machine.
- [ ] Recheck the UI's example queries after any index change.

## Multilingual (branch `multilingual-support`)

- [x] Select books in fr, de, nl, fi, it, es, pt; per-language caps; Latin-1 texts.
- [x] Teach the section finders other languages' headings (ToC at the end in French books), then survey ~50 books per language.
- [x] Pick a multilingual model: `BAAI/bge-m3`, in its own index `gutenberg_faiss_multilingual/` (`python -m api --multilingual`).
- [x] Build that index (~22 min on an M2) and try queries in each language.
- [x] Query language detection (default English when unsure) and a language filter in the API; fetch extra hits when filtering.
- [x] Language filter control and a language label in the UI.
- [ ] Non-English queries in `evaluation/`.
- [x] Rerun ingestion, commit `data/books/`, update the root README's dataset line.

- [x] Chinese and Greek in ingestion (selection, headings, Chinese paragraphs, Greek imprints and volumes).
- [x] Chinese and Greek in language detection (`api/language.py`), the UI menu (中文, Ελληνικά) and `tests/test_language.py`.
- [x] Full ingestion run: 3,473 books, 2,591 with a publication year (2026-11-30).
- [x] Rebuild the bge-m3 index and redeploy (2026-12-01: 24,074 vectors, live with Chinese, Greek and publication years).
- [x] Show the publication year in the app (cards and detail panel, labeled as an estimate in the panel).
- [x] Filter by publication era (menu in the filter bar).
- [ ] Maybe: sort by publication year.

## Index

- [ ] Try BGE's recommended query prefix for short queries.
- [ ] Use LCC subclass labels in the embedded text, and fill the gaps in `lcc_outline.json`.
- [ ] Test adding LCSH subjects to passage documents.
- [ ] Plan a move off `langchain-community`, which is being sunset.

## Next

- [ ] Browse bookshelves from the home page (clicking a bookshelf on a result already works).
- [x] "Useful / not useful" feedback on results, saved as evaluation data (`POST /api/feedback`, `data/feedback.jsonl`).
- [ ] Turn the collected votes into relevance labels for the evaluation set.
- [ ] Dark mode.
- [ ] Decide whether to show a relevance cutoff (needs evaluation data first).
- [ ] Deploy: UI on Cloudflare, API on a separate host.

## Later

- [ ] Hybrid keyword + semantic search, as another backend.
- [ ] Typo tolerance and query routing.
- [ ] Turning constraints like "but not religion" into filters.
- [ ] A second-stage reranker.
- [ ] Title and author boosting.
