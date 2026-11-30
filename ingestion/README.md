# Ingestion

`ingest.py` downloads a random subset of nonfiction books from Project Gutenberg in ten languages (English, French, German, Dutch, Finnish, Italian, Spanish, Portuguese, Chinese, Greek) and writes one file per book to `data/books/{id}.json`. Run it from the repo root with the virtual environment activated:

```sh
python ingestion/ingest.py            # up to the per-language caps in LIMITS
python ingestion/ingest.py --limit 50 # a quick sample: at most 50 books per language
```

`LIMITS` in `download_full_texts.py` caps each language: 1,000 English books and 400 for each other language. French and German have more nonfiction than that; Dutch is just over; Finnish, Italian, Spanish and Portuguese are taken whole (about 220-370 each), and so are Chinese (about 130, almost all classical texts) and Greek (about 36), the only non-Latin scripts Gutenberg has much nonfiction in. The subset order is fixed, so a larger `--limit` keeps the same books and adds more. Each run clears and rewrites `data/books/`, which is committed so the dataset is ready to use without running anything. A full run takes about an hour. Failed downloads are retried twice; if one still fails, the run stops, and `python ingestion/ingest.py --resume` finishes it, keeping the books already written. Only resume with the same code and `--limit` as the interrupted run.

## Fields

Each file is one flat record combining the book's catalog metadata with text extracted from the book itself. The text fields are kept separate so the embedding side can choose what to use and how to combine it with the metadata. Missing parts are `null` or `[]`. Prose is unwrapped to one paragraph per line, with title pages, digitization credits, page markers and page numbers removed.

| Field | Contents |
|---|---|
| `gutenberg_id` | Project Gutenberg ebook number (also the filename) |
| `title`, `subtitle` | From the catalog |
| `contributors` | List of `{name, role, order}`; role is "Author" unless the catalog says otherwise (Editor, Translator, ...) |
| `language`, `issued` | Language code; `issued` is the Gutenberg release date, not the original publication date |
| `published_year`, `published_year_source` | The original publication year, or `null`, guessed during ingestion: a year the summary states (`"summary"`), else the title page's imprint lines (`"title_page"`). Checked by hand on ~100 books: when there's a year it's exact about 85% of the time and within a year about 92%; about 77% of books get one (Dutch only ~40%, their texts rarely have a title page). |
| `description` | Gutenberg's auto-generated summary of the book (almost every book has one) |
| `subjects` | Gutenberg "bookshelves": broad categories like "History - American" |
| `topic_subjects` | Library of Congress subject headings |
| `locc` | Library of Congress classification codes |
| `url` | The book's page on gutenberg.org |
| `table_of_contents` | List of chapter titles, without page numbers or "Chapter 1." labels |
| `introduction` | About a page from the introduction, preface or foreword, if the book has one |
| `passages` | Up to 6 short passages (~400 characters) from evenly spaced points through the book |
| `conclusion` | About a page from a conclusion, afterword or epilogue, if the book has one (rare) |
| `index_terms` | Top-level entries from the back-of-book index, sampled evenly across the alphabet, if there is one |

Of the 1,000 English books, 691 have a table of contents, 643 an introduction, 96 a conclusion and 207 index terms; 971 have all six passages. Eight books (copyright registers, a list of post offices and short Bible books) have no extracted text at all, only metadata.

For the other languages, headings are matched in the book's own language (`HEADING_WORDS` in `ingest.py`). French, Italian, Spanish and Portuguese books usually put the table of contents at the end, so it's looked for there too. Coverage in the full dataset (2026-11-29):

| Language | Books | ToC | Introduction | Conclusion | Index | 6 passages |
|---|---|---|---|---|---|---|
| fr | 400 | 291 | 204 | 45 | 14 | 396 |
| de | 400 | 235 | 191 | 18 | 38 | 398 |
| nl | 400 | 163 | 153 | 16 | 17 | 398 |
| fi | 370 | 272 | 140 | 9 | 0 | 370 |
| it | 280 | 211 | 118 | 26 | 20 | 279 |
| es | 239 | 158 | 104 | 21 | 0 | 236 |
| pt | 218 | 69 | 49 | 6 | 5 | 211 |

Most Dutch and Portuguese books without a ToC have no ToC heading at all. Conclusions and back-of-book indexes are rare in these books.

## Raw data

`data/raw/` is not committed. It holds the Gutenberg catalog (`pg_catalog.csv` and the RDF archive) and `summaries.json`, the book summaries pulled out of the RDF archive on the first run. Delete `summaries.json` if you re-download the archive, or new books will have no summary.

Full book texts aren't saved by `ingest.py`; it downloads them each run and keeps only the extracts. To look at the source data, save some full texts first:

```sh
python ingestion/download_full_texts.py            # first 25 books of each language
python ingestion/download_full_texts.py --limit 100
```

They go in `data/raw/full-texts/{id}.txt`. They're the same books, in the same order, that `ingest.py` uses, and `ingest.py` reads them from there instead of downloading them again.
