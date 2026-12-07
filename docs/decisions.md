# Decisions: search API and UI

The app is a proof of concept for semantic search over a library collection: 1,000 English nonfiction books from Project Gutenberg (`data/books/`). An index turns parts of each book into vectors with an embedding model (`build_index.py`). The API (`api/`) answers searches against that index, and the web page (`web/`) shows the results.

This file records the main design decisions behind the API and UI: what, why, and what we gave up. Newest last. UI design rules are in `web/README.md`; the API contract is in `api/README.md`.

**The API is embedding-agnostic. Backends return chunk hits; the API does the rest.**
- **Why:** The index (model, chunking and embedded fields) is expected to change. If the UI read display data from the index, every index change would break it. The API asks a backend only for `(gutenberg_id, score)` plus optional `doc_type`, `passage_index` and `text`, and builds every card from `data/books/*.json`.
- **Gave up:** showing index-only data (like the exact embedded string) on cards.

**Dedupe by book happens in the API, not the backend.**
- **Why:** The index has up to 7 vectors per book (1 summary + 6 passages). Deduping a fixed `top_k * 5` over-fetch can return fewer than k books. The API keeps each book's best chunk and doubles the chunk request until the page is full, so any backend gets correct paging for free.
- **Gave up:** a little latency on deep pages (still under 0.6s on CPU).

**Semantic only, with no keyword backend.**
- **Why:** Semantic search is the focus of this project.
- **Gave up:** a dev fallback that runs without building an index. Building the index takes about a minute, and without one the UI shows the build command. Hybrid search stays possible later as just another backend.

**The raw score stays, with no percentage and no cutoff.**
- **Why:** Scores aren't calibrated across queries (a nonsense query can still score around 0.4), so a percentage or threshold would claim more than we know. The score sits on the "Why this book" button with a one-line note on how to read it.
- **Gave up:** an "out of 100" display and a relevance cutoff. The cutoff stays an open question until there's evaluation data.

**"Why this book" explains with facts we actually have.** (Replaced, see "'Why this book' is semantic" below.)
- **Why:** Search results that come with no explanation are hard to trust. We show:
  - which part of the book matched (summary or passage N), from the backend
  - the matched text with shared words highlighted
  - which card fields literally contain the query words
- **Gave up:** a generated (LLM) explanation. It can confidently explain a bad match, and it's out of scope.

**The visual base is gutenberg.org's own stylesheet.**
- **Why:** It should look like Gutenberg, just more searchable. The palette, Open Sans, pill search, parchment band and red section rules come from `gutenberg-globals.css` (gutenbergtools/gutenbergsite). What changes are common problems in library search pages: summaries in results, explanations, wrapping tags, no walls of text.
- **Gave up:** a distinct identity of our own.

**Light mode only.**
- **Why:** Kept simple for the first version. Tokens are on `:root`, so dark mode is one more token block.
- **Gave up:** dark mode for now.

**Covers are served from our own copy, with gutenberg.org as a fallback.**
- **Why:** Covers make results easy to scan, and gutenberg.org goes down for maintenance now and then. `ingestion/download_covers.py` saves every cover once from Gutenberg's mirror to `data/raw/covers/` (not committed, about 18 MB), and the API serves them at `/covers/{id}.jpg`. Without that folder, covers load from gutenberg.org, then its mirror.
- **Gave up:** a calmer page (the auto-generated pattern covers are loud). The letter placeholder covers books with no cover.

**Vanilla HTML/CSS/JS served by FastAPI.**
- **Why:** No build step, one command (`uvicorn api.app:app`), same origin so no CORS. It's small enough (~500 lines of JS) that a framework would add more than it saves. Streamlit was ruled out because it reruns the script on every click and makes hover, focus and URL state hard.
- **Gave up:** components and type checking. Revisit if the UI grows past one page.

**The URL is the one source of truth for UI state.**
- **Why:** Back and forward always work, the search box always shows the current query, and every view can be shared as a link.
- **Gave up:** nothing.

**Data labeling: "Added to Gutenberg" and "auto-generated summary".**
- **Why:**
  - `issued` is the Gutenberg release date, not the publication date.
  - The `description` field is Gutenberg's machine-generated summary. 59 of 1,000 hedge with "likely written in...", and 16 are empty.
  - A metadata librarian will catch either mislabel.
- **Gave up:** a "published" year on cards. The author's life dates now carry the age of the book. (Since 2026-11-30 cards do show an estimated "Published" year; see "Publication year is guessed during ingestion".)

**Author names are shown in reading order.**
- **Why:** Catalog form ("Sylvain, Adrien, 1826-1914") is hard to scan. `display_name()` handles all 1,206 contributor names in the dataset, including Sir, peers, saints, post-nominals and open dates. Cases are pinned in `tests/test_api.py`.
- **Gave up:** nothing. The raw `name` is still in the API.

**"Why this book" is semantic, not word overlap.**
- **Why:** Now the search model itself scores each sentence of the matched text and highlights the closest one. It's computed on open via `/api/books/{id}/why`, so search stays ~20 ms.
- **Gave up:** `fields_matched` and `highlight_terms` in the API (removed, nothing else used them), and an instant highlight: it appears a moment after the box opens. Backends without `similarity()` show the plain quote.

**The UI can be hosted apart from the API; locally it's still one process.**
- **Why:** We plan to put the UI on Cloudflare, and the free Cloudflare tiers can't run a Python process with PyTorch and BGE. So the UI goes on Pages and the API somewhere else. That needs `apiBase` in `web/config.js` and `CORS_ORIGINS` on the API (~20 lines). Same origin serving stays the default for local runs: one command, no CORS.
- **Gave up:** nothing for local use. A deployment needs two hosts to keep in sync.

**Bookshelves and classes are filters, not a keyword search.**
- **Why:** Clicking a Gutenberg bookshelf or a Library of Congress class narrows the results to the matching books, using the catalog's own metadata. With a search, they're still ranked by the semantic score; without one, they're listed by title. Search itself stays purely semantic. Classes filter at the main-class letter ("J", Political Science): finer subclasses like "JX" hold a median of 4 of our 1,000 books, too few to browse.
- **Gave up:** the subclass detail on result chips (it's still in the detail panel).

**The book graph page uses D3, saved in the repo.**
- **Why:** The graph page needs zoom, pan, pinch, animated moves and a small force-directed network. D3 does these well, and writing them by hand would be more code to maintain. It's a plain script file in `web/vendor/` (D3 7.9.0, ~280 KB), so there's still no build step, and the page works when a CDN is down. Only `graph.html` loads it; the search page stays library-free.
- **Gave up:** a fully dependency-free UI, and 280 KB on the graph page's first load.

**Multilingual: seven more languages, filtered to the query's language by default.** (2026-11-29, in progress on `multilingual-support`)
- **What:** Ingest nonfiction in French, German, Dutch, Finnish, Italian, Spanish and Portuguese besides English, capped at 400 books per language (French and German have far more). Embed with a multilingual model. Detect the query's language and show only books in that language by default, with an option to widen to all languages. When detection is unsure, assume English. The UI otherwise stays as is, in English.
- **Why:** Gutenberg's nonfiction in these languages is the biggest after English (about 220-1,200 books each after our filters). An English query shows only English books, so English results stay as they are now.
- **Gave up:** a bigger English share of the index, and the English-only model (the English results have to be checked against it). Spanish and Portuguese land under 300 books because that's all there is.
- **Language detection:** lingua, limited to our languages (eight, ten since Chinese and Greek were added), on the whole query; when its confidence is under 0.5 the query counts as English. On 100 realistic, mostly short queries (`tests/test_language.py`) that's 83 right, with only one English query sent elsewhere ("garibaldi", detected as Italian). 0.4 would get 87 right but sends two English queries elsewhere; we chose to keep English queries English and let the language menu fix the rest. Detection runs on search, not while typing: search runs on Enter, and switching the menu after a wrong guess is one click. `lang=` in the API is only for that menu; without it the API detects. It filters before paging, so pages stay full.
- **Model:** `BAAI/bge-m3`, the multilingual model in the BGE family we already use. It's strong at cross-language search, which matters because summaries and subjects are in English while titles and passages are in the book's language, and it needs no query or document prefixes. `multilingual-e5-base` is half the size and builds about 3× faster but needs "query: "/"passage: " prefixes, which means changing `build_index.py`. The English results weren't compared against `bge-base-en-v1.5`: this is mainly a UI feature, so we went with a good default. The multilingual index lives in its own folder and the English one is untouched, so `python -m api` still serves the old setup and `python -m api --multilingual` the new one.
- **Side effect:** the subject filter now catches lowercase "periodicals" ("Children's periodicals") and the volume filter catches "v. 2", so 14 of the current 1,000 English books (9 magazine issues, 5 later volumes) drop out and the next 14 in the order replace them.

**Result feedback is "Good match?" with a thumbs up or down, a required main reason on a down vote, and an optional comment, appended to a JSON Lines file.**
- **Why:** There are no relevance labels yet, and people who try the search are the cheapest source of them. A thumbs up or down on one result is the smallest ask. A thumbs icon next to a book reads as "do I like this book", so the question says "Good match?" and the down form repeats the query. The main reason is a fixed code (as in OpenSquare), so relevance misses (off topic, too broad) can be told apart from complaints about the book or its details, and "Other" gives "I just don't like it" somewhere to go that can be filtered out. Each vote is one line in `data/feedback.jsonl` with the query, book, rank, score and model, so it reads directly as evaluation data. A file instead of a database because votes are only appended and read in bulk, and the app has no other storage.
- **Gave up:** anything automatic. Votes don't change the ranking, and there's no per-person history (no accounts, no IP stored), so one person can vote many times. With a handful of users this collects tens of votes, enough to show how the evaluation set would grow, not to measure quality.

**The book graph covers every book, in all eight languages, and shows language as shape, not color.**
- **Why:** The collection is multilingual, so the graph should be too, and seeing a German and an English book on the same topic sit together is the clearest picture of what a multilingual model does. That needs models that read every language: with English-only models the map splits into one island per language. So the graph uses BGE-M3 (the multilingual search model) and multilingual MPNet, with TF-IDF kept as the baseline that shows the language walls. Color stays LCC, the thing being scored, and language is a shape on the same dots (a toggle, on by default), so both read on one map instead of switching between a color mode per category.
- **Gave up:** the English-only comparison of four English models on the page (its results stay in `graph/results-english.md`), and some readability zoomed out: eight shapes at a few pixels are busy, and they read best zoomed in.

**Publication year is guessed during ingestion, offline.** (2026-11-30)
- **What:** `ingest.py` adds `published_year` and `published_year_source` to each book, from the summary and the title page, checked against the author's dates. Our mentor asked for publication dates, and Gutenberg's `issued` is only when a book was added to Gutenberg.
- **Why offline:** the full text is already downloaded at that point, so it costs nothing extra. Open Library and Wikidata (which a teammate's exploratory `ingestion/publication_years.py` also used) would add about 80 minutes of API calls per run and make the dataset depend on those services, and Open Library's years are often modern reprints. Searching the whole text was ruled out: a history book mentions hundreds of years, nearly all of them what it's about.
- **Gave up:** a second source to confirm each year, and coverage: about 77% of books get a year, exact about 85% of the time (within a year about 92%), on ~100 books checked by hand. A book with no clear title page gets no year rather than a guess from its prose.
- **UI:** cards show a plain "Published 1887" when there's a year; the detail panel adds where it came from ("from the title page") and a one-line note that it's an estimate, often the edition's year for translations and reprints. Keeping the caveat in the panel keeps cards short.

**Publication year filter: a menu of eras, not year boxes.** (2026-12-01; replaced, see "a histogram with a draggable range" below)
- **What:** "Published: Any time / Before 1800 / 1800–1849 / 1850–1899 / 1900–1924 / 1925–1974 / 1975 and later" next to the language menu; the API takes `published_from` / `published_to`, so other eras are a UI change only.
- **Why:** one click instead of typing two years, and the eras follow how the books are spread (952 in 1850–1899 and 1,158 in 1900–1924; 117 in 1925–1974 and 26 after). Browsing an era needs no search or bookshelf.
- **Gave up:** arbitrary ranges, and the books without an estimated year (25%, and nearly all Chinese books) whenever an era is picked; the menu says "only books with a known year" so the drop isn't a surprise.

**Publication year filter: a histogram with a draggable range, instead of the era menu.** (2026-12-01)
- **What:** a small bar chart of books per decade with two range thumbs under it, in the filter bar. The counts follow the language, bookshelf and class filters (`/api/published-years`).
- **Why:** the books are very unevenly spread (84% of dated books fall between 1850 and 1949), and a menu of eras hides that. The bars show where the books are before you pick, so nobody picks a period with 20 books by surprise, and any range is possible, not only the fixed eras.
- **Gave up:** the one-click simplicity of the menu, and some precision at the edges: the earliest and latest 1% of dated books are folded into the first and last bars, so the busy 1850-1950 part gets the width. Books without a year still drop out while a range is set; the filter says how many.

**The book graph's map is t-SNE started from PCA, chosen by measurement.** (2026-12-01)
- **What:** the 2D layout on the graph page is t-SNE with a PCA start, instead of t-SNE from random positions. UMAP and PaCMAP were compared too.
- **Why:** each layout was scored on what it keeps from the model's own distances: each book's 10 nearest neighbours, distances between random pairs, and distances between LCC classes measured two ways that don't average a class into one point (how often the classes link, and energy distance). The PCA start kept as many neighbours as before (38%) and placed classes slightly better (class links .84 vs .82), and it gives the same map on every run. UMAP and PaCMAP kept far fewer neighbours (26% and 21%) for at most a small gain on class distances. Numbers in `graph/README.md`.
- **Gave up:** the slightly better class spacing of PaCMAP on one of the two class measures. No layout keeps distances between far-apart books (all about .46), so the page should not suggest that cluster distances are exact.


**Metadata in-filling is a separate experiment folder, not part of the app.** (2026-12-07)
- **What:** `metadata/` tests whether LCC class and subclass, publication year, subject headings, and summaries can be filled from a book's own text, and whether filled metadata helps search. Results are in `metadata/results/`.
- **Why separate:** it's research that needs paid LLM calls and a 2 GB cache; keeping it out of `ingestion/` and the API means the app and the dataset don't change until a method is chosen.
- **Gave up:** filled fields in the app for now. Nothing in `data/books/` comes from these experiments.

**Metadata experiments split books by author, and methods never see the title page or Gutenberg's summary.** (2026-12-07)
- **Why:** with a random split, books by the same author (often volumes of the same work) land on both sides and share headings, which flatters copying methods (kNN headings scored about 21% higher). The title page prints the year and Gutenberg's summaries state the century in almost every case, so either would hand methods the answer.
- **Gave up:** comparability with published numbers that used random splits; ours are lower for that reason.

**The year question asks for this edition's year, and the year is read from the printed pages.** (2026-12-07)
- **Why:** catalogs record the edition held, and asking for the "original" year makes a knowledgeable model date the work instead (an 1876 journal held as its 1898 translation). An LLM reading the first and last pages beats the hand-written title-page rule (answers 99% vs 84% of books; exact on 91% vs 87% of its answers) and finds printed years the rule misses.
- **Gave up:** nothing for books with a printed year; for books with none, the year can only be estimated from content (median error 6 to 7 years) and should be shown as an estimate.

**LLM subject headings are mapped to real LCSH on the main heading only, with a similarity cutoff.** (2026-12-07)
- **What:** adapted from Liu et al. 2025: when a heading's main heading (before the first "--") isn't in LCSH or the LC name file, it's swapped for the nearest real main heading if their similarity is at least 0.80 (tuned on books outside the test sample), keeping the subdivisions.
- **Why:** matching whole headings let the subdivision decide ("Samoan Islands -- Description and travel" became "Faroe Islands -- Description and travel"); the cutoff stops swaps to a wrong topic when nothing real is close. It keeps the LLM's accuracy and cuts made-up main headings.
- **Gave up:** a fully real vocabulary: about 3% of main headings stay unofficial, mostly people and places written in a non-authorized form. A two-step method (adapted from DNB-AI, SemEval-2025 LLMs4Subjects) reaches 0% but matches the catalog less often.

**Headings are also judged blind, because exact match undercounts.** (2026-12-07)
- **Why:** a catalog record lists only a few of the many correct headings, so a right but different heading scores zero against it. A blind LLM judge, given the book's text but not the record or the source, rates whether a cataloger would assign each heading; the record's own headings are mixed in as a check.
- **Gave up:** a human judge for now; two LLM judges from different companies give the same ranking (agreement kappa .60).

**Search queries for the benchmark are written from the book's pages, never from any summary, class, or heading.** (2026-12-07)
- **Why:** queries written from the fields being compared would favor whichever catalog card they came from. LLM agents read each book's table of contents, introduction, conclusion, and 10 pages spread through the full text, and wrote two whole-book queries and one topic query without the title or author.
- **Gave up:** human-written queries; the queries and the generated summaries are both LLM-written and may share wording habits.
