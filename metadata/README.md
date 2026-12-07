# Metadata in-filling

Experiments on filling a book's missing catalog fields from its own text: the Library of Congress
Classification (main class and subclass), the publication year, and Library of Congress Subject Headings
(LCSH), plus generated summaries and whether filled metadata helps search. It's research code, not part of
the app; nothing here changes `data/books/` or the index.

Results: `results/RESULTS.md` (summary), `results/*.json` (full scores), `results/figures/`.

## Setup in one paragraph

3,473 Project Gutenberg nonfiction books in 10 languages (`data/books/`). Methods see only the book's own
words (table of contents, introduction, conclusion, 6 passages), never the title page or Gutenberg's summary,
except in experiments that test exactly that. Books are split into 5 folds by first author, so no method is
scored on a book by an author it trained on. LLM conditions and the judges run on a fixed 500-book test sample
(stratified by language); the main methods also run on all books. `data.py` holds the books, gold labels and
splits that every script shares.

## Scripts, in run order

| Step | Script | What it does | Cost |
|---|---|---|---|
| 1 | `embed.py` | Embeds each book's text with 4 multilingual models | local, ~30 min per model |
| 2 | `heads.py` | Non-LLM methods out-of-fold: baselines, kNN, logistic/ridge, MLP, GraphSAGE, Chou & Chu (2022)'s pipeline | local |
| 3 | `llm.py` | LLM in-filling: one call per book returns class, year, and headings as JSON; conditions for masking, names, title only, ranked top 3, subclass | ~$0.0002 to $0.001 per book |
| 4 | `validity.py` | Checks LLM headings against id.loc.gov | free, slow |
| 5 | `ground.py` | Maps unofficial main headings to the nearest real LCSH (cutoff tuned on non-test books) | local |
| 6 | `select.py` | Two-step method: the LLM picks its headings from retrieved real LCSH | one call per book |
| 7 | `original_publication.py`, `momen.py` | Year from the printed first and last pages, against Gutenberg's own "Original Publication" field | ~$0.002 per book |
| 8 | `summaries.py`, `summary_overlap.py` | Generated summaries; overlap with Gutenberg's (ROUGE-L, BERTScore) | ~$0.0004 per book |
| 9 | `query_packets.py` | Packets for LLM agents that write search queries from each book's pages; collects them | agent time |
| 10 | `retrieval.py` | Search benchmark: the app's catalog card with fields real, removed, or filled | local |
| 11 | `judge.py`, `judge_second.py` | Blind judging of headings (packets, then scores) by two LLM judges | agent time / ~$2 |
| 12 | `score.py`, `subclass.py`, `analysis.py` | Scores everything; subclass level; per language, agreement, eras, cost | local |
| 13 | `figures.py` | Figures in `results/figures/` | local |

Run any script as `python -m metadata.<name>`; each one's docstring gives its options.

## Cache

Everything expensive is cached in `metadata/cache/` (gitignored, ~2 GB): embeddings, every LLM answer,
judge packets and ratings, and downloaded first and last pages. Reruns read the cache and cost nothing; delete a
folder to redo that step. API calls need `OPENROUTER_API_KEY` in the environment.

## Caveats

- Gold labels are imperfect: catalog classes and headings have their own errors, and the title-page year is
  the edition's year, not the work's.
- Gutenberg's books are old and famous, so LLMs partly remember them; scores on a modern collection will be
  lower.
- The heading judges are LLMs; their agreement with each other is moderate (kappa .60).
