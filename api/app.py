"""Search API + UI server. Run from the repo root:  uvicorn api.app:app --reload
The contract lives in api/README.md; the UI in web/ only talks to the /api routes."""
import os
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api import books as B
from api import feedback as F
from api import language as L
from api.searchers import Searcher, best_per_book, load_searcher

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
MAX_K = 50


class SearcherSlot:
    """Holds the searcher while it loads in the background, so the server (and the UI's "loading" state)
    is up in a second instead of waiting on the model."""

    def __init__(self):
        self.searcher: Searcher | None = None
        self.error: str | None = None
        self.loading = False

    def load(self, loader=load_searcher):
        self.loading = True
        try:
            self.searcher = loader()
        except Exception as e:  # shown in /api/health and the UI, so the cause is visible
            self.error = str(e)
        finally:
            self.loading = False


def create_app(searcher: Searcher | None = None, books_dir: Path = B.BOOKS_DIR, load_in_background: bool = True,
               multilingual: bool | None = None, feedback_path: Path | None = None) -> FastAPI:
    """`multilingual` turns on query language detection: results default to books in the query's language.
    It's for the multilingual index (`python -m api --multilingual` sets SEARCH_MULTILINGUAL=1). The
    English index has no vectors for other languages, so there a detected Spanish query would find nothing."""
    if multilingual is None:
        multilingual = os.getenv("SEARCH_MULTILINGUAL") == "1"
    feedback_path = feedback_path or F.feedback_path()
    app = FastAPI(title="Gutenberg Semantic Search API")
    # Locally the API serves web/ itself (same origin). When the UI is hosted elsewhere, e.g. Cloudflare
    # Pages, list its origin here: CORS_ORIGINS=https://our-site.pages.dev
    origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
    if origins:
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                           allow_headers=["Accept", "Content-Type"])
    books = B.load_books(books_dir)
    outline = B.load_lcc()
    slot = SearcherSlot()
    if searcher is not None:
        slot.searcher = searcher
    elif load_in_background:
        slot.loading = True
        threading.Thread(target=slot.load, daemon=True).start()
    else:
        slot.error = "No searcher configured"
    app.state.slot = slot

    @app.middleware("http")
    async def revalidate_ui_files(request, call_next):
        """Make browsers check for a new index.html, app.js and style.css on every load (a cheap 304
        when unchanged). Without this they guess a cache lifetime and can mix old and new files."""
        response = await call_next(request)
        if not request.url.path.startswith(("/api/", "/covers/")):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/api/health")
    def health():
        info = slot.searcher.info() if slot.searcher else {}
        return {
            "ready": slot.searcher is not None,
            "loading": slot.loading,
            "error": slot.error,
            "n_books": len(books),
            "multilingual": multilingual,  # the UI shows the language menu only then
            **info,
        }

    @app.get("/api/search")
    def search(q: str = "", shelf: str = "", lcc: str = "", lang: str = "", published_from: int | None = None,
               published_to: int | None = None, k: int = Query(10, ge=1), offset: int = Query(0, ge=0)):
        """Semantic search, optionally only among books on one Gutenberg bookshelf and/or in one Library
        of Congress main class (a letter, e.g. "J"). With a filter and no query, it lists the matching
        books by title (no scores), for browsing.

        `lang` limits results to one language ("es"), or "all". Without it, a multilingual server limits
        a search to the query's detected language; browsing (no query) shows all languages.

        `published_from` / `published_to` (years, inclusive, either may be left out) keep only books whose
        estimated publication year is in that range, so books without a year drop out. They also work on
        their own, without a query or other filter, for browsing a period."""
        query = " ".join(q.split())
        shelf = shelf.strip()
        lcc = lcc.strip().upper()
        lang = lang.strip().lower()
        dated = published_from is not None or published_to is not None
        if not query and not shelf and not lcc and not dated:
            raise HTTPException(400, "Empty query")
        if lang and lang != "all" and lang not in L.LANGUAGES:
            raise HTTPException(400, f"Unknown language: {lang}")
        detected = L.detect(query) if multilingual and query else None
        language = None if lang == "all" else lang or detected  # None: every language
        k = min(k, MAX_K)
        started = time.perf_counter()

        def in_years(year) -> bool:
            return year is not None and (published_from is None or year >= published_from) \
                and (published_to is None or year <= published_to)

        def on_filter(gid: int) -> bool:
            record = books.get(gid)
            return record is not None \
                and (not language or record.get("language") == language) \
                and (not dated or in_years(record.get("published_year"))) \
                and (not shelf or shelf in (record.get("subjects") or [])) \
                and B.locc_matches(record.get("locc") or [], lcc)

        if not query:
            return browse(shelf, lcc, language, published_from, published_to, on_filter, k, offset, started)
        if slot.searcher is None:
            raise HTTPException(503, slot.error or "The search model is still loading")
        want = offset + k + 1  # one extra book tells us whether there's a next page

        ranked = best_per_book(slot.searcher, query, want, keep=on_filter)
        page = ranked[offset:offset + k]
        # Every book that passes the filters is ranked (there's no score cutoff), so this is how many books
        # the results come from
        total = sum(1 for gid in books if on_filter(gid))

        results = []
        for i, hit in enumerate(page):
            record = books[hit.gutenberg_id]
            results.append({
                "rank": offset + i + 1,
                "gutenberg_id": hit.gutenberg_id,
                "score": round(hit.score, 4),
                "matched_via": hit.doc_type,
                "passage_index": hit.passage_index,
                "n_passages": len(record.get("passages") or []),
                "snippet": B.snippet(record, hit.doc_type, hit.passage_index, hit.text),
                "book": B.card(record, outline),
            })
        return {
            "query": query,
            "language": language,
            "published_from": published_from,
            "published_to": published_to,
            "detected_language": detected,
            "shelf": shelf or None,
            "lcc": lcc or None,
            "lcc_label": B.lcc_filter_label(lcc, outline) if lcc else None,
            "k": k,
            "offset": offset,
            "took_ms": round((time.perf_counter() - started) * 1000),
            "has_more": len(ranked) > offset + k,
            "total": total,
            "score_kind": slot.searcher.info().get("score_kind"),
            "results": results,
        }

    def browse(shelf: str, lcc: str, language: str | None, published_from: int | None, published_to: int | None,
               on_filter, k: int, offset: int, started: float) -> dict:
        """All books matching the filters, by title. There's no query, so there are no scores."""
        ids = sorted((gid for gid in books if on_filter(gid)), key=lambda gid: (books[gid].get("title") or "").lower())
        page = ids[offset:offset + k]
        return {
            "query": "",
            "language": language,
            "published_from": published_from,
            "published_to": published_to,
            "detected_language": None,
            "shelf": shelf or None,
            "lcc": lcc or None,
            "lcc_label": B.lcc_filter_label(lcc, outline) if lcc else None,
            "k": k,
            "offset": offset,
            "took_ms": round((time.perf_counter() - started) * 1000),
            "has_more": len(ids) > offset + k,
            "total": len(ids),
            "score_kind": None,
            "results": [{
                "rank": offset + i + 1, "gutenberg_id": gid, "score": None, "matched_via": None,
                "passage_index": None, "n_passages": len(books[gid].get("passages") or []), "snippet": None,
                "book": B.card(books[gid], outline),
            } for i, gid in enumerate(page)],
        }

    # The histogram's axis is fixed for the collection, so it doesn't jump when a filter changes. The thin
    # tails (the earliest and latest 1% of dated books) go into the first and last bars, otherwise
    # centuries with a handful of books squeeze the 1850-1950 bulk into a few pixels.
    all_years = sorted(r["published_year"] for r in books.values() if r.get("published_year")) or [1800, 1900]
    first_decade = all_years[len(all_years) // 100] // 10 * 10
    last_decade = all_years[-1 - len(all_years) // 100] // 10 * 10

    @app.get("/api/published-years")
    def published_years(lang: str = "", shelf: str = "", lcc: str = ""):
        """How many books were published in each decade, for the UI's date histogram. The first bar also
        counts every earlier book and the last every later one. Takes the same language, bookshelf and
        class filters as search (no `lang` means every language); `unknown` counts the matching books with
        no estimated year."""
        lang = lang.strip().lower()
        shelf = shelf.strip()
        lcc = lcc.strip().upper()
        if lang and lang != "all" and lang not in L.LANGUAGES:
            raise HTTPException(400, f"Unknown language: {lang}")
        counts = dict.fromkeys(range(first_decade, last_decade + 1, 10), 0)
        unknown = 0
        for record in books.values():
            if (lang and lang != "all" and record.get("language") != lang) \
                    or (shelf and shelf not in (record.get("subjects") or [])) \
                    or not B.locc_matches(record.get("locc") or [], lcc):
                continue
            year = record.get("published_year")
            if year:
                counts[min(last_decade, max(first_decade, year // 10 * 10))] += 1
            else:
                unknown += 1
        return {"decades": [{"decade": d, "count": n} for d, n in counts.items()], "unknown": unknown}

    @app.get("/api/books/{gutenberg_id}")
    def book(gutenberg_id: int):
        record = books.get(gutenberg_id)
        if record is None:
            raise HTTPException(404, "No such book")
        return B.detail(record, outline)

    @app.get("/api/books/{gutenberg_id}/why")
    def why(gutenberg_id: int, q: str = "", matched_via: str | None = None, passage_index: int | None = None):
        """Semantic evidence for one result: the search model scores each sentence of the matched text
        against the query, so the UI can highlight the closest one."""
        query = " ".join(q.split())
        record = books.get(gutenberg_id)
        if not query:
            raise HTTPException(400, "Empty query")
        if record is None:
            raise HTTPException(404, "No such book")
        if slot.searcher is None:
            raise HTTPException(503, slot.error or "The search model is still loading")
        if not hasattr(slot.searcher, "similarity"):
            raise HTTPException(501, "This search backend can't score text")
        started = time.perf_counter()
        quote = B.snippet(record, matched_via, passage_index, None)
        sents = B.sentences(quote) if quote else []
        scores = slot.searcher.similarity(query, sents) if sents else []
        return {
            "gutenberg_id": gutenberg_id,
            "query": query,
            "took_ms": round((time.perf_counter() - started) * 1000),
            "sentences": [{"text": t, "score": round(sc, 4)} for t, sc in zip(sents, scores)],
        }

    @app.post("/api/feedback", status_code=201)
    def feedback(vote: F.Vote):
        """A thumbs up or down on one result, saved as evaluation data (see api/feedback.py)."""
        if vote.gutenberg_id not in books:
            raise HTTPException(404, "No such book")
        model = slot.searcher.info().get("model") if slot.searcher else None
        F.record(vote, model, feedback_path)
        return {"saved": True}

    if B.COVERS_DIR.exists():
        app.mount("/covers", StaticFiles(directory=B.COVERS_DIR), name="covers")
    if WEB_DIR.exists():
        app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


app = create_app()
