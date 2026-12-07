"""API contract tests. Uses a FakeSearcher, so no model or index is needed: python -m pytest tests/"""
import json

import pytest
from fastapi.testclient import TestClient

from api import books as B
from api.app import create_app
from api.searchers import ChunkHit

BOOKS = B.load_books()
IDS = sorted(BOOKS)


class FakeSearcher:
    """Returns several chunks per book (like the index's summary + passage docs), best first."""

    def __init__(self, n_books=40):
        self.hits = []
        for i, gid in enumerate(IDS[:n_books]):
            score = 0.9 - i * 0.01
            self.hits.append(ChunkHit(gid, score, "summary", None, f"Title: x | Author: y | Summary: z"))
            self.hits.append(ChunkHit(gid, score - 0.005, "passage", 0, "Title: x | Subjects: y | Excerpt: some text"))

    def search(self, query, n, source_lang=None):
        return self.hits[:n]

    def similarity(self, query, texts):
        # Longer texts score higher, so tests can tell which one should win.
        return [min(len(t) / 1000, 1.0) for t in texts]

    def info(self):
        return {"searcher": "fake", "model": "none", "n_vectors": len(self.hits), "score_kind": "cosine"}


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(searcher=FakeSearcher()))


def test_health(client):
    body = client.get("/api/health").json()
    assert body["ready"] is True and body["n_books"] == len(BOOKS) and body["searcher"] == "fake"


def test_search_contract(client):
    body = client.get("/api/search", params={"q": "  bees  and honey ", "k": 5}).json()
    assert body["query"] == "bees and honey"
    assert body["has_more"] is True
    assert len(body["results"]) == 5
    r = body["results"][0]
    assert {"rank", "gutenberg_id", "score", "matched_via", "passage_index", "snippet", "book"} <= r.keys()
    assert {"title", "authors", "added_year", "description", "subjects", "topic_subjects", "locc", "url", "cover_url"} <= r["book"].keys()
    assert [x["rank"] for x in body["results"]] == [1, 2, 3, 4, 5]


def test_one_result_per_book_and_pages_dont_overlap(client):
    p1 = client.get("/api/search", params={"q": "x", "k": 10}).json()["results"]
    p2 = client.get("/api/search", params={"q": "x", "k": 10, "offset": 10}).json()["results"]
    ids = [r["gutenberg_id"] for r in p1 + p2]
    assert len(ids) == len(set(ids)) == 20
    assert p2[0]["rank"] == 11


def test_last_page_has_no_more(client):
    body = client.get("/api/search", params={"q": "x", "k": 10, "offset": 30}).json()
    assert len(body["results"]) == 10 and body["has_more"] is False


def test_k_is_clamped(client):
    big = TestClient(create_app(searcher=FakeSearcher(n_books=80)))
    assert len(big.get("/api/search", params={"q": "x", "k": 500}).json()["results"]) == 50


def test_bad_requests(client):
    assert client.get("/api/search", params={"q": "   "}).status_code == 400
    assert client.get("/api/search", params={"q": "x", "k": 0}).status_code == 422
    assert client.get("/api/books/999999999").status_code == 404


def test_no_index_is_503():
    app = create_app(load_in_background=False)
    c = TestClient(app)
    assert c.get("/api/health").json()["ready"] is False
    assert c.get("/api/search", params={"q": "x"}).status_code == 503


def test_snippet_never_shows_the_embedding_header(client):
    for r in client.get("/api/search", params={"q": "x", "k": 20}).json()["results"]:
        assert not (r["snippet"] or "").startswith("Title:")


def test_snippet_prefers_book_text():
    rec = {"description": "A summary.", "passages": ["First passage.", "Second."]}
    assert B.snippet(rec, "passage", 1, "Title: t | Excerpt: other") == "Second."
    assert B.snippet(rec, "summary", None, "Title: t | Summary: s") == "A summary."
    assert B.snippet(rec, None, None, "Title: t | Excerpt: chunk text") == "chunk text"
    assert B.snippet({"passages": []}, None, None, None) is None


def test_book_detail(client):
    gid = IDS[0]
    d = client.get(f"/api/books/{gid}").json()
    assert d["gutenberg_id"] == gid and "table_of_contents" in d and "has_text" in d


@pytest.mark.parametrize("raw, shown", [
    ("Sylvain, Adrien, 1826-1914", "Adrien Sylvain (1826-1914)"),
    ("Yonge, Charlotte M. (Charlotte Mary), 1823-1901", "Charlotte M. Yonge (1823-1901)"),
    ("Davy, Humphry, Sir, 1778-1829", "Sir Humphry Davy (1778-1829)"),
    ("Birkenhead, Frederick Edwin Smith, Earl of, 1872-1930", "Frederick Edwin Smith, Earl of Birkenhead (1872-1930)"),
    ("Bryce, James Bryce, Viscount, 1838-1922", "James Bryce, Viscount Bryce (1838-1922)"),
    ("Holbach, Paul Henri Thiry, baron d', 1723-1789", "Paul Henri Thiry, baron d'Holbach (1723-1789)"),
    ("Thomas, Aquinas, Saint, 1225?-1274", "Saint Thomas Aquinas (1225?-1274)"),
    ("Smith, Cecil Harcourt-, Sir, 1859-1944", "Sir Cecil Harcourt-Smith (1859-1944)"),
    ("Jones, William, F.S.A.", "William Jones, F.S.A."),
    ("Bull, Thomas, -1858", "Thomas Bull (died 1858)"),
    ("Black, Madeleine, 1873-", "Madeleine Black (born 1873)"),
    ("Intercollegiate Peace Association", "Intercollegiate Peace Association"),
    ("McCormick & Co. (Baltimore, Md.)", "McCormick & Co. (Baltimore, Md.)"),
    ("Brooklyn (New York, N.Y.). Committee of Ten", "Brooklyn (New York, N.Y.). Committee of Ten"),
])
def test_display_name(raw, shown):
    assert B.display_name(raw) == shown


LCC = B.load_lcc()


@pytest.mark.parametrize("code, trail", [
    ("BV", ["B", "BV"]), ("DS", ["D", "DS"]), ("T", ["T"]), ("d501", ["D", "D1-2027", "D501-680"]),
    ("QA76.73", ["Q", "QA1-939", "QA71-90", "QA75-76.95", "QA75.5-76.95"]),
])
def test_lcc_trail_walks_from_main_class_down(code, trail):
    assert [t["code"] for t in B.lcc_trail(code, LCC)] == trail


@pytest.mark.parametrize("code, label", [
    ("BV", "Practical Theology"), ("DS", "Asia"), ("KF", "Law of the United States"), ("J", "Political Science"),
    ("D501-680", "World War I (1914-1918)"), ("B*", "Philosophy (General)"),
])
def test_lcc_filter_label(code, label):
    assert B.lcc_filter_label(code, LCC) == label


@pytest.mark.parametrize("junk", ["*", "-", "Y", "123", "((", "Ω", ".", "Y12"])
def test_unknown_lcc_filter_has_no_label(junk):
    assert B.lcc_filter_label(junk, LCC) is None


@pytest.mark.parametrize("codes, flt, hit", [
    (["BX100"], "B", True), (["BX100"], "BX", True), (["BX100"], "BV", False),
    (["B105"], "B*", True), (["BX100"], "B*", False),
    (["D530"], "D501-680", True), (["D700"], "D501-680", False), (["DS10"], "D501-680", False),
    (["AC200"], "AC200", True), (["AC201"], "AC200", False),
    ([], "B", False), (["", None], "B", False), (["BX"], "", True),
])
def test_locc_matches(codes, flt, hit):
    assert B.locc_matches(codes, flt) is hit


@pytest.mark.parametrize("code", ["", " ", None, "123", "((", "Y12"])
def test_lcc_trail_never_crashes_on_odd_codes(code):
    assert isinstance(B.lcc_trail(code, LCC), list)


def test_why_scores_each_sentence(client):
    gid = next(g for g in IDS[:40] if BOOKS[g].get("passages") and BOOKS[g].get("description"))
    body = client.get(f"/api/books/{gid}/why", params={"q": "x", "matched_via": "passage", "passage_index": 0}).json()
    assert body["sentences"] and " ".join(x["text"] for x in body["sentences"]) == B.snippet(BOOKS[gid], "passage", 0, None)
    assert all(isinstance(x["score"], float) for x in body["sentences"])


def test_why_errors(client):
    assert client.get(f"/api/books/{IDS[0]}/why", params={"q": " "}).status_code == 400
    assert client.get("/api/books/999999999/why", params={"q": "x"}).status_code == 404

    class NoScorer:
        def search(self, query, n, source_lang=None): return []
        def info(self): return {}
    c = TestClient(create_app(searcher=NoScorer()))
    assert c.get(f"/api/books/{IDS[0]}/why", params={"q": "x"}).status_code == 501


def test_sentences():
    long = "This sentence is long enough to stand alone."
    assert B.sentences(f"{long} {long}  {long}") == [long] * 3
    assert B.sentences(f"{long} (Dr. A. M. Hale, 1890.) {long}") == [long, "(Dr. A. M. Hale, 1890.)", long]
    assert B.sentences(f"{long} The problem...") == [long, "The problem..."]


def test_cors_only_when_configured(monkeypatch):
    origin = {"Origin": "https://ui.example.org"}
    plain = TestClient(create_app(searcher=FakeSearcher()))
    assert "access-control-allow-origin" not in plain.get("/api/health", headers=origin).headers
    monkeypatch.setenv("CORS_ORIGINS", "https://ui.example.org")
    split = TestClient(create_app(searcher=FakeSearcher()))
    assert split.get("/api/health", headers=origin).headers["access-control-allow-origin"] == "https://ui.example.org"


def test_cover_prefers_local_copy(tmp_path):
    rec = BOOKS[IDS[0]]
    assert B.card(rec, {}, covers_dir=tmp_path)["cover_url"].startswith("https://www.gutenberg.org/")
    (tmp_path / f"{IDS[0]}.jpg").write_bytes(b"jpg")
    assert B.card(rec, {}, covers_dir=tmp_path)["cover_url"] == f"/covers/{IDS[0]}.jpg"


def test_ui_files_are_revalidated(client):
    assert client.get("/app.js").headers["cache-control"] == "no-cache"
    assert "cache-control" not in client.get("/api/health").headers


def test_search_within_a_bookshelf(client):
    shelf = next(s for gid in IDS[:40] for s in BOOKS[gid]["subjects"])
    body = client.get("/api/search", params={"q": "x", "shelf": shelf, "k": 50}).json()
    assert body["shelf"] == shelf and body["results"]
    assert all(shelf in r["book"]["subjects"] for r in body["results"])


def test_browse_a_bookshelf_without_a_query():
    c = TestClient(create_app(load_in_background=False))  # browsing needs no model
    shelf = next(s for gid in IDS for s in BOOKS[gid]["subjects"])
    body = c.get("/api/search", params={"shelf": shelf, "k": 5}).json()
    titles = [r["book"]["title"].lower() for r in body["results"]]
    assert titles == sorted(titles) and all(r["score"] is None for r in body["results"])
    assert body["total"] == sum(shelf in BOOKS[g]["subjects"] for g in IDS)


def test_filter_by_lcc_class_and_shelf():
    c = TestClient(create_app(load_in_background=False))
    body = c.get("/api/search", params={"lcc": "j", "k": 50}).json()
    assert body["lcc"] == "J" and body["total"] > 0
    assert all(any(cl["code"] == "J" for cl in r["book"]["classes"]) for r in body["results"])
    shelf = body["results"][0]["book"]["subjects"][0]
    both = c.get("/api/search", params={"lcc": "J", "shelf": shelf, "k": 50}).json()
    assert 0 < both["total"] <= body["total"] and all(shelf in r["book"]["subjects"] for r in both["results"])


def test_card_has_the_estimated_publication_year():
    with_year = next(r for r in BOOKS.values() if r.get("published_year"))
    card = B.card(with_year, LCC)
    assert card["published_year"] == with_year["published_year"]
    assert card["published_year_source"] in ("summary", "title_page")
    assert B.card({"gutenberg_id": 1}, LCC)["published_year"] is None


def test_card_classes_use_main_class_names():
    rec = {"gutenberg_id": 1, "locc": ["JX", "JZ", "D501"]}
    assert [c["label"] for c in B.card(rec, LCC)["classes"]] == ["Political Science", "World History and History of Europe"]


def test_card_skips_empty_codes_and_duplicate_trails():
    card = B.card({"gutenberg_id": 1, "locc": ["BV", "", None, "BV"]}, LCC)
    assert [[t["code"] for t in trail] for trail in card["locc"]] == [["B", "BV"]]


def test_card_without_outline_falls_back_to_the_letter():
    assert B.card({"gutenberg_id": 1, "locc": ["JX"]}, {})["classes"] == [{"code": "J", "label": "J"}]


@pytest.mark.parametrize("junk", ["*", "((", "Ω", "D680-501", "[A-Z]", "X" * 500])
def test_junk_lcc_filter_is_an_empty_list_not_an_error(junk):
    c = TestClient(create_app(load_in_background=False))
    r = c.get("/api/search", params={"lcc": junk})
    assert r.status_code == 200 and r.json()["total"] == 0


def test_filter_by_lcc_range():
    c = TestClient(create_app(load_in_background=False))
    body = c.get("/api/search", params={"lcc": "D501-680", "k": 50}).json()
    assert body["total"] > 0 and body["lcc_label"] == "World War I (1914-1918)"
    assert all(any(cl["code"] == "D" for cl in r["book"]["classes"]) for r in body["results"])


def test_published_years_counts_every_book_once():
    c = TestClient(create_app(load_in_background=False))  # needs no model
    body = c.get("/api/published-years").json()
    decades = [d["decade"] for d in body["decades"]]
    assert decades == list(range(decades[0], decades[-1] + 1, 10))  # every decade, empty ones included
    assert sum(d["count"] for d in body["decades"]) + body["unknown"] == len(BOOKS)


def test_published_years_follow_the_filters_but_keep_the_axis():
    c = TestClient(create_app(load_in_background=False))
    everything = c.get("/api/published-years").json()
    greek = c.get("/api/published-years", params={"lang": "el"}).json()
    n_greek = sum(1 for r in BOOKS.values() if r.get("language") == "el")
    assert sum(d["count"] for d in greek["decades"]) + greek["unknown"] == n_greek
    assert [d["decade"] for d in greek["decades"]] == [d["decade"] for d in everything["decades"]]
    assert c.get("/api/published-years", params={"lang": "xx"}).status_code == 400



def test_search_total_counts_the_books_that_pass_the_filters(client):
    body = client.get("/api/search", params={"q": "history", "lcc": "D"}).json()
    in_d = sum(1 for r in BOOKS.values() if any(str(c).startswith("D") for c in r.get("locc") or []))
    assert body["total"] == in_d and len(body["results"]) <= body["total"]


def _multilingual_client():
    # Fake hits for books in every language: the first 40 English books plus 10 of each other language.
    by_lang = {}
    for gid in IDS:
        by_lang.setdefault(BOOKS[gid].get("language"), []).append(gid)
    fake = FakeSearcher(n_books=0)
    for i, gid in enumerate(by_lang["en"][:40] + [g for lang, ids in by_lang.items() if lang != "en" for g in ids[:10]]):
        fake.hits.append(ChunkHit(gid, 0.9 - i * 0.001, "summary", None, "Title: x | Summary: z"))
    return TestClient(create_app(searcher=fake, multilingual=True))


def test_search_defaults_to_the_query_language():
    c = _multilingual_client()
    body = c.get("/api/search", params={"q": "historia de la independencia de América", "k": 50}).json()
    assert body["detected_language"] == body["language"] == "es"
    assert body["results"] and all(r["book"]["language"] == "es" for r in body["results"])


def test_unsure_query_is_english():
    body = _multilingual_client().get("/api/search", params={"q": "napoleon", "k": 50}).json()
    assert body["language"] == "en" and all(r["book"]["language"] == "en" for r in body["results"])


def test_lang_overrides_detection():
    c = _multilingual_client()
    de = c.get("/api/search", params={"q": "napoleon", "lang": "de", "k": 50}).json()
    assert de["detected_language"] == "en" and de["language"] == "de"
    assert de["results"] and all(r["book"]["language"] == "de" for r in de["results"])
    every = c.get("/api/search", params={"q": "napoleon", "lang": "all", "k": 50}).json()
    assert every["language"] is None and len({r["book"]["language"] for r in every["results"]}) > 1


def test_unknown_lang_is_400():
    assert _multilingual_client().get("/api/search", params={"q": "x", "lang": "xx"}).status_code == 400


def test_browse_shows_all_languages():
    c = TestClient(create_app(load_in_background=False, multilingual=True))
    shelf = next(s for gid in IDS for s in BOOKS[gid]["subjects"])
    body = c.get("/api/search", params={"shelf": shelf, "k": 5}).json()
    assert body["language"] is None and body["total"] == sum(shelf in BOOKS[g]["subjects"] for g in IDS)


def test_health_says_whether_multilingual(client):
    assert client.get("/api/health").json()["multilingual"] is False
    assert _multilingual_client().get("/api/health").json()["multilingual"] is True


def test_english_server_doesnt_detect():
    body = TestClient(create_app(searcher=FakeSearcher())).get("/api/search", params={"q": "historia de España"}).json()
    assert body["detected_language"] is None and body["language"] is None


# ---- feedback ----

@pytest.fixture
def feedback_client(tmp_path):
    path = tmp_path / "feedback.jsonl"
    return TestClient(create_app(searcher=FakeSearcher(), feedback_path=path)), path


def test_feedback_appends_one_line_per_vote(feedback_client):
    client, path = feedback_client
    up = {"query": "  history   of rome ", "gutenberg_id": IDS[0], "vote": "up", "rank": 1, "score": 0.61}
    down = {"query": "history of rome", "gutenberg_id": IDS[1], "vote": "down", "reason_code": "off_topic",
            "reason": " About Greece, not Rome ", "why_opened": True}
    assert client.post("/api/feedback", json=up).status_code == 201
    assert client.post("/api/feedback", json=down).status_code == 201
    lines = [json.loads(l) for l in path.read_text().splitlines()]
    assert [l["vote"] for l in lines] == ["up", "down"]
    assert lines[0]["query"] == "history of rome"  # whitespace collapsed
    assert lines[0]["model"] == "none" and lines[0]["time"]
    assert lines[1]["reason"] == "About Greece, not Rome" and lines[1]["reason_code"] == "off_topic"
    assert lines[1]["why_opened"] is True and lines[0]["why_opened"] is False


def test_feedback_drops_a_reason_on_an_up_vote(feedback_client):
    client, path = feedback_client
    client.post("/api/feedback", json={"query": "q", "gutenberg_id": IDS[0], "vote": "up", "reason_code": "too_broad",
                                       "reason": "typed then liked"})
    line = json.loads(path.read_text())
    assert line["reason"] == "" and line["reason_code"] is None


@pytest.mark.parametrize("body", [
    {"query": "q", "gutenberg_id": IDS[0], "vote": "meh"},
    {"query": "", "gutenberg_id": IDS[0], "vote": "up"},
    {"query": "q", "gutenberg_id": IDS[0], "vote": "down", "reason": "x" * 1001},
    {"query": "q", "vote": "up"},
    {"query": "q", "gutenberg_id": IDS[0], "vote": "down", "reason_code": "boring"},
])
def test_bad_feedback_is_rejected_and_not_saved(feedback_client, body):
    client, path = feedback_client
    assert client.post("/api/feedback", json=body).status_code == 422
    assert not path.exists()


def test_feedback_on_an_unknown_book_is_404(feedback_client):
    client, path = feedback_client
    assert client.post("/api/feedback", json={"query": "q", "gutenberg_id": 999999999, "vote": "up"}).status_code == 404
    assert not path.exists()


def test_filter_by_publication_years():
    c = TestClient(create_app(searcher=FakeSearcher(n_books=len(IDS))))
    body = c.get("/api/search", params={"q": "x", "published_from": 1850, "published_to": 1899, "k": 50}).json()
    assert body["published_from"] == 1850 and body["published_to"] == 1899 and body["results"]
    assert all(1850 <= r["book"]["published_year"] <= 1899 for r in body["results"])
    open_ended = c.get("/api/search", params={"q": "x", "published_to": 1799, "k": 50}).json()["results"]
    assert open_ended and all(r["book"]["published_year"] <= 1799 for r in open_ended)


def test_browse_a_period_without_a_query():
    c = TestClient(create_app(load_in_background=False))  # browsing needs no model
    body = c.get("/api/search", params={"published_from": 1975, "k": 5}).json()
    assert body["total"] == sum(1 for g in IDS if (BOOKS[g].get("published_year") or 0) >= 1975)
    assert all(r["book"]["published_year"] >= 1975 for r in body["results"])
