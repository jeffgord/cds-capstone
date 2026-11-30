"""publication_year() in ingestion/ingest.py: the cases found while checking ~100 real books by hand."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ingestion"))
from ingest import publication_year  # noqa: E402


def book(author="Smith, John, 1850-1920", issued="2015-01-01", description="", title="A Book"):
    return {"title": title, "subtitle": "", "issued": issued, "description": description,
            "contributors": [{"name": author, "role": "Author"}]}


def year(body, **record):
    return publication_year(body, book(**record))["published_year"]


def test_summary_year_comes_first():
    out = publication_year("LONDON: MACMILLAN, 1910.", book(description="A history published in 1902."))
    assert out == {"published_year": 1902, "published_year_source": "summary"}


def test_imprint_line_beats_other_title_page_years():
    assert year("THE HISTORY\n\n1066 AND ALL THAT\n\nLONDON: MACMILLAN AND CO.\n1902.") == 1902
    assert year("NAPOLI—Tipografia Moderna 1900\n\n1887.") == 1900


def test_first_edition_beats_later_impressions():
    assert year("First Published March 1922.\nSecond Impression February 1923.") == 1922


def test_years_in_prose_dont_count():
    prose = ("Tout ceci pour accompagner l'étude de l'œuvre de Monet, étude que je puis dire commencée en 1880, "
             "suivie d'année en année jusqu'aux derniers travaux de l'artiste, et bien au-delà.")
    assert year(prose) is None


def test_centered_title_page_isnt_prose():
    title_page = "                 LONDON:\n            E. & F. N. SPON, 46 CHARING CROSS.\n        NEW YORK: 446 BROOM STREET.\n                    1879."
    assert year(title_page) == 1879


def test_place_names_are_whole_words():
    # "parisien" isn't Paris, so 1918 (his death) loses to the copyright line.
    assert year("parisien. Il décède le 5 octobre 1918.\n\nCopyright 1913", author="Garros, Roland, 1888-1918") == 1913


def test_years_must_fit_the_author():
    assert year("1850.", author="Doe, Jane, 1880-1950") is None  # before she was 15
    assert year("Lisboa, 1937.", author="Doe, Jane, 1800-1850") == 1937  # imprint lines may be posthumous
    assert year("1937.", author="Doe, Jane, 1800-1850") is None  # a bare year may not


def test_years_in_the_title_and_release_year_dont_count():
    assert year("1814.", title="La rivoluzione di Milano dell'Aprile 1814") is None
    assert year("Transcribed in 2015.\n\n2015", author="Doe, Jane", issued="2015-01-01") is None
