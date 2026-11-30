"""Ingestion details for Chinese and Greek, which differ from the Latin-script languages: Chinese has no
spaces or case, and Greek headings and imprints use their own words."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ingestion"))
from download_full_texts import wanted  # noqa: E402
from ingest import HEADINGS, prose, publication_year  # noqa: E402


def test_chinese_paragraphs_are_kept_and_unwrapped_without_spaces():
    text = "余讀本草綱目一書，所載種種藥物，至繁且多，\n然其中有近世所難得者，有古方所未用者，\n藥肆往往不備，雖欲購取而無從。"
    out = prose(text)
    assert out and " " not in out  # kept despite having no spaces, and the line breaks joined directly


def test_chinese_headings_are_whole_lines_only():
    intro = HEADINGS["zh"]["intro"]
    assert intro.search("　　序\n")  # indented with the wide Chinese space
    assert not intro.search("天下秩序井然\n")  # 序 inside a word isn't a heading


def test_greek_headings_with_and_without_accents():
    intro = HEADINGS["el"]["intro"]
    assert intro.search("ΠΡΟΛΟΓΟΣ\n") and intro.search("Πρόλογος\n")
    assert not intro.search("πρόλογος\n")  # lowercase alone on a line is a wrapped sentence


def test_greek_imprint_line():
    record = {"title": "Ο Αυτοκράτωρ Ιουστινιανός", "subtitle": "", "issued": "2012-01-01", "description": "",
              "contributors": [{"name": "Karolides, Paulos, 1849-1930", "role": "Author"}]}
    assert publication_year("ΕΝ ΑΘΗΝΑΙΣ 1905\n\n1910", record)["published_year"] == 1905


def test_later_greek_volumes_are_skipped():
    row = {"Type": "Text", "Language": "el", "LoCC": "DF", "Subjects": "Greece -- History"}
    assert wanted({**row, "Title": "Ιστορία της Ελληνικής Επαναστάσεως, Τόμος Α"})
    assert wanted({**row, "Title": "Πελοποννησιακός Πόλεμος, Τόμος πρώτος"})
    assert not wanted({**row, "Title": "Πελοποννησιακός Πόλεμος, Τόμος τρίτος"})
    assert not wanted({**row, "Title": "Νόμοι και Επινομίς, Τόμος Δ"})
