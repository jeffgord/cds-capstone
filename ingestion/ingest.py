"""Build a Project Gutenberg dataset modelled on OpenSquare's ingestion output.

For a random subset of nonfiction books in several languages, writes data/books/{id}.json with, in one flat record:
  - bibliographic metadata, including Gutenberg's summary and subject headings
  - parts extracted from the book: ToC, introduction, passages from across the book, conclusion,
    index terms

Which books are used, and how their texts are fetched, lives in download_full_texts.py. Texts saved
in data/raw/full-texts/ by that script are reused; others are downloaded and processed in memory
without being saved. data/books/ is cleared on each run so it always matches the current subset,
unless --resume is given: then books already in data/books/ are kept and skipped. Use it only to
finish an interrupted run, with the same code and --limit.

Usage: python ingestion/ingest.py [--limit N] [--resume]   (at most N books per language; default: LIMITS)
"""

import argparse
import html
import json
import re
import shutil
import tarfile
from collections import Counter

from tqdm import tqdm

from download_full_texts import DATA, LIMITS, RAW, download_text, fetch, load_subset

RDF_URL = "https://www.gutenberg.org/cache/epub/feeds/rdf-files.tar.bz2"
SUMMARIES = RAW / "summaries.json"
BOOKS = DATA / "books"

PAGE = 2500  # characters in roughly one printed page; OpenSquare's extraction worked in pages

# Not anchored to line start: some files have a byte-order mark before the asterisks, or four of them.
START_MARKER = re.compile(r"\*{3,} ?START OF TH(E|IS) PROJECT GUTENBERG.*$", re.M)
END_MARKER = re.compile(r"\*{3,} ?END OF TH(E|IS) PROJECT GUTENBERG", re.M)


def heading(names, cased=True):
    """Regex for a heading line with one of `names`. Either the line is only that word (any case, but
    capitalized; optional trailing period or colon; optionally marked up as _italics_, =bold= or
    ~spaced~), or it's an all-caps line containing it, like "AUTHOR'S PREFACE." or "V. CONCLUSION--
    BENEFITS OF SUNDAY-SCHOOLS." All-caps title-page credits ending in "BY" ("WITH AN INTRODUCTION BY")
    don't count. Chinese has no case, so with cased=False only the bare-word form counts: otherwise every
    short line containing 序 ("preface", but also part of 秩序, "order") would be a heading."""
    # The bare word mustn't start lowercase, so a wrapped sentence ending "...the\ncontents." isn't one.
    # Leading space may be the wide Chinese space (U+3000).
    exact = rf"^[ \t\u3000]*[_=~]?(?!(?-i:[a-zß-ÿά-ώ]))(?:{names})[.:]?[_=~]?[.:]?[ \t\u3000]*$"
    all_caps = rf"^(?=[^\n]*\b(?:{names})\b)(?![^\n]*\bBY[ \t]*$)[^a-zά-ώ\n]{{1,70}}$"
    return re.compile(rf"(?i:{exact})|{all_caps}" if cased else rf"(?i:{exact})", re.M)


# Section heading words per book language, from a survey of 50 books per language. Accents are often
# missing or old-fashioned ("INTRODUCÇÃO"), so both spellings are listed. In Italian, Spanish and
# Portuguese a bare "INDICE" is the table of contents; only "INDICE ALFABETICO" and the like is an index.
HEADING_WORDS = {
    "en": {
        "toc": "CONTENTS|TABLE OF CONTENTS",
        "intro": "INTRODUCTION|INTRODUCTORY|PREFACE|PREFATORY|FOREWORD|PROLOGUE",
        "conclusion": "CONCLUSION|CONCLUDING|AFTERWORD|EPILOGUE|FINALE|FINAL THOUGHTS",
        "index": "INDEX",
    },
    "fr": {
        # Not "TABLE DES NOMS" or "TABLE DES GRAVURES": an index or a list of illustrations.
        "toc": "TABLE DES MATIÈRES|TABLE DES MATIERES|TABLE(?![ \t]+DES[ \t]+(?:NOMS|GRAVURES|ILLUSTRATIONS|PLANCHES|FIGURES|CARTES))|SOMMAIRE",
        "intro": "INTRODUCTION|PRÉFACE|PREFACE|AVANT-PROPOS|AVERTISSEMENT|PROLOGUE",
        "conclusion": "CONCLUSION|ÉPILOGUE|EPILOGUE",
        "index": "INDEX|TABLE ALPHABÉTIQUE|TABLE ALPHABETIQUE|TABLE DES NOMS",
    },
    "de": {
        "toc": "INHALT|INHALTSVERZEICHNIS|INHALTSVERZEICHNISS|INHALTSVERZEICHNIß|INHALTS-VERZEICHNIS"
        "|INHALTS-VERZEICHNISS|INHALTS-VERZEICHNIß|INHALTSÜBERSICHT|INHALTS-ÜBERSICHT",
        "intro": "EINLEITUNG|VORWORT|VORREDE|EINFÜHRUNG|VORBEMERKUNG",
        "conclusion": "SCHLUSS|SCHLUSSWORT|SCHLUSSBETRACHTUNG|NACHWORT",
        "index": "REGISTER|SACHREGISTER|NAMENREGISTER|PERSONENREGISTER|INDEX",
    },
    "nl": {
        "toc": "INHOUD|INHOUDSOPGAVE|INHOUDSTAFEL",
        "intro": "INLEIDING|VOORWOORD|VOORREDE|VOORBERICHT",
        "conclusion": "BESLUIT|SLOTWOORD|NAWOORD|SLOTBESCHOUWING",
        "index": "REGISTER|NAAMREGISTER|ZAAKREGISTER|BLADWIJZER",
    },
    "fi": {
        "toc": "SISÄLLYS|SISÄLLYSLUETTELO|SISÄLTÖ",
        "intro": "JOHDANTO|JOHDATUS|ESIPUHE|ALKULAUSE|ALKUSANAT",
        "conclusion": "LOPPUSANAT|LOPPULAUSE|JÄLKISANAT|LOPPUPÄÄTÖS",
        "index": "HAKEMISTO|HENKILÖHAKEMISTO|ASIAHAKEMISTO",
    },
    "it": {
        "toc": "INDICE|SOMMARIO",
        "intro": "INTRODUZIONE|PREFAZIONE|PROEMIO|AVVERTENZA|PREMESSA|PROLOGO",
        "conclusion": "CONCLUSIONE|CONCLUSIONI|EPILOGO",
        "index": "INDICE ALFABETICO|INDICE DEI NOMI|INDICE ANALITICO|INDICE ONOMASTICO",
    },
    "es": {
        "toc": "ÍNDICE|INDICE|SUMARIO",
        "intro": "INTRODUCCIÓN|INTRODUCCION|PRÓLOGO|PROLOGO|PREFACIO|PROEMIO|ADVERTENCIA",
        "conclusion": "CONCLUSIÓN|CONCLUSION|EPÍLOGO|EPILOGO",
        "index": "ÍNDICE ALFABÉTICO|INDICE ALFABETICO|ÍNDICE ONOMÁSTICO|INDICE ONOMASTICO",
    },
    "pt": {
        "toc": "ÍNDICE|INDICE|SUMMARIO|SUMÁRIO",
        "intro": "INTRODUCÇÃO|INTRODUÇÃO|PREFÁCIO|PREFACIO|PRÓLOGO|PROLOGO|ADVERTÊNCIA|ADVERTENCIA|PREÂMBULO|PREAMBULO",
        "conclusion": "CONCLUSÃO|EPÍLOGO|EPILOGO",
        "index": "ÍNDICE ALFABÉTICO|INDICE ALFABETICO|INDICE ALPHABETICO|ÍNDICE ONOMÁSTICO|INDEX",
    },
}
HEADING_WORDS["zh"] = {  # traditional and simplified; most of these classical texts have no headings at all
    "toc": "目錄|目录",
    "intro": "序|自序|序言|前言|引言",
    "conclusion": "跋|後記|后记|結論|结论",
    "index": "索引",
}
HEADING_WORDS["el"] = {  # monotonic, capitals without accents and with them, katharevousa forms ("ΠΙΝΑΞ")
    "toc": "ΠΕΡΙΕΧΟΜΕΝΑ|Περιεχόμενα|ΠΙΝΑΞ ΠΕΡΙΕΧΟΜΕΝΩΝ|ΠΙΝΑΚΑΣ ΠΕΡΙΕΧΟΜΕΝΩΝ|ΠΙΝΑΞ|Πίναξ|ΠΙΝΑΚΑΣ|Πίνακας",
    "intro": "ΠΡΟΛΟΓΟΣ|Πρόλογος|ΕΙΣΑΓΩΓΗ|Εισαγωγή|ΠΡΟΛΕΓΟΜΕΝΑ|Προλεγόμενα",
    "conclusion": "ΕΠΙΛΟΓΟΣ|Επίλογος|ΣΥΜΠΕΡΑΣΜΑ|Συμπέρασμα|ΣΥΜΠΕΡΑΣΜΑΤΑ|Συμπεράσματα",
    "index": "ΕΥΡΕΤΗΡΙΟΝ|Ευρετήριον|ΕΥΡΕΤΗΡΙΟ|Ευρετήριο",
}
HEADINGS = {lang: {kind: heading(names, cased=lang != "zh") for kind, names in words.items()}
            for lang, words in HEADING_WORDS.items()}
MIN_INDEX_TERMS = 10  # fewer means the "index" heading was something else, like a table column

SPREAD_POINTS = 6  # evenly spaced points through the body to take a short passage from
SPREAD_CHARS = 400  # size of each of those passages

INLINE_MARKERS = re.compile(r"\[(?:Illustration|Page|Pg\.?|Footnote|Sidenote)[^\]]*\]", re.I)
# Paragraphs that aren't the book's own text: digitization credits, transcriber's notes, and lists of
# illustrations.
CREDITS = re.compile(
    r"produced by|transcribed|transcriber|proofread|scanned|e-?text|@|www\.|https?:|italic|frontispiece|to face page"
    r"|transkription|trascrittore|trascrizione|transcripción|transcrição|transcriptor",
    re.I,
)
MAX_DIGIT_SHARE = 0.05  # paragraphs with more digits than this are tables, errata or lists of page numbers
MIN_WORDS = 20  # shorter paragraphs are title-page lines, headings or separators
# Chinese has no spaces between words: its characters count as about half a word each, and unwrapping its
# fixed-width lines mustn't put a space between two characters (or Chinese punctuation).
HAN = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
CJK_WRAP = re.compile(r"(?<=[\u3000-\u9fff\uf900-\ufaff\uff00-\uffef])\s+(?=[\u3000-\u9fff\uf900-\ufaff\uff00-\uffef])")
# Words for "chapter", "part", "book", "letter" in our languages, and for "page(s)" in ToC entries.
TOC_WORDS = (
    "chapter|chap|part|book|lecture|section|letter|chapitre|livre|partie|lettre|kapitel|abschnitt|teil|buch"
    "|brief|hoofdstuk|deel|boek|luku|osa|kirja|capitolo|capítulo|capitulo|cap|parte|libro|lettera|carta"
)
PAGE_WORDS = r"pages?|pp?\.|pag\.?|pág\.?|págs\.?|s\.|seite|blz\.?|bladz\.?|sivu"
# "Chapter 1.", "CHAP. II.--", "10.", "§ I.", or a ditto mark for the label above ('"  II.--') at the start
# of a ToC entry. Roman numerals are uppercase only, so words like "Mill." aren't mistaken for one.
TOC_LABEL = re.compile(rf"^(?:[\"»]\s*)?(?:§\s*)?(?:(?i:(?:{TOC_WORDS})\.?)\s+)?(?:[IVXLCDM]+|\d+)\s*[.:)\]—-]+\s*")
# Trailing page number or range, with padding, dot leaders or a colon, sometimes labelled ("Page 1",
# "pp. 1-5", "Pag. 3") or with a ditto mark for the label above ('Pag. 3' then '"  12'). Lowercase roman
# page numbers ("Prefazione.... Pag. v") only after dot leaders or a label, so words like "civil" survive.
TOC_PAGE_NUMBER = re.compile(
    rf"(?:\s+|\s*\.{{2,}}\s*|\s*[:,]\s*)(?:(?:{PAGE_WORDS})\s*)?(?:[\"»]\s*)?\d+(?:\s*[-–]\s*\d+)?$"
    rf"|(?:\s*\.{{2,}}\s*|\s+(?:{PAGE_WORDS})\s*)(?-i:[ivxlc]+)$",
    re.I,
)
TOC_JUNK = re.compile(
    rf"(?:{TOC_WORDS}|page|pages|páginas|págs|pag|seite|bladz|blz|sivu|contents|inhalt|inhoud|sisällys|indice|índice"
    rf"|table|sommaire|sommario)?\.?\s*[\dIVXLCDM.]*",
    re.I,
)


# Publication year. Gutenberg's `issued` is only the date a book was added to Gutenberg, so the original
# year is guessed from the summary and the title page (offline: no other catalogs). Based on
# ingestion/publication_years.py, which also tried Open Library and Wikidata.
YEAR = re.compile(r"(?<!\d)(1[4-9]\d\d|20[0-2]\d)(?!\d)")
# "published in 1916" in Gutenberg's summary (English for every language).
SUMMARY_YEAR = re.compile(r"\b(?:published|written|printed|issued|composed|appeared|released)\b[^.]{0,40}?\b(1[4-9]\d\d)\b", re.I)
# "written in the late 19th century": a range the year must fall in, with 10 years' margin.
SUMMARY_ERA = re.compile(r"\b(early|mid|late)[- ](1[5-9]|20)(?:st|nd|rd|th) century", re.I)
# Imprint lines on a title page: publishers, printing towns and their words, in our languages.
# Place names are whole words, so "parisien" in a sentence isn't Paris.
IMPRINT = re.compile(
    r"press|publish|printed|copyright|edition|\bsons\b|company|\bco\.|imprim|librair|éditeur|verlag|druck"
    r"|auflage|uitg|drukk|kustan|kirjapaino|painos|editor|tipogr|\btip\.|edizion|imprenta|edición|typogr"
    r"|\btyp\.|edição|livraria|εκδοτ|εκδοσ|εκδόσ|τυπογρ|τύποις|τυποις|βιβλιοπωλ|φεξη|\b(?:αθηναις|αθηναι|αθηνα|london|new york|boston|philadelphia|chicago|edinburgh|oxford|cambridge"
    r"|paris|leipzig|berlin|wien|münchen|stuttgart|amsterdam|leiden|haarlem|gravenhage|rotterdam|helsingissä"
    r"|helsinki|porvoo|porvoossa|milano|firenze|torino|roma|napoli|venezia|madrid|barcelona|buenos aires"
    r"|méxico|lisboa|porto|coimbra|rio de janeiro)\b",
    re.I,
)
# "First published 1922", "Erste Auflage 1901": the first edition, preferred over later impressions.
FIRST_EDITION = re.compile(
    r"first (?:published|edition|printed|issued)|erste auflage|première édition|eerste druk|ensimmäinen painos"
    r"|prima edizione|primera edici[oó]n|primeira edi[cç]ão",
    re.I,
)
TITLE_PAGE = 6000  # characters at the start of the book that count as the title page
TITLE_BLOCK = 160  # longer blocks (between blank lines) are prose, whose years are mostly what the book is about
# "1822-1899", "1873-", "-1882", "1505?-1581?" at the end of an author's catalog name.
AUTHOR_DATES = re.compile(r"(\d{3,4})?\??-(\d{3,4})?\??$")


def load_summaries():
    """Return {book_id: summary}. The summaries are auto-generated by Gutenberg and only available in
    the RDF archive, which takes ~20s to scan, so the result is cached in data/raw/summaries.json.
    Delete that file after re-downloading the archive, or new books will have no summary."""
    if SUMMARIES.exists():
        return {int(k): v for k, v in json.loads(SUMMARIES.read_text(encoding="utf-8")).items()}
    summaries = read_summaries(fetch(RDF_URL, RAW / "rdf-files.tar.bz2"))
    SUMMARIES.write_text(json.dumps(summaries, ensure_ascii=False), encoding="utf-8")
    return summaries


def read_summaries(path):
    print("Reading RDF archive for summaries (first run only)...", flush=True)
    out = {}
    with tarfile.open(path, "r:bz2") as tar:
        for member in tar:
            if not member.isfile():
                continue
            rdf = tar.extractfile(member).read().decode("utf-8")
            summary = re.search(r"<pgterms:marc520>(.*?)</pgterms:marc520>", rdf, re.S)
            if summary:
                text = html.unescape(summary.group(1))
                book_id = int(member.name.split("/")[2])  # cache/epub/{id}/pg{id}.rdf
                out[book_id] = text.replace("(This is an automatically generated summary.)", "").strip()
    return out


def split_list(field):
    return [item.strip() for item in field.split(";") if item.strip()]


def build_metadata(row, summary):
    """Map a catalog row to a JSON record, using OpenSquare's field names where one fits."""
    book_id = int(row["Text#"])
    title, _, subtitle = row["Title"].partition("\n")

    contributors = []
    for i, author in enumerate(split_list(row["Authors"]), start=1):
        role = re.search(r"\s*\[(.+)\]$", author)
        contributors.append({
            "name": author[: role.start()] if role else author,
            "role": role.group(1) if role else "Author",
            "order": i,
        })

    # Bookshelves are Gutenberg's broad genre groupings, the closest match to OpenSquare's `subjects`.
    shelves = [s.removeprefix("Category: ") for s in split_list(row["Bookshelves"])]

    return {
        "gutenberg_id": book_id,
        "title": title.strip(),
        "subtitle": " ".join(subtitle.split()),
        "contributors": contributors,
        "language": row["Language"],
        "issued": row["Issued"],  # Gutenberg release date, not original publication date
        "description": summary,
        "subjects": list(dict.fromkeys(shelves)),
        "topic_subjects": split_list(row["Subjects"]),  # Library of Congress subject headings
        "locc": split_list(row["LoCC"]),
        "url": f"https://www.gutenberg.org/ebooks/{book_id}",
    }


def plausible_years(record):
    """(earliest, latest, latest for a posthumous edition): the years the book can have been published in.
    From age 15 of its first author to 10 years after their death, and before the year it was added to
    Gutenberg (years in that year are digitization notes). A posthumous edition only has to come before
    the Gutenberg release. Without author dates, the era the summary names (with 10 years' margin) is
    used instead; it's machine-written and often describes the book's subject rather than its date, so
    author dates win when there are both."""
    released = int(record["issued"][:4]) - 1 if record["issued"][:4].isdigit() else 2100
    lo, hi = 1450, released
    authors = [c["name"] for c in record["contributors"] if c["role"] == "Author"]
    dates = AUTHOR_DATES.search(authors[0]) if authors else None
    era = SUMMARY_ERA.search(record["description"] or "")
    if dates and any(dates.groups()):
        born, died = dates.groups()
        lo = max(lo, int(born) + 15) if born else lo
        hi = min(hi, int(died) + 10) if died else hi
    elif era:
        start = (int(era.group(2)) - 1) * 100 + {"early": 0, "mid": 33, "late": 66}[era.group(1).lower()]
        lo, hi = max(lo, start - 10), min(hi, start + 34 + 10)
    return lo, hi, released


def publication_year(body, record):
    """The book's original publication year and where it came from, or None for both. A year the summary
    states comes first: it's usually the first edition, while the title page shows the edition that was
    scanned. Then the title page's imprint lines ("London: Macmillan, 1916", "Leipzig, Verlag ..., 1902"),
    then any year on the title page. On a title page the last year is usually the imprint; earlier ones
    tend to be dates the book is about, except a "first published" line, which beats later impressions.
    Years outside plausible_years() or in the book's own title don't count, and neither do digitization
    credits. Imprint lines may be posthumous editions, so only they may be after the author's death."""
    lo, hi, posthumous = plausible_years(record)
    in_title = set(YEAR.findall(f"{record['title']} {record['subtitle']}"))
    fits = lambda y, latest=hi: lo <= int(y) <= latest and y not in in_title
    stated = [int(y) for y in SUMMARY_YEAR.findall(record["description"] or "") if fits(y)]
    if stated:
        return {"published_year": min(stated), "published_year_source": "summary"}
    blocks = re.split(r"\n\s*\n", clean(body[:TITLE_PAGE]))
    short = [b for b in blocks if len(" ".join(b.split())) <= TITLE_BLOCK]  # title pages are centered with spaces
    lines = [line for b in short for line in b.splitlines() if not CREDITS.search(line)]
    first = [int(y) for line in lines if FIRST_EDITION.search(line) for y in YEAR.findall(line) if fits(y, posthumous)]
    imprint = [int(y) for line in lines if IMPRINT.search(line) for y in YEAR.findall(line) if fits(y, posthumous)]
    anywhere = [int(y) for line in lines for y in YEAR.findall(line) if fits(y)]
    year = min(first) if first else max(imprint or anywhere, default=None)
    return {"published_year": year, "published_year_source": "title_page" if year else None}


def strip_boilerplate(text):
    """Keep only the text between Gutenberg's START and END markers. Returns None if they're missing."""
    text = text.replace("\r\n", "\n")
    start, end = START_MARKER.search(text), END_MARKER.search(text)
    if not start or not end:
        return None
    body = text[start.end() : end.start()]
    # Older files also have an "End of the Project Gutenberg EBook of ..." line before the END marker.
    footer = re.search(r"^End of (the )?Project Gutenberg", body, re.M | re.I)
    return body[: footer.start() if footer else None].strip()


def clean(text):
    """Remove [Page 4]-style markers and _italic_ underscores."""
    text = INLINE_MARKERS.sub("", text)
    return re.sub(r"_([^_]+?)_", r"\1", text)


def truncate(text, limit):
    """Cut `text` to at most `limit` characters, at a sentence end if there's one in the second half."""
    if len(text) <= limit:
        return text
    text = text[:limit]
    sentence_end = max(text.rfind(". "), text.rfind("。"))
    return text[: sentence_end + 1] if sentence_end > limit // 2 else text.rsplit(" ", 1)[0]


def prose(text, limit=PAGE):
    """About `limit` characters of real paragraphs from the start of `text`, each unwrapped onto one line.
    Skips title-page lines, headings, separators, credits and digit-heavy tables or lists."""
    out, size = [], 0
    for para in re.split(r"\n\s*\n", clean(text)):
        para = CJK_WRAP.sub("", " ".join(para.split()))
        if len(para.split()) + len(HAN.findall(para)) // 2 < MIN_WORDS or CREDITS.search(para):
            continue
        if sum(ch.isdigit() for ch in para) > len(para) * MAX_DIGIT_SHARE:
            continue
        if out and size + len(para) > limit:
            break
        out.append(truncate(para, limit))  # only the first paragraph can be cut short
        size += len(para)
    return "\n\n".join(out)


def index_terms(block):
    """Top-level index entries without page numbers, picked evenly across the alphabet up to about a page.
    Indented sub-entries ("pressure of", "description of") are dropped: they mean little without their entry."""
    lines = [line for line in clean(block).splitlines() if line.strip()]
    indent = lambda line: len(line) - len(line.lstrip())
    top_indent = indent(lines[0]) if lines else 0  # an index starts with a top-level entry
    entries = []
    for line in lines:
        if indent(line) < top_indent:
            break  # the index is over: what follows is ads, transcriber's notes, etc.
        if indent(line) > top_indent:
            continue
        line = re.sub(r"[\d\-–]+", "", line)  # page numbers and ranges
        line = re.sub(r"\bff?\b\.?", "", line)  # "23 f." / "23ff." (and following pages)
        line = re.sub(r"\s*[,;]\s*(?=[,;.]|$)", "", " ".join(line.split())).strip(" ,;.:")
        if len(line) > 2:
            entries.append(line)
    entries = list(dict.fromkeys(entries))
    if len(entries) < MIN_INDEX_TERMS:
        return []
    step = max(1, sum(len(e) for e in entries) // PAGE + 1)
    return entries[::step]


def toc_entries(block):
    """One chapter title per line, without page numbers, padding or chapter labels."""
    entries = []
    for line in clean(block).splitlines():
        line = " ".join(line.split())
        line = TOC_PAGE_NUMBER.sub("", TOC_LABEL.sub("", line)).strip(" .-—")
        # Skip bare labels/numbers, and lines with no word in them ("______", "pp. 128-131").
        if not TOC_JUNK.fullmatch(line) and re.search(r"[^\W\d_]{3}", line) and not line.lower().startswith("pp."):
            entries.append(line)
    kept, size = [], 0
    for entry in entries:  # up to about two pages
        size += len(entry)
        if size > 2 * PAGE:
            break
        kept.append(entry)
    return kept


def extract_sample(body, language="en"):
    """Parts of the book that represent its content, as separate fields (empty/None when not found):
    table of contents, introduction, short passages from evenly spaced points through the book,
    conclusion, and terms from the back-of-book index.

    The ToC/intro/conclusion part follows OpenSquare's PDF extraction, which looked for the ToC and
    intro in the first 30 pages and the conclusion in the last 50. There is no fallback for a missing
    introduction or conclusion: a book's first page of prose is often a catalogue heading or a
    dedication, and its last page is usually footnotes, an index or a bibliography.

    `language` picks the heading words (HEADING_WORDS). French, Italian, Spanish and Portuguese books
    usually put the ToC at the end, so the last 30% is searched when there's none near the start.
    """
    h = HEADINGS[language]
    indexes = list(h["index"].finditer(body, int(len(body) * 0.7)))
    index_starts = {m.start() for m in indexes}  # "INDICE ALFABETICO" also matches the Italian ToC word
    tocs = [m for m in h["toc"].finditer(body) if m.start() not in index_starts]
    front = [m for m in tocs if m.start() < min(30 * PAGE, len(body) // 2)]
    back = [m for m in tocs if m.start() > len(body) * 0.7]
    toc = front[0] if front else back[0] if back else None
    back_toc = toc.start() if toc and not front else None

    toc_list = []
    after_toc = toc_end = 0  # where the body starts after a front ToC; where any ToC ends
    if toc:
        # The ToC ends at the first run of 3+ blank lines, or a separator line like "* * * * *", not
        # counting blank lines right after the heading. Capped at 10 pages for ToCs that run straight
        # into the text (Summa Theologica).
        toc_start = toc.end() + len(re.match(r"\s*", body[toc.end() :]).group())
        block = re.split(r"\n(?:[ \t]*\n){3,}|\n[ \t]*(?:\* *){3,}\n", body[toc_start:], maxsplit=1)[0][: 10 * PAGE]
        toc_list = toc_entries(block)
        toc_end = toc_start + len(block)
        if back_toc is None:
            after_toc = toc_end

    # A preface often comes before the ToC, so search from the start, skipping headings inside the ToC.
    intro = next(
        (m for m in h["intro"].finditer(body, 0, 30 * PAGE) if not toc or not toc.start() <= m.start() < toc_end),
        None,
    )
    introduction = prose(body[intro.end() :]) if intro else ""

    # The text ends at an index or a ToC at the back, whichever comes first. The passages also skip the
    # last 10% when there's neither (notes, appendices, etc.).
    ends = [m.start() for m in indexes[-1:]] + ([back_toc] if back_toc is not None else [])
    text_end = min(ends, default=len(body))
    body_end = text_end if ends else int(len(body) * 0.9)
    passages = []
    for i in range(1, SPREAD_POINTS + 1):
        point = after_toc + (body_end - after_toc) * i // (SPREAD_POINTS + 1)
        paragraph_start = body.find("\n\n", point)  # don't start mid-paragraph
        if 0 <= paragraph_start < body_end:
            passages.append(prose(body[paragraph_start : paragraph_start + 10 * PAGE], SPREAD_CHARS))

    # Unlike the passages, the conclusion can be in the last 10%; it just has to come before any index
    # or back ToC.
    conclusions = list(h["conclusion"].finditer(body, max(after_toc, text_end - 50 * PAGE), text_end))
    conclusion = prose(body[conclusions[-1].end() : text_end]) if conclusions else ""

    # A French index ("TABLE ALPHABÉTIQUE") often comes just before the ToC at the back.
    index = body[indexes[-1].end() : back_toc if back_toc and back_toc > indexes[-1].start() else None] if indexes else ""

    return {
        "table_of_contents": toc_list,
        "introduction": introduction or None,
        "passages": [p for p in passages if p],
        "conclusion": conclusion or None,
        "index_terms": index_terms(index) if index else [],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, help="most books to write per language (default: LIMITS in download_full_texts.py)")
    parser.add_argument("--resume", action="store_true", help="keep books already in data/books/ and skip them (finish an interrupted run)")
    args = parser.parse_args()

    rows = load_subset()
    summaries = load_summaries()
    limits = {lang: min(n, args.limit or n) for lang, n in LIMITS.items()}
    print(f"{len(rows)} nonfiction texts in the catalog; writing up to {limits}.", flush=True)

    if not args.resume:
        shutil.rmtree(BOOKS, ignore_errors=True)
    BOOKS.mkdir(parents=True, exist_ok=True)

    written = dict.fromkeys(LIMITS, 0)
    skipped = 0
    available = Counter(row["Language"] for row in rows)
    progress = tqdm(total=sum(min(n, available[lang]) for lang, n in limits.items()), unit="book")
    for row in rows:
        if written[row["Language"]] >= limits[row["Language"]]:
            continue
        book_id = int(row["Text#"])
        path = BOOKS / f"{book_id}.json"
        if args.resume and path.exists():
            written[row["Language"]] += 1
            progress.update()
            continue

        text = download_text(book_id)
        body = strip_boilerplate(text) if text else None
        if not body:
            reason = "no plain text on mirror" if text is None else "no START/END markers"
            tqdm.write(f"[Skipped] {book_id}: {reason}")
            skipped += 1
            continue

        meta = build_metadata(row, summaries.get(book_id, ""))
        book = {**meta, **publication_year(body, meta), **extract_sample(body, row["Language"])}
        path.write_text(json.dumps(book, indent=2, ensure_ascii=False), encoding="utf-8")
        written[row["Language"]] += 1
        progress.update()
    progress.close()

    print(f"Done. Written: {written}, skipped: {skipped}. Output in {BOOKS}")


if __name__ == "__main__":
    main()
