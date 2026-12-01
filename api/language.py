"""Which language a search query is in, so results default to books in that language.

Only our ten languages are considered, which makes short queries much more reliable. Most queries are
a few words, and confidence on those is low, so anything under MIN_CONFIDENCE counts as English: a wrong
guess hides every book in the right language, while English is what most queries are. The threshold was
picked on the queries in tests/test_language.py (83 of 100 right at 0.5)."""
from lingua import Language, LanguageDetectorBuilder

LANGUAGES = {
    "en": Language.ENGLISH, "fr": Language.FRENCH, "de": Language.GERMAN, "nl": Language.DUTCH,
    "fi": Language.FINNISH, "it": Language.ITALIAN, "es": Language.SPANISH, "pt": Language.PORTUGUESE,
    # Each the only one of ours in its script, so even a one-character query is detected with confidence 1.
    "zh": Language.CHINESE, "el": Language.GREEK,
}
CODES = {language: code for code, language in LANGUAGES.items()}
MIN_CONFIDENCE = 0.5

_detector = LanguageDetectorBuilder.from_languages(*LANGUAGES.values()).build()


def detect(query: str) -> str:
    """The query's language code, or "en" when the detector isn't confident."""
    best = max(_detector.compute_language_confidence_values(query), key=lambda c: c.value)
    return CODES[best.language] if best.value >= MIN_CONFIDENCE else "en"
