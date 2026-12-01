"""Query language detection on 100 realistic queries, mostly short, modelled on titles and subjects in
data/books/. Names and words that are the same in several languages should fall back to English, since
there's no reliable signal. Guards the threshold in api/language.py: at 0.5, 83 of 100 are right."""
from api.language import detect

# (query, expected language)
QUERIES = [
    # English (30)
    ("history of the french revolution", "en"),
    ("civil war", "en"),
    ("herbal remedies", "en"),
    ("travel in africa", "en"),
    ("ancient rome", "en"),
    ("bee keeping", "en"),
    ("how to train a dog", "en"),
    ("women's suffrage", "en"),
    ("slavery in america", "en"),
    ("cooking recipes", "en"),
    ("world war 1 letters home", "en"),
    ("astronomy for beginners", "en"),
    ("life of abraham lincoln", "en"),
    ("electricity", "en"),
    ("gardening", "en"),
    ("the history of music", "en"),
    ("native american legends", "en"),
    ("sailing ships", "en"),
    ("philosophy of mind", "en"),
    ("child psychology", "en"),
    ("mining accidents", "en"),
    ("the bible and science", "en"),
    ("arctic exploration", "en"),
    ("medieval castles", "en"),
    ("diseases of horses", "en"),
    ("what causes earthquakes", "en"),
    ("books about the ocean", "en"),
    ("socialism", "en"),
    ("a journey through japan", "en"),
    ("evolution of man", "en"),
    # French (10)
    ("histoire de la nouvelle-france", "fr"),
    ("la guerre de 1914", "fr"),
    ("voyage en egypte", "fr"),
    ("le monde de la mer", "fr"),
    ("suffrage universel", "fr"),
    ("les pirates", "fr"),
    ("vie de benjamin franklin", "fr"),
    ("la cour de françois 1er", "fr"),
    ("l'esclavage aux antilles", "fr"),
    ("mémoires d'un voyageur", "fr"),
    # German (10)
    ("geschichte der philosophie", "de"),
    ("die großen mächte", "de"),
    ("reise nach griechenland", "de"),
    ("meeresfische", "de"),
    ("der krieg 1870", "de"),
    ("ägyptische kunst", "de"),
    ("erziehung und schule", "de"),
    ("riesen und drachen der vorzeit", "de"),
    ("das leben in der vergangenheit", "de"),
    ("tiere", "de"),
    # Dutch (10)
    ("reis door sumatra", "nl"),
    ("de afstamming van den mensch", "nl"),
    ("indrukken van finland", "nl"),
    ("politieke partijen in nederland", "nl"),
    ("sterrenkunde", "nl"),
    ("een reis naar korea", "nl"),
    ("het leven der dieren", "nl"),
    ("heldensagen en legenden", "nl"),
    ("geschiedenis van holland", "nl"),
    ("luchtreizen", "nl"),
    # Finnish (8)
    ("suomen historia", "fi"),
    ("matka arabiaan", "fi"),
    ("suomen vapaussota", "fi"),
    ("eläinten taudit", "fi"),
    ("kertomuksia lapsille", "fi"),
    ("sotavankina saksassa", "fi"),
    ("kotitalous", "fi"),
    ("raamattu", "fi"),
    # Italian (9)
    ("storia di milano", "it"),
    ("la vita di garibaldi", "it"),
    ("viaggio in lapponia", "it"),
    ("la peste", "it"),
    ("la rivoluzione del 1848", "it"),
    ("storia del canto", "it"),
    ("le pietre preziose", "it"),
    ("la spedizione di carlo VIII", "it"),
    ("libro della divina dottrina", "it"),
    # Spanish (9)
    ("historia de america", "es"),
    ("viajes por filipinas", "es"),
    ("vida de jesus", "es"),
    ("la guerra injusta", "es"),
    ("los ferrocarriles de argentina", "es"),
    ("descubrimiento de america", "es"),
    ("colecciones de minerales", "es"),
    ("la rebelión de los guaraníes", "es"),
    ("el río", "es"),
    # Portuguese (8)
    ("descobrimentos dos portugueses", "pt"),
    ("história de portugal", "pt"),
    ("educação da mocidade", "pt"),
    ("as mulheres portuguesas", "pt"),
    ("os índios do brasil", "pt"),
    ("filosofia política", "pt"),
    ("psicologia infantil", "pt"),
    ("cartas sobre a educação", "pt"),
    # Names and ambiguous words: no reliable signal, so English (6)
    ("napoleon", "en"),
    ("garibaldi", "en"),
    ("karl marx", "en"),
    ("revolution", "en"),
    ("jerusalem", "en"),
    ("titian", "en"),
]


def test_detection_accuracy():
    assert len(QUERIES) == 100
    right = sum(detect(q) == expected for q, expected in QUERIES)
    assert right >= 80, f"only {right} of 100 detected right"


def test_english_queries_stay_english():
    # A wrong non-English guess hides every English book, so this side must stay nearly perfect.
    sent_elsewhere = [q for q, expected in QUERIES if expected == "en" and detect(q) != "en"]
    assert len(sent_elsewhere) <= 2, sent_elsewhere


def test_unsure_means_english():
    assert detect("napoleon") == "en"
    assert detect("historia de la independencia de América") == "es"


def test_chinese_and_greek_are_detected_from_their_script():
    # The only languages of ours in these scripts, so even one character or word is certain.
    for q in ["中國歷史", "中国的历史", "史", "孔子", "老子 道德經"]:
        assert detect(q) == "zh", q
    for q in ["Ιστορία της Ελλάδας", "φιλοσοφία", "Ομηρος", "Πλάτων"]:
        assert detect(q) == "el", q
    assert detect("history of china") == "en" and detect("Geschichte Griechenlands") == "de"
