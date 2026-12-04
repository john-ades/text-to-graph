"""Transfer readings by grammatical subject and contextual sense."""

import re

from .clause_rules import forms_for, key

# Sell, buy and give, in subject-role order.
FORMS = {
    "en": ("sell", "buy", "give"),
    "fr": ("vendre", "acheter", "donner"),
    "es": ("vender", "comprar compro", "dar"),
    "de": ("verkaufen", "kaufen", "geben schenken"),
    "da": ("sælge", "købe", "give"),
    "it": ("vendere", "comprare acquistare", "dare regalare"),
    "pt": ("vender", "comprar", "dar"),
    "ru": ("продать продавать", "купить покупать", "дать дарить подарить"),
    "ar": ("باع باعت", "اشترى اشترت", "أعطى أعطت منح منحت"),
    "id": ("menjual", "membeli", "memberi memberikan"),
    "ms": ("menjual", "membeli", "memberi memberikan"),
}
LITERAL_ITEMS = {
    "map",
    "carte",
    "mapa",
    "karte",
    "landkarte",
    "kort",
    "peta",
    "mappa",
    "карта",
    "خريطة",
    "book",
    "livre",
    "libro",
    "buch",
    "bog",
    "buku",
    "livro",
    "книга",
    "كتاب",
    "telescope",
    "télescope",
    "telescopio",
    "camera",
    "caméra",
    "cámara",
    "kamera",
    "фотоаппарат",
    "камеру",
    "كتابًا",
    "كتابا",
    "ticket",
}
DEFINITIONS = {
    "LOAN": "someone temporarily giving or receiving something intended to be returned",
    "SALE": "buying or selling goods for payment or an agreed price",
    "GIFT": "giving an item to a recipient, as a transfer of possession",
}


def frame_for(lang, lemma):
    for forms, frame in zip(
        FORMS.get(lang, ()),
        (
            ("SALE", "SELLER", "GOODS"),
            ("SALE", "BUYER", "GOODS"),
            ("GIFT", "GIVER", "ITEM"),
        ),
    ):
        if key(lemma, lang) in forms_for(forms, lang):
            return frame


def literal(reader, frame, text, start, end, item, *, offset):
    occurrence = (frame, offset + start, offset + end)
    if occurrence in reader.transfer_readings:
        return reader.transfer_readings[occurrence]
    if item and item.casefold() in LITERAL_ITEMS:
        reader.transfer_readings[occurrence] = True
        return True
    label = {
        "LOAN": "temporary_loan",
        "SALE": "sale_for_payment",
        "GIFT": "gift_transfer",
    }[frame]
    instructions = (
        "Determine the sense of the target expression in its original sentence. "
        f"Choose {label} when it describes {DEFINITIONS[frame]}. "
        "The event can be questioned, denied, reported, or hypothetical. "
        + (
            {
                "SALE": "Accepting an explanation or promoting an idea is other. ",
                "GIFT": "Answering a question or performing a speech is other. ",
            }.get(frame, "")
        )
        + "Choose other for any different sense, a figurative use, or discussion of the expression itself. Return just the template."
    )
    answer = reader.classify(
        "transfer_sense", text, {"sense": (start, end)}, (label, "other"), instructions
    )
    accepted = answer["sense"] == label
    reader.transfer_readings[occurrence] = accepted
    return accepted


def word_mention(text, start, end):
    """Distinguish a quoted expression from a speaker's quoted action."""
    for match in re.finditer(r'“[^”]*”|„[^“”]*[“”]|«[^»]*»|"[^"]*"|‘[^’]*’', text):
        if match.start() < start and end <= match.end():
            prefix = text[: match.start()].rstrip()
            return bool(
                re.search(
                    r"\b(?:words?|phrase|expression|term|verb|wörter|wort|ausdruck|"
                    r"verbe|mots?|palabras?|expresión|parol[ae]|espressione|"
                    r"palavras?|expressão|ordet|ordene|udtryk|kata|ungkapan|"
                    r"perkataan|слово|слова|выражение|كلمة|الكلمة|عبارة|العبارة)"
                    r"\s*[:：]?\s*$",
                    prefix,
                    re.IGNORECASE,
                )
            )
    return False


CLAIM_OBJECTS = {
    "de": "geschichte ausrede erklärung behauptung lüge",
    "en": "story excuse explanation claim lie",
    "es": "historia excusa explicación",
    "pt": "história desculpa explicação",
    "da": "historie forklaring undskyldning",
}


def belief_reading(lang, item, clause, *, separated=False):
    if not item or item.casefold() not in CLAIM_OBJECTS.get(lang, "").split():
        return False
    if lang == "de" and not separated:
        return False
    # An account can itself be bought as a work, including from its author.
    commercial = r"\b(?:euro[s]?|dollars?|pfund|verlag|redaktion|rechte|autor(?:in)?|publisher|rights|editorial|direitos|forlag)\b|[€$£]"
    if re.search(commercial, clause, re.IGNORECASE):
        return False
    if item.casefold() in {"story", "historia", "história", "geschichte", "historie"}:
        # Bare narrative objects may also be works for sale. A possessive,
        # demonstrative, dative or negative supplies the idiomatic context.
        cues = r"\b(?:his|her|their|your|that|not|never|no|não|essa|esta|esa|su|nicht|ihm|ihr|mir|dir|seine|ihre|ikke|hans|hendes)\b|n[’']t\b"
        if re.search(cues, clause, re.IGNORECASE):
            return True
        # A bare German separable purchase of a story admits both readings.
        return None if lang == "de" else False
    return True
