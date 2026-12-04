"""Read a versioned, offline index of WordNet interlingual identifiers."""

import json
import lzma
import sqlite3
import tarfile
from contextlib import closing
from functools import lru_cache
from xml.etree import ElementTree as ET

from .catalog import asset_path

ARCHIVES = ("omw-1.4.tar.xz", "odenet.tar.xz", "ru.xml.xz")
INDEX = "lexicon/ili-v1.sqlite"
LANGUAGES = {"en", "fr", "es", "it", "pt", "de", "da", "ru", "id", "ms", "ar", "no"}
ALIASES = {"arb": "ar", "zsm": "ms", "nb": "no"}


def import_xml(db, stream):
    entries, synsets = [], {}
    language = None
    for event, element in ET.iterparse(stream, events=("start", "end")):
        tag = element.tag
        if event == "start":
            if tag == "Lexicon":
                code = element.get("language")
                language = ALIASES.get(code, code)
                if language not in LANGUAGES:
                    return
                db.execute(
                    "INSERT INTO sources VALUES (?,?)",
                    (language, json.dumps(element.attrib)),
                )
            continue
        if tag == "LexicalEntry":
            lemma = element.find("Lemma")
            if lemma is not None:
                pos = lemma.get("partOfSpeech")
                form = lemma.get("writtenForm", "").replace("_", " ").casefold()
                if pos in {"n", "v"}:
                    entries.extend(
                        (form, pos, s.get("synset")) for s in element.findall("Sense")
                    )
            element.clear()
        elif tag == "Synset":
            ili = element.get("ili", "")
            if ili.startswith("i") and ili[1:].isdigit():
                synsets[element.get("id")] = ili
                if language == "en":
                    db.execute(
                        "INSERT OR IGNORE INTO gloss VALUES (?,?,?)",
                        (
                            ili,
                            element.findtext("Definition", ""),
                            element.get("lexfile", ""),
                        ),
                    )
            element.clear()
        elif tag == "Lexicon":
            db.executemany(
                "INSERT OR IGNORE INTO senses VALUES (?,?,?,?)",
                (
                    (language, form, pos, synsets[sid])
                    for form, pos, sid in entries
                    if sid in synsets
                ),
            )
            entries.clear()
            synsets.clear()


def build():
    """Caller holds the setup lock. Publish only a complete index."""
    path = asset_path(INDEX)
    if path.is_file():
        return
    pending = path.with_suffix(".building")
    pending.unlink(missing_ok=True)
    try:
        with closing(sqlite3.connect(pending)) as db:
            db.executescript("""
                CREATE TABLE sources (language, metadata);
                CREATE TABLE gloss (ili TEXT PRIMARY KEY, definition, category);
                CREATE TABLE senses (lang, lemma, pos, ili,
                    PRIMARY KEY (lang, lemma, pos, ili)) WITHOUT ROWID;
            """)
            for name in ARCHIVES:
                archive = asset_path("lexicon/" + name)
                if name.endswith(".xml.xz"):
                    with lzma.open(archive) as stream:
                        import_xml(db, stream)
                else:
                    with tarfile.open(archive, "r|xz") as tar:
                        for member in tar:
                            if member.isfile() and member.name.endswith(".xml"):
                                with tar.extractfile(member) as stream:
                                    import_xml(db, stream)
            db.commit()
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


@lru_cache(maxsize=8192)
def _lookup(path, lang, lemma, pos):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return tuple(
            db.execute(
                """
            SELECT ili, definition, category FROM senses JOIN gloss USING(ili)
            WHERE lang=? AND lemma=? AND pos=? AND definition != '' ORDER BY ili
        """,
                (lang, lemma, pos),
            )
        )


def lookup(lang, lemma, pos):
    path = asset_path(INDEX)
    if lang not in LANGUAGES or not path.is_file():
        return ()
    return _lookup(path.resolve(), lang, lemma.casefold(), pos)
