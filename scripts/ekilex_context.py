"""Cache Standard Estonian sense definitions for use as review context."""
import json
import sqlite3
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import build_opener

from audit_exact_links import NoRedirect, get_ekilex_json
from dictionary_evidence import normalized


def fetch_definitions(get, lemma):
    word_ids = sorted(set(get(f"word/ids/{quote(lemma, safe='')}/eki/est")))
    senses = {}
    for word_id in word_ids:
        details = get(f"word/details/{word_id}/eki")
        word = details["word"]
        if word["lang"] != "est" or normalized(word["wordValue"]) != lemma:
            continue
        for lexeme in details["lexemes"]:
            meaning_id = lexeme.get("meaningId")
            if meaning_id is None or lexeme.get("datasetCode") != "eki":
                continue
            definitions = senses.setdefault(meaning_id, set())
            for group in (lexeme.get("meaning") or {}).get("definitionLangGroups") or []:
                for definition in group.get("definitions") or []:
                    if (definition.get("lang") == "est" and definition.get("public")
                            and "eki" in (definition.get("datasetCodes") or []) and definition.get("value")):
                        definitions.add(normalized(definition["value"]))
    return [{"meaning_id": mid, "definitions": sorted(defs)} for mid, defs in sorted(senses.items())]


def cached_lookup(cache_path, key):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    opener = build_opener(NoRedirect)
    unavailable = False

    def lookup(lemma):
        nonlocal unavailable
        with sqlite3.connect(cache_path) as cache:
            cache.execute("CREATE TABLE IF NOT EXISTS sense_definitions (lemma TEXT PRIMARY KEY, senses TEXT NOT NULL)")
            row = cache.execute("SELECT senses FROM sense_definitions WHERE lemma=?", (lemma,)).fetchone()
            if row:
                return json.loads(row[0])
            if unavailable:
                return []
            try:
                senses = fetch_definitions(lambda path: get_ekilex_json(opener, key, path), lemma)
            except (URLError, TimeoutError):
                print("Ekilex context lookup unavailable. Continuing with local and corpus evidence.", flush=True)
                unavailable = True
                return []
            cache.execute("INSERT OR IGNORE INTO sense_definitions VALUES (?,?)",
                          (lemma, json.dumps(senses, ensure_ascii=False)))
            return senses

    return lookup
