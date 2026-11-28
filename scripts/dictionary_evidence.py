"""Find source glosses supported in the requested South Estonian variety."""

import json
import re
import sqlite3
import unicodedata


LOCALITIES = {
    "vro": set("V Har Kan Krl Plv Räp Rõu Urv Vas".split()),
    "mulgi": set("M Hel Hls Krk Pst Trv".split()),
    "tartu": set("T TLä TId Kam KodT Luk MMgT Nõo Ote Puh Ran Rõn San TMr Võn".split()),
    "seto": {"Se"},
    "leivu": {"Lei"},
    "lutsi": {"Lut"},
    "kraasna": {"Kra"},
}
SHARED_SOURCES = {"eki_ems_dictionary", "eki_vms_dictionary"}
USAGE_SOURCES = {"smugri4_mulgi_dictionary", "smugri4_seto_dictionary"}
# Mostly re-encodes synaq headword/gloss pairs; the original record is preferred as primary evidence.
DERIVED_SOURCES = {"smugri4_vasted_n"}
WIKI_SOURCE = "fiu_vrowiki"
WIKI_DICT_SOURCE = "fiu_vrowiki_dictionary"
SENSE_BOUNDARY = re.compile(r"\|\||(?<!\S)(?:\d+|[IVX]+|[a-z])\s*\.(?=\s)")


def normalized(text: str) -> str:
    return unicodedata.normalize("NFC", " ".join(text.split()))


def wiki_gloss(et_title: str, en_title: str) -> str:
    parts = []
    if et_title and et_title.strip():
        parts.append(f"et: {normalized(et_title)}")
    if en_title and en_title.strip():
        parts.append(f"en: {normalized(en_title)}")
    return " | ".join(parts)


def verified_wiki_evidence(lewn_conn: sqlite3.Connection | None, sense: dict) -> tuple[str, dict] | None:
    if lewn_conn is None or sense.get("lang") != "vro":
        return None
    entry_id = sense.get("entry_id") or ""
    gloss = normalized(sense.get("dictionary_gloss") or "")
    if not entry_id or not gloss:
        return None
    has_table = lewn_conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='vrowiki_articles'"
    ).fetchone()
    if not has_table:
        return None
    row = lewn_conn.execute(
        """SELECT vro_title, vro_lemma, et_title, en_title, qid, lead_extract, is_disambig
           FROM vrowiki_articles WHERE entry_id = ?""",
        (entry_id,),
    ).fetchone()
    if row is None:
        return None
    vro_title, vro_lemma, et_title, en_title, qid, lead_extract, is_disambig = row
    if is_disambig:
        return None
    expected_gloss = wiki_gloss(et_title, en_title)
    if not expected_gloss or gloss != expected_gloss:
        return None
    example = normalized(sense.get("dictionary_example") or "")
    norm_extract = normalized(lead_extract or "")
    if example and example != norm_extract:
        return None
    proof: dict[str, str] = {"dictionary_gloss": expected_gloss, "wiki_title": vro_title}
    if qid:
        proof["qid"] = qid
    if example:
        proof["dictionary_example"] = example
    proposed_lemma = normalized(sense.get("lemma") or "")
    chosen_lemma = proposed_lemma if proposed_lemma.lower() == vro_lemma.lower() else vro_lemma
    return chosen_lemma, proof


def evidence_options(
    conn: sqlite3.Connection, rowid: int, lang: str, source: str, raw_entry: str, localities: str
) -> list[dict]:
    if source in SHARED_SOURCES and any(
        column[1] == "source_evidence" for column in conn.execute("PRAGMA table_info(dict_definitions)")
    ):
        options = []
        for gloss, encoded in conn.execute(
            """SELECT definition_text, source_evidence FROM dict_definitions
               WHERE entry_rowid=? AND target_lang='et' AND source_evidence IS NOT NULL ORDER BY id""",
            (rowid,),
        ):
            for proof in json.loads(encoded):
                locality = proof["locality"]
                if locality not in LOCALITIES.get(lang, set()):
                    continue
                option = {"dictionary_gloss": normalized(gloss), "dictionary_locality": locality}
                if proof.get("example"):
                    option["dictionary_example"] = normalized(proof["example"])
                options.append(option)
        return options

    glosses = list(dict.fromkeys(
        normalized(gloss) for (gloss,) in conn.execute(
            "SELECT definition_text FROM dict_definitions WHERE entry_rowid=? AND target_lang='et' ORDER BY id",
            (rowid,),
        ) if gloss and gloss.strip()
    ))
    if source == "eki_vms_dictionary":
        # VMS links the entry's localities to its gloss when there is a single gloss.
        places = LOCALITIES.get(lang, set()).intersection(json.loads(localities or "[]"))
        if len(glosses) != 1 or not places:
            return []
        return [{"dictionary_gloss": glosses[0], "dictionary_locality": ", ".join(sorted(places))}]
    if source != "eki_ems_dictionary":
        options = []
        seen_et: set[str] = set()
        for gloss in glosses:
            seen_et.add(gloss)
            options.append({"dictionary_gloss": gloss})
        seen_en: set[str] = set()
        for (en_gloss,) in conn.execute(
            "SELECT definition_text FROM dict_definitions WHERE entry_rowid=? AND target_lang='en' ORDER BY id",
            (rowid,),
        ):
            norm_en = normalized(en_gloss) if en_gloss and en_gloss.strip() else ""
            if norm_en and norm_en not in seen_et and norm_en not in seen_en:
                seen_en.add(norm_en)
                options.append({"dictionary_gloss": norm_en, "dictionary_gloss_lang": "en"})
        return options

    # EMS rows share the full article. Associate each locality-filtered example
    # with the preceding gloss, stopping at numbered senses and sub-senses.
    article = normalized(raw_entry or "")
    matches = []
    for gloss in glosses:
        occurrences = list(re.finditer(r"(?<!\w)" + re.escape(gloss) + r"(?!\w)", article))
        matches.extend((m.start(), m.end(), gloss, len(occurrences) == 1) for m in occurrences)
    options = []
    for example, locality in conn.execute(
        "SELECT source_text, locality FROM dict_examples WHERE entry_rowid=? AND lang=? ORDER BY id",
        (rowid, lang),
    ):
        if not LOCALITIES.get(lang, set()).intersection((locality or "").split(", ")):
            continue
        example = normalized(example)
        if not example or article.count(example) != 1:
            continue
        start = article.index(example)
        preceding = [match for match in matches if match[1] <= start]
        if not preceding:
            continue
        gloss_start, gloss_end, gloss, unique = max(preceding, key=lambda match: (match[1], -match[0]))
        if not unique or SENSE_BOUNDARY.search(article[gloss_end:start]):
            continue
        option = {
            "dictionary_gloss": gloss,
            "dictionary_example": example,
            "dictionary_locality": locality,
        }
        qualifier = re.search(r"\(([^()]*)\)\s*$", article[:gloss_start])
        if qualifier:
            option["dictionary_qualifier"] = qualifier[1]
        options.append(option)
    return options


def verified_evidence(
    conn: sqlite3.Connection | None, sense: dict, lewn_conn: sqlite3.Connection | None = None,
    *, dictionary_rowid: int | None = None,
) -> tuple[str, dict] | None:
    if sense.get("source_slug") == WIKI_SOURCE:
        return verified_wiki_evidence(lewn_conn, sense)
    gloss = normalized(sense.get("dictionary_gloss") or "")
    if conn is None or not sense.get("entry_id") or not gloss or sense.get("source_slug") in USAGE_SOURCES:
        return None
    sql = """SELECT id, headword, source_slug, raw_entry, localities
             FROM dict_entries WHERE entry_id=? AND lang=? AND source_slug=? AND lookup_key!=''"""
    params = (sense["entry_id"], sense["lang"], sense.get("source_slug"))
    if dictionary_rowid is not None:
        sql += " AND id=?"
        params += (dictionary_rowid,)
    row = conn.execute(sql, params).fetchone()
    if row is None:
        return None
    rowid, headword, source, raw_entry, localities = row
    example = normalized(sense.get("dictionary_example") or "")
    for option in evidence_options(conn, rowid, sense["lang"], source, raw_entry, localities):
        if option["dictionary_gloss"] != gloss:
            continue
        if option.get("dictionary_example", "") == example:
            return headword, option
        if source not in SHARED_SOURCES and example:
            for source_text, locality in conn.execute(
                "SELECT source_text, locality FROM dict_examples WHERE entry_rowid=? AND lang=?",
                (rowid, sense["lang"]),
            ):
                if normalized(source_text) == example:
                    proof = dict(option, dictionary_example=example)
                    if locality:
                        proof["dictionary_locality"] = locality
                    return headword, proof
    return None

def verified_corpus_usage(conn, lang, headword, unit_id, quote):
    """Verify a cited passage and exact headword against a same-variety corpus row."""
    if conn is None or not headword or not unit_id or not quote or not conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='corpus_units'"
    ).fetchone():
        return None
    row = conn.execute(
        "SELECT text, source_slug, lid_lang, lid_conf FROM corpus_units WHERE unit_id=? AND lang=?",
        (unit_id, lang),
    ).fetchone()
    if not row or (row[2] and row[2] != lang and (row[3] or 0) >= 700):
        return None
    text = normalized(quote)
    if text not in normalized(row[0]):
        return None
    headword = re.sub(r"[´`|]", "", normalized(headword.lower()))
    cleaned = re.sub(r"[´`|]", "", text.lower())
    if not headword or not re.search(r"(?<!\w)" + re.escape(headword) + r"(?!\w)", cleaned):
        return None
    usage = {"unit_id": unit_id, "quote": text, "source_slug": row[1], "lang": lang}
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='corpus_translations'").fetchone():
        usage["human_translations_et"] = [r[0] for r in conn.execute("""
            SELECT t.translated_text FROM corpus_translations t JOIN corpus_units u ON u.id=t.unit_rowid
            WHERE u.unit_id=? AND t.lang=? AND t.target_lang='et' AND t.origin='human'
            ORDER BY t.reliability DESC, t.id LIMIT 2
        """, (unit_id, lang))]
    return usage
