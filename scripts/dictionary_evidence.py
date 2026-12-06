"""Verify dictionary, Wikipedia, and inflected corpus evidence against `south_estonian.db` and `lewn.db`."""

from __future__ import annotations

import json
import re
import sqlite3

from ortho import canonical_lemmas, normalized, strip_phonetic_marks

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
DERIVED_SOURCES = {"smugri4_vasted_n"}
WIKI_SOURCE = "fiu_vrowiki"
WIKI_DICT_SOURCE = "fiu_vrowiki_dictionary"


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
    conn: sqlite3.Connection, rowid: int, lang: str, source: str, raw_entry: str = "", localities: str = "[]"
) -> list[dict]:
    """Return structured dictionary evidence options for one `dict_entries` rowid."""
    if source in SHARED_SOURCES:
        has_se = any(c[1] == "source_evidence" for c in conn.execute("PRAGMA table_info(dict_definitions)"))
        if has_se:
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
        # Minimal fallback for tiny test fixtures without source_evidence column
        glosses = list(dict.fromkeys(
            normalized(g) for (g,) in conn.execute(
                "SELECT definition_text FROM dict_definitions WHERE entry_rowid=? AND target_lang='et' ORDER BY id",
                (rowid,),
            ) if g and g.strip()
        ))
        places = LOCALITIES.get(lang, set()).intersection(json.loads(localities or "[]"))
        if source == "eki_vms_dictionary" and len(glosses) == 1 and places:
            return [{"dictionary_gloss": glosses[0], "dictionary_locality": ", ".join(sorted(places))}]
        return []

    options = []
    seen: set[tuple[str, str]] = set()
    for tlang, gloss in conn.execute(
        "SELECT target_lang, definition_text FROM dict_definitions WHERE entry_rowid=? ORDER BY id",
        (rowid,),
    ):
        norm_g = normalized(gloss) if gloss and gloss.strip() else ""
        if not norm_g or (tlang, norm_g) in seen:
            continue
        seen.add((tlang, norm_g))
        opt: dict[str, str] = {"dictionary_gloss": norm_g}
        if tlang and tlang != "et":
            opt["dictionary_gloss_lang"] = tlang
        options.append(opt)
    return options


def verified_evidence(
    conn: sqlite3.Connection | None,
    sense: dict,
    lewn_conn: sqlite3.Connection | None = None,
    *,
    dictionary_rowid: int | None = None,
) -> tuple[str, dict] | None:
    if sense.get("source_slug") == WIKI_SOURCE:
        return verified_wiki_evidence(lewn_conn, sense)
    gloss = normalized(sense.get("dictionary_gloss") or "")
    if conn is None or not sense.get("entry_id") or not gloss or sense.get("source_slug") in USAGE_SOURCES:
        return None
    if dictionary_rowid is not None:
        row = conn.execute(
            """SELECT id, headword, source_slug, raw_entry, localities
               FROM dict_entries WHERE id=? AND entry_id=? AND lang=? AND source_slug=? AND lookup_key!=''""",
            (dictionary_rowid, sense["entry_id"], sense["lang"], sense.get("source_slug")),
        ).fetchone()
    else:
        row = conn.execute(
            """SELECT id, headword, source_slug, raw_entry, localities
               FROM dict_entries WHERE entry_id=? AND lang=? AND source_slug=? AND lookup_key!=''""",
            (sense["entry_id"], sense["lang"], sense.get("source_slug")),
        ).fetchone()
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
    # Also allow synaq sub-entry evidence where the gloss comes from dict_examples.target_text
    if source == "synaq" and sense.get("subentry_source_text"):
        sub_src = normalized(sense["subentry_source_text"])
        sub_row = conn.execute(
            """SELECT source_text, target_text FROM dict_examples
               WHERE entry_rowid=? AND lang=? AND source_text=?""",
            (rowid, sense["lang"], sub_src),
        ).fetchone()
        if sub_row and normalized(sub_row[1] or "") == gloss:
            return sub_src, {"dictionary_gloss": gloss, "subentry_source_text": sub_src, "parent_headword": headword}
    return None


def verified_corpus_usage(
    conn: sqlite3.Connection | None,
    lang: str,
    headword: str,
    unit_id: str,
    quote: str,
    *,
    allowed_forms: set[str] | None = None,
) -> dict | None:
    """Verify a cited corpus passage against `corpus_units` (or `USAGE_SOURCES` parallel sentences).

    Matches the canonical headword OR any recorded inflected form (`allowed_forms`), after
    normalizing phonetic transcription/palatalization marks so real corpus texts verify cleanly.
    """
    if conn is None or not headword or not unit_id or not quote:
        return None

    text = normalized(quote)
    row = None
    source_slug = ""
    human_et: list[str] = []

    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='corpus_units'").fetchone():
        c_row = conn.execute(
            "SELECT text, source_slug, lid_lang, lid_conf FROM corpus_units WHERE unit_id=? AND lang=?",
            (unit_id, lang),
        ).fetchone()
        if c_row and not (c_row[2] and c_row[2] != lang and (c_row[3] or 0) >= 700):
            if text in normalized(c_row[0]):
                row = c_row[0]
                source_slug = c_row[1]
                if conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='corpus_translations'"
                ).fetchone():
                    human_et = [
                        r[0]
                        for r in conn.execute(
                            """SELECT t.translated_text FROM corpus_translations t
                               JOIN corpus_units u ON u.id=t.unit_rowid
                               WHERE u.unit_id=? AND t.lang=? AND t.target_lang='et' AND t.origin='human'
                               ORDER BY t.reliability DESC, t.id LIMIT 2""",
                            (unit_id, lang),
                        )
                    ]

    # Also support verified USAGE_SOURCES parallel sentences (smugri4_seto_dictionary, smugri4_mulgi_dictionary)
    if row is None and unit_id.startswith("usage:"):
        eid = unit_id[len("usage:"):]
        u_row = conn.execute(
            """SELECT e.headword, e.source_slug, d.definition_text
               FROM dict_entries e JOIN dict_definitions d ON d.entry_rowid=e.id
               WHERE e.entry_id=? AND e.lang=? AND d.target_lang='et' LIMIT 1""",
            (eid, lang),
        ).fetchone()
        if u_row and u_row[1] in USAGE_SOURCES and text in normalized(u_row[0] or ""):
            row = u_row[0]
            source_slug = u_row[1]
            if u_row[2]:
                human_et = [normalized(u_row[2])]

    if row is None:
        return None

    cleaned_quote = strip_phonetic_marks(text, lang=lang).lower()
    forms: set[str] = {f.lower() for f in canonical_lemmas(headword, lang=lang) if f}
    if allowed_forms:
        for f in allowed_forms:
            cf = strip_phonetic_marks(f, lang=lang).lower()
            if cf:
                forms.add(cf)

    matched = any(re.search(r"(?<!\w)" + re.escape(form) + r"(?!\w)", cleaned_quote) for form in forms if form)
    if not matched:
        return None

    return {
        "unit_id": unit_id,
        "quote": text,
        "source_slug": source_slug,
        "lang": lang,
        "human_translations_et": human_et,
    }
