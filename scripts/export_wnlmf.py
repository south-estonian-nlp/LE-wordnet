#!/usr/bin/env python3
"""Export lewn.db into WN-LMF 1.0 XML with layer isolation (`dict_core` vs `corpus_ext`)."""

import argparse
import re
import sqlite3
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

LANG_LABELS = {
    "vro": "Võro WordNet (LE-WordNet)",
    "seto": "Seto WordNet (LE-WordNet)",
    "mulgi": "Mulgi WordNet (LE-WordNet)",
    "tartu": "Tartu WordNet (LE-WordNet)",
    "leivu": "Leivu WordNet (LE-WordNet)",
    "lutsi": "Lutsi WordNet (LE-WordNet)",
    "kraasna": "Kraasna WordNet (LE-WordNet)",
}


RECIPROCAL_RELATIONS = {
    "similar": "similar",
    "antonym": "antonym",
    "also": "also",
    "hypernym": "hyponym",
    "hyponym": "hypernym",
    "instance_hypernym": "instance_hyponym",
    "instance_hyponym": "instance_hypernym",
    "holo_part": "mero_part",
    "mero_part": "holo_part",
    "holo_member": "mero_member",
    "mero_member": "holo_member",
    "holo_substance": "mero_substance",
    "mero_substance": "holo_substance",
}


def slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\-]", "_", text)


def export_wnlmf(db_path: Path, out_path: Path, layer: str = "dict_core") -> None:
    conn = sqlite3.connect(db_path)

    has_link_status = "link_status" in {row[1] for row in conn.execute("PRAGMA table_info(lewn_senses)")}
    active_clause = "link_status = 'active'" if has_link_status else "1=1"
    if layer == "all":
        sense_where = f"WHERE {active_clause}"
        sense_params: tuple = ()
    else:
        sense_where = f"WHERE layer = ? AND {active_clause}"
        sense_params = (layer,)

    senses = conn.execute(
        f"""
        SELECT synset_id, lang, lemma, pos, layer, source_slug, entry_id, match_type, confidence
        FROM lewn_senses
        {sense_where}
        ORDER BY lang, lemma, synset_id
        """,
        sense_params,
    ).fetchall()

    active_synset_ids = {row[0] for row in senses}

    has_ili_en = (
        conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ili_en'").fetchone() is not None
    )
    has_ili_status = "ili_status" in {row[1] for row in conn.execute("PRAGMA table_info(lewn_synsets)")}
    if has_ili_en and has_ili_status:
        synsets = conn.execute(
            """
            SELECT s.synset_id, s.origin, s.layer, s.estwn_id,
                   CASE WHEN s.ili_status IN ('ok', 'verified') THEN s.ili ELSE '' END AS ili,
                   s.pos,
                   s.definition_et,
                   CASE WHEN s.ili_status IN ('ok', 'verified')
                        THEN COALESCE(NULLIF(s.definition_en, ''), i.en_definition, '')
                        ELSE ''
                   END AS definition_en,
                   s.status, s.adversarial_status
            FROM lewn_synsets s
            LEFT JOIN ili_en i ON i.ili = s.ili
            WHERE s.adversarial_status IN ('n/a', 'survived')
            ORDER BY s.synset_id
            """
        ).fetchall()
    elif has_ili_en:
        synsets = conn.execute(
            """
            SELECT s.synset_id, s.origin, s.layer, s.estwn_id, s.ili, s.pos,
                   s.definition_et,
                   COALESCE(NULLIF(s.definition_en, ''), i.en_definition, '') AS definition_en,
                   s.status, s.adversarial_status
            FROM lewn_synsets s
            LEFT JOIN ili_en i ON i.ili = s.ili
            WHERE s.adversarial_status IN ('n/a', 'survived')
            ORDER BY s.synset_id
            """
        ).fetchall()
    elif has_ili_status:
        synsets = conn.execute(
            """
            SELECT synset_id, origin, layer, estwn_id,
                   CASE WHEN ili_status IN ('ok', 'verified') THEN ili ELSE '' END AS ili,
                   pos, definition_et,
                   CASE WHEN ili_status IN ('ok', 'verified') THEN definition_en ELSE '' END AS definition_en,
                   status, adversarial_status
            FROM lewn_synsets
            WHERE adversarial_status IN ('n/a', 'survived')
            ORDER BY synset_id
            """
        ).fetchall()
    else:
        synsets = conn.execute(
            """
            SELECT synset_id, origin, layer, estwn_id, ili, pos, definition_et, definition_en, status, adversarial_status
            FROM lewn_synsets
            WHERE adversarial_status IN ('n/a', 'survived')
            ORDER BY synset_id
            """
        ).fetchall()
    synset_by_id = {s[0]: s for s in synsets if s[0] in active_synset_ids}
    synsets = list(synset_by_id.values())

    relations = conn.execute(
        "SELECT src_synset, rel_type, target_synset FROM lewn_relations"
    ).fetchall()
    conn.close()

    rel_map: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for src, rel_type, tgt in relations:
        rel_map[src].add((rel_type, tgt))
        rev = RECIPROCAL_RELATIONS.get(rel_type)
        if rev:
            rel_map[tgt].add((rev, src))

    senses_by_lang = defaultdict(lambda: defaultdict(list))
    synsets_by_lang: dict[str, set[str]] = defaultdict(set)
    for synset_id, lang, lemma, pos, s_layer, source_slug, entry_id, match_type, conf in senses:
        if synset_id in synset_by_id:
            senses_by_lang[lang][(lemma, pos)].append((synset_id, s_layer, source_slug, entry_id, match_type, conf))
            synsets_by_lang[lang].add(synset_id)

    root = ET.Element("LexicalResource", {"xmlns:dc": "http://purl.org/dc/elements/1.1/"})
    langs = sorted(senses_by_lang.keys())

    for lang in langs:
        lex_el = ET.SubElement(
            root,
            "Lexicon",
            {
                "id": f"lewn-{lang}-{layer}",
                "label": f"{LANG_LABELS.get(lang, lang)} [{layer}]",
                "language": lang,
                "email": "lewn@example.org",
                "license": "CC-BY-4.0",
                "version": "0.1-pilot",
            },
        )
        entries = senses_by_lang[lang]
        for w_idx, ((lemma, pos), syn_list) in enumerate(sorted(entries.items()), start=1):
            entry_el = ET.SubElement(lex_el, "LexicalEntry", {"id": f"w-{lang}-{w_idx}"})
            ET.SubElement(entry_el, "Lemma", {"writtenForm": lemma, "partOfSpeech": pos})
            for s_idx, (synset_id, s_layer, source_slug, entry_id, match_type, conf) in enumerate(syn_list, start=1):
                ET.SubElement(
                    entry_el,
                    "Sense",
                    {
                        "id": f"s-{lang}-{w_idx}-{s_idx}",
                        "synset": f"{lang}-{synset_id}",
                        "dc:source": f"{source_slug}:{entry_id}",
                        "dc:type": s_layer,
                        "confidenceScore": f"{conf:.2f}",
                    },
                )

        lang_synset_ids = synsets_by_lang[lang]
        for synset_id in sorted(lang_synset_ids):
            _, origin, s_layer, estwn_id, ili, pos, def_et, def_en, status, adv_status = synset_by_id[synset_id]
            attrs = {
                "id": f"{lang}-{synset_id}",
                "ili": ili or "",
                "partOfSpeech": pos,
                "status": status,
            }
            if estwn_id:
                attrs["dc:source"] = estwn_id
            syn_el = ET.SubElement(lex_el, "Synset", attrs)
            if def_et:
                d_et = ET.SubElement(syn_el, "Definition", {"language": "et"})
                d_et.text = def_et
            if def_en:
                d_en = ET.SubElement(syn_el, "Definition", {"language": "en"})
                d_en.text = def_en
            for rel_type, tgt in sorted(rel_map.get(synset_id, ())):
                if tgt in lang_synset_ids:
                    ET.SubElement(syn_el, "SynsetRelation", {"relType": rel_type, "target": f"{lang}-{tgt}"})

    ET.indent(root, space="  ")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))

    print(f"Exported [{layer}]: {len(synsets)} synsets across {len(langs)} varieties ({len(senses)} senses) -> {out_path}")
    for lang in langs:
        print(f"  - {lang}: {len(senses_by_lang[lang])} lemmas")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--out", type=Path, default=Path("output/lewn-dict-core.xml"))
    parser.add_argument("--layer", choices=["dict_core", "corpus_ext", "all"], default="dict_core")
    args = parser.parse_args()
    export_wnlmf(args.db, args.out, args.layer)
