#!/usr/bin/env python3
"""Export a clean, public, CC-BY-4.0 WN-LMF 1.0 XML for LE-WordNet.

Design rules for the public release:
- Practical orthography only (`lewn_senses.lemma`, never `raw_headword`).
- Zero internal pipeline bloat (no harness/model/prompt/run_id/private entry_id).
- Keeps EstWN 2.7 (`et`, WordNet license) and OEWN 2024 (`en`, CC BY 4.0) definitions,
  verified ILI links, and reciprocal semantic relations.
- Multi-source / non-exclusive attestation filter:
  A sense is admitted if ANY of the following holds:
  1. Backed by a public/cleared dictionary source (`eki_vms_dictionary`, `ids_vro`,
     `fiu_vrowiki_dictionary`, `fiu_vrowiki`, `smugri4_vasted_n`).
  2. Backed by >= 2 independent dictionary sources in `sense_evidence`.
  3. Its lemma (or all content words of a multiword lemma) is attested in real text
     corpora (via `word_frequencies` surface match OR GiellaLT-lemmatized corpus tokens).
"""
from __future__ import annotations

import argparse
import re
import sqlite3
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent

LANG_LABELS = {
    "vro": "Võro WordNet (LE-WordNet)",
    "seto": "Seto WordNet (LE-WordNet)",
    "mulgi": "Mulgi WordNet (LE-WordNet)",
    "tartu": "Tartu WordNet (LE-WordNet)",
    "leivu": "Leivu WordNet (LE-WordNet)",
    "lutsi": "Lutsi WordNet (LE-WordNet)",
    "kraasna": "Kraasna WordNet (LE-WordNet)",
}

PUBLIC_DICT_SOURCES = frozenset({
    "eki_vms_dictionary",
    "ids_vro",
    "fiu_vrowiki_dictionary",
    "fiu_vrowiki",
    "smugri4_vasted_n",
})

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


def norm_key(text: str) -> str:
    """Normalize practical South Estonian orthography for attestation matching."""
    s = (text or "").strip().casefold()
    # Normalize glottal mark variants (q, ', ’, ʼ) and strip trailing punctuation
    s = s.replace("’", "'").replace("ʼ", "'").replace("`", "'")
    return s


def norm_variants(text: str) -> set[str]:
    """Generate practical orthographic variants for matching (q vs ', with/without glottal)."""
    base = norm_key(text)
    out = {base}
    if base.endswith("q"):
        out.add(base[:-1] + "'")
        out.add(base[:-1])
    elif base.endswith("'"):
        out.add(base[:-1] + "q")
        out.add(base[:-1])
    out.add(base.replace("'", ""))
    return {v for v in out if v}


def load_corpus_attestation(
    corpus_db: Path,
    giella_root: Path | None = None,
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Load surface forms from word_frequencies and expand to lemmas via GiellaLT."""
    surface_by_lang: dict[str, set[str]] = defaultdict(set)
    raw_forms_by_lang: dict[str, list[str]] = defaultdict(list)

    con = sqlite3.connect(corpus_db.resolve().as_uri() + "?mode=ro", uri=True)
    for lang, word in con.execute("SELECT lang, form FROM word_frequencies"):
        if not word:
            continue
        raw_forms_by_lang[lang].append(word)
        for v in norm_variants(word):
            surface_by_lang[lang].add(v)
    con.close()

    lemmas_by_lang: dict[str, set[str]] = defaultdict(set)
    if giella_root and giella_root.is_dir():
        sdk_src = WORKSPACE / "south-estonian-sdk/src"
        if sdk_src.is_dir() and str(sdk_src) not in sys.path:
            sys.path.insert(0, str(sdk_src))
        try:
            from south_estonian import Giella
            giella = Giella(giella_root)
            for lang in ("vro", "seto", "mulgi", "tartu"):
                if "analyze" not in giella.capabilities(lang):
                    continue
                forms = raw_forms_by_lang.get(lang, [])
                if not forms:
                    continue
                # Batch analyze all corpus word-bag forms in chunks
                chunk_size = 5000
                found = 0
                for i in range(0, len(forms), chunk_size):
                    chunk = forms[i : i + chunk_size]
                    analyses = giella.analyze_many(chunk, lang)
                    for readings in analyses.values():
                        for r in readings:
                            if r.lemma:
                                for v in norm_variants(r.lemma):
                                    lemmas_by_lang[lang].add(v)
                                found += 1
                print(
                    f"[giella] {lang}: analyzed {len(forms):,} corpus forms -> "
                    f"{len(lemmas_by_lang[lang]):,} unique attested lemmas",
                    flush=True,
                )
        except Exception as exc:
            print(f"[giella] Skipped GiellaLT expansion: {exc}", flush=True)

    return surface_by_lang, lemmas_by_lang


def is_corpus_attested(
    lang: str,
    lemma: str,
    surface_by_lang: dict[str, set[str]],
    lemmas_by_lang: dict[str, set[str]],
) -> bool:
    """Check if lemma (or all word tokens of a multiword lemma) is attested in corpus."""
    surf = surface_by_lang.get(lang, set())
    lems = lemmas_by_lang.get(lang, set())
    # Exact single-word or hyphenated match
    for v in norm_variants(lemma):
        if v in surf or v in lems:
            return True
    # Multi-word expression: require every word token (len >= 2) to be corpus-attested
    tokens = [t for t in re.split(r"[\s,;/()]+", lemma.strip()) if len(t) >= 2]
    if len(tokens) >= 2:
        for tok in tokens:
            if not any(v in surf or v in lems for v in norm_variants(tok)):
                return False
        return True
    return False


def export_public_wnlmf(
    db_path: Path,
    corpus_db: Path,
    out_path: Path,
    giella_root: Path | None = None,
    version: str = "0.2.0",
) -> None:
    surface_by_lang, lemmas_by_lang = load_corpus_attestation(corpus_db, giella_root)

    conn = sqlite3.connect(str(db_path))

    # Load all source_slugs per sense_id from sense_evidence
    evidence_sources: dict[int, set[str]] = defaultdict(set)
    for sense_id, src in conn.execute("SELECT sense_id, source_slug FROM sense_evidence"):
        if src:
            evidence_sources[sense_id].add(src)

    senses_rows = conn.execute(
        """
        SELECT id, synset_id, lang, lemma, pos, source_slug
        FROM lewn_senses
        WHERE link_status = 'active'
        ORDER BY lang, lemma, synset_id
        """
    ).fetchall()

    # Load verified synsets with EstWN 2.7 (`et`) and OEWN 2024 (`en`) definitions
    synsets_rows = conn.execute(
        """
        SELECT s.synset_id, s.estwn_id,
               CASE WHEN s.ili_status IN ('ok', 'verified') THEN s.ili ELSE '' END AS ili,
               s.pos,
               s.definition_et,
               CASE WHEN s.ili_status IN ('ok', 'verified')
                    THEN COALESCE(NULLIF(s.definition_en, ''), i.en_definition, '')
                    ELSE ''
               END AS definition_en
        FROM lewn_synsets s
        LEFT JOIN ili_en i ON i.ili = s.ili
        WHERE s.adversarial_status IN ('n/a', 'survived')
        ORDER BY s.synset_id
        """
    ).fetchall()
    synset_by_id = {r[0]: r for r in synsets_rows}

    relations = conn.execute(
        "SELECT src_synset, rel_type, target_synset FROM lewn_relations"
    ).fetchall()
    conn.close()

    # Filter senses by public / multi-source / corpus+GiellaLT attestation
    admitted = []
    reasons = Counter()
    by_lang_total = Counter()
    by_lang_admitted = Counter()

    for sense_id, synset_id, lang, lemma, pos, primary_src in senses_rows:
        if synset_id not in synset_by_id:
            continue
        by_lang_total[lang] += 1

        srcs = set(evidence_sources.get(sense_id, ()))
        if primary_src:
            srcs.add(primary_src)
        pub_srcs = sorted(srcs & PUBLIC_DICT_SOURCES)

        reason = None
        if pub_srcs:
            reason = "public_dict"
        elif len(srcs) >= 2:
            reason = "multi_dict"
        elif is_corpus_attested(lang, lemma, surface_by_lang, lemmas_by_lang):
            reason = "corpus_or_giella"

        if reason:
            reasons[reason] += 1
            by_lang_admitted[lang] += 1
            # Clean provenance: public dictionary slugs if present, else "multi-source" / "corpus-attested"
            provenance = ",".join(pub_srcs) if pub_srcs else ("multi-source" if reason == "multi_dict" else "corpus-attested")
            admitted.append((synset_id, lang, lemma, pos, provenance))
        else:
            reasons["excluded_single_closed_dict"] += 1

    # Deduplicate (lang, lemma, pos, synset_id) after practical-orthography normalization
    dedup_senses: dict[tuple[str, str, str, str], str] = {}
    for synset_id, lang, lemma, pos, prov in admitted:
        key = (lang, lemma, pos, synset_id)
        if key not in dedup_senses:
            dedup_senses[key] = prov

    rel_map: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for src, rel_type, tgt in relations:
        rel_map[src].add((rel_type, tgt))
        rev = RECIPROCAL_RELATIONS.get(rel_type)
        if rev:
            rel_map[tgt].add((rev, src))

    senses_by_lang: dict[str, dict[tuple[str, str], list[tuple[str, str]]]] = defaultdict(lambda: defaultdict(list))
    synsets_by_lang: dict[str, set[str]] = defaultdict(set)
    for (lang, lemma, pos, synset_id), prov in sorted(dedup_senses.items()):
        senses_by_lang[lang][(lemma, pos)].append((synset_id, prov))
        synsets_by_lang[lang].add(synset_id)

    root = ET.Element("LexicalResource", {"xmlns:dc": "http://purl.org/dc/elements/1.1/"})
    for lang in sorted(senses_by_lang.keys()):
        lex_el = ET.SubElement(
            root,
            "Lexicon",
            {
                "id": f"lewn-{lang}",
                "label": LANG_LABELS.get(lang, lang),
                "language": lang,
                "email": "south-estonian-nlp@users.noreply.github.com",
                "license": "https://creativecommons.org/licenses/by/4.0/",
                "version": version,
                "url": "https://github.com/south-estonian-nlp/LE-wordnet",
                "citation": "LE-WordNet (South Estonian WordNet), linked to Estonian Wordnet 2.7.0 (WordNet License) and Open English WordNet 2024 (CC BY 4.0).",
            },
        )
        entries = senses_by_lang[lang]
        for w_idx, ((lemma, pos), syn_list) in enumerate(sorted(entries.items()), start=1):
            entry_el = ET.SubElement(lex_el, "LexicalEntry", {"id": f"w-{lang}-{w_idx}"})
            ET.SubElement(entry_el, "Lemma", {"writtenForm": lemma, "partOfSpeech": pos})
            for s_idx, (synset_id, prov) in enumerate(syn_list, start=1):
                ET.SubElement(
                    entry_el,
                    "Sense",
                    {
                        "id": f"s-{lang}-{w_idx}-{s_idx}",
                        "synset": f"{lang}-{synset_id}",
                        "dc:source": prov,
                    },
                )

        lang_synset_ids = synsets_by_lang[lang]
        for synset_id in sorted(lang_synset_ids):
            _, estwn_id, ili, pos, def_et, def_en = synset_by_id[synset_id]
            attrs = {
                "id": f"{lang}-{synset_id}",
                "ili": ili or "",
                "partOfSpeech": pos,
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

    total_synsets = len({sid for sids in synsets_by_lang.values() for sid in sids})
    print(f"\n=== Public LE-WordNet Export ({out_path.name}) ===")
    print(f"Total admitted: {len(dedup_senses):,} senses across {total_synsets:,} unique synsets ({out_path.stat().st_size / 1e6:.2f} MB)")
    print("Attestation breakdown:", dict(reasons))
    for lang in sorted(by_lang_total.keys()):
        tot = by_lang_total[lang]
        adm = by_lang_admitted[lang]
        print(f"  {lang:8s}: {adm:6d} / {tot:6d} ({100.0 * adm / max(tot, 1):5.1f}%) | {len(senses_by_lang[lang]):5d} unique lemmas")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=ROOT / "lewn.db")
    parser.add_argument("--corpus-db", type=Path, default=WORKSPACE / "south-estonian-mcp/data/south_estonian_public.db")
    parser.add_argument("--giella-root", type=Path, default=WORKSPACE / "giellalt-south-estonian")
    parser.add_argument("--out", type=Path, default=ROOT / "output/lewn-public.xml")
    parser.add_argument("--version", default="0.2.0")
    args = parser.parse_args()
    export_public_wnlmf(args.db, args.corpus_db, args.out, args.giella_root, args.version)


if __name__ == "__main__":
    main()
