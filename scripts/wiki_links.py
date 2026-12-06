#!/usr/bin/env python3
"""Deterministic zero-token Wikidata P8814 -> OEWN -> EstWN linker for Võro Wikipedia."""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from dictionary_evidence import WIKI_SOURCE, wiki_gloss
from harness import DETERMINISTIC, HARNESS_VERSION, ensure_v2_schema, record_link_event
from ortho import canonical_lemma, normalized


def find_wiki_exact_candidates(conn: sqlite3.Connection) -> list[dict]:
    """Find Võro Wikipedia articles with a unique, title-corroborated Wikidata P8814 -> EstWN alignment."""
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='vrowiki_articles'").fetchone():
        return []
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='pwn_synsets'").fetchone():
        return []
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        WITH aligned AS (
            SELECT v.entry_id, v.vro_title, v.vro_lemma, v.et_title, v.en_title, v.qid,
                   p.pwn_synset_id, p.ili, e.synset_id, e.pos, e.definition, v.lead_extract,
                   count(*) OVER (PARTITION BY v.entry_id) AS targets
            FROM vrowiki_articles v
            JOIN pwn_synsets p ON p.pwn_synset_id = 'oewn-' || json_extract(v.wordnet_ids, '$[0]')
            JOIN estwn_synsets e ON e.ili = p.ili
            WHERE v.is_disambig = 0 AND json_array_length(v.wordnet_ids) = 1 AND v.qid != ''
        )
        SELECT a.*,
               EXISTS (
                   SELECT 1 FROM estwn_lemmas l
                   WHERE l.synset_id = a.synset_id AND LOWER(l.lemma) = LOWER(a.et_title)
               ) AS et_matches,
               EXISTS (
                   SELECT 1 FROM ili_en_lemmas el
                   WHERE el.ili = a.ili AND el.lemma_lower = LOWER(a.en_title)
               ) AS en_matches,
               EXISTS (
                   SELECT 1 FROM estwn_lemmas l
                   WHERE l.synset_id = a.synset_id
                     AND substr(l.lemma, 1, 1) != upper(substr(l.lemma, 1, 1))
               ) AS has_lower_estwn_lemma
        FROM aligned a
        WHERE targets = 1
        ORDER BY a.entry_id
        """
    ).fetchall()
    out = []
    for row in rows:
        rec = dict(row)
        # Require at least ET or EN sitelink title to corroborate the aligned synset lemmas
        if not (rec["et_matches"] or rec["en_matches"]):
            continue
        # Skip obvious plural Võro article titles (e.g. 'Tsirguq' when Estonian lemma is singular)
        vro_lem = normalized(rec["vro_lemma"] or "")
        if not vro_lem or len(vro_lem.split()) > 4:
            continue
        # Lowercase initial capital for common nouns when EstWN synset has any lowercase lemma
        if rec.get("has_lower_estwn_lemma") and vro_lem[0].isupper() and (len(vro_lem) == 1 or vro_lem[1].islower()):
            vro_lem = vro_lem[0].lower() + vro_lem[1:]
        rec["clean_lemma"] = canonical_lemma(vro_lem, lang="vro")
        out.append(rec)
    return out


def apply_wiki_exact_links(db_path: Path, dry_run: bool = False) -> dict:
    conn = sqlite3.connect(db_path)
    ensure_v2_schema(conn)
    candidates = find_wiki_exact_candidates(conn)
    run_id = "wiki_exact_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    meta = {"version": HARNESS_VERSION, "model": DETERMINISTIC, "prompt_hash": "wikidata_p8814"}

    has_ili_en = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ili_en'").fetchone() is not None
    added = skipped_existing = 0

    for c in candidates:
        sid = c["synset_id"]
        lemma = c["clean_lemma"]
        raw_hw = c["vro_title"]
        prior = conn.execute(
            "SELECT id FROM lewn_senses WHERE synset_id=? AND lang='vro' AND lemma=? AND layer='dict_core'",
            (sid, lemma),
        ).fetchone()
        gloss = wiki_gloss(c["et_title"], c["en_title"])
        proof = {
            "dictionary_gloss": gloss,
            "wiki_title": c["vro_title"],
            "qid": c["qid"],
            "pwn_synset_id": c["pwn_synset_id"],
        }
        if c.get("lead_extract"):
            proof["dictionary_example"] = normalized(c["lead_extract"])

        if dry_run:
            if prior:
                skipped_existing += 1
            else:
                added += 1
            continue

        def_en = ""
        if has_ili_en and c["ili"]:
            en_row = conn.execute("SELECT en_definition FROM ili_en WHERE ili=?", (c["ili"],)).fetchone()
            if en_row and en_row[0]:
                def_en = en_row[0]

        conn.execute(
            """INSERT OR IGNORE INTO lewn_synsets
               (synset_id, origin, layer, estwn_id, ili, pos, definition_et, definition_en, status, adversarial_status)
               VALUES (?, 'estwn_mapped', 'dict_core', ?, ?, ?, ?, ?, 'verified', 'n/a')""",
            (sid, sid, c["ili"], c["pos"], c["definition"] or "", def_en),
        )
        for rel_type, target in conn.execute(
            "SELECT rel_type, target_synset FROM estwn_relations WHERE src_synset=?", (sid,)
        ).fetchall():
            conn.execute(
                "INSERT OR IGNORE INTO lewn_relations (src_synset, rel_type, target_synset, origin) "
                "VALUES (?, ?, ?, 'estwn_inherited')",
                (sid, rel_type, target),
            )
        conn.execute("UPDATE estwn_synsets SET status='mapped', updated_at=datetime('now') WHERE synset_id=?", (sid,))

        if prior:
            sense_id = prior[0]
            conn.execute(
                """INSERT OR IGNORE INTO sense_evidence
                   (sense_id, entry_id, source_slug, role, matched_gloss, harness_version, run_id)
                   VALUES (?, ?, ?, 'also_attested', ?, ?, ?)""",
                (sense_id, c["entry_id"], WIKI_SOURCE, gloss, HARNESS_VERSION, run_id),
            )
            skipped_existing += 1
        else:
            cur = conn.execute(
                """INSERT INTO lewn_senses
                   (synset_id, lang, lemma, raw_headword, pos, layer, source_slug, entry_id,
                    match_type, confidence, evidence_note, dictionary_evidence, verified_by,
                    harness_version, model, prompt_hash, run_id, confirmed_harness, link_status)
                   VALUES (?, 'vro', ?, ?, ?, 'dict_core', ?, ?, 'eq_synonym', 0.95, ?, ?,
                           'wikidata_exact', ?, ?, 'wikidata_p8814', ?, ?, 'active')""",
                (
                    sid, lemma, raw_hw, c["pos"], WIKI_SOURCE, c["entry_id"],
                    f"Wikidata {c['qid']} -> {c['pwn_synset_id']} -> {sid}",
                    json.dumps(proof, ensure_ascii=False),
                    HARNESS_VERSION, DETERMINISTIC, run_id, HARNESS_VERSION,
                ),
            )
            sense_id = cur.lastrowid
            conn.execute(
                """INSERT OR IGNORE INTO sense_evidence
                   (sense_id, entry_id, source_slug, role, matched_gloss, harness_version, run_id)
                   VALUES (?, ?, ?, 'primary', ?, ?, ?)""",
                (sense_id, c["entry_id"], WIKI_SOURCE, gloss, HARNESS_VERSION, run_id),
            )
            record_link_event(conn, sense_id, "created", meta, run_id, f"wikidata_exact {c['qid']}")
            added += 1

        # Also mark matching fiu_vrowiki_dictionary ledger row mapped if its QID matches
        q_entry = f"fiu_vrowiki_dictionary:vro:{c['qid']}"
        for (uid,) in conn.execute(
            "SELECT unit_id FROM dict_sense_ledger WHERE entry_id=? AND status='unmapped'", (q_entry,)
        ).fetchall():
            conn.execute(
                """UPDATE dict_sense_ledger SET status='mapped_pass2', synset_id=?, sense_id=?,
                   harness_version=?, run_id=?, updated_at=datetime('now') WHERE unit_id=?""",
                (sid, sense_id, HARNESS_VERSION, run_id, uid),
            )
            conn.execute(
                "INSERT OR IGNORE INTO unit_links (unit_id, sense_id, synset_id, harness_version, run_id) VALUES (?,?,?,?,?)",
                (uid, sense_id, sid, HARNESS_VERSION, run_id),
            )

    if not dry_run:
        conn.commit()
    conn.close()
    return {"candidates": len(candidates), "added": added, "already_linked_attested": skipped_existing, "run_id": run_id}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(apply_wiki_exact_links(args.db, dry_run=args.dry_run), indent=2, ensure_ascii=False))
