#!/usr/bin/env python3
"""Apply a judged JSON batch of EstWN mappings, parked candidates, and new synsets to lewn.db.

Resumable & idempotent:
- Checks `batch_runs` so already-completed batches are skipped unless --force is passed.
- Supports `layer` ('dict_core' for Phase 1+2, 'corpus_ext' for Phase 3).
- Parks `rejected_candidates` into `new_concept_candidates` without minting duplicate synsets.
"""

import argparse
import json
import sqlite3
from pathlib import Path

from build_ledger import headword_key
from dictionary_evidence import WIKI_SOURCE, verified_corpus_usage, verified_evidence
from harness import DETERMINISTIC, HARNESS_VERSION, ensure_v2_schema, record_link_event
from ortho import canonical_lemma


VALID_MATCH_TYPES = {"eq_synonym", "eq_near_synonym", "corpus_attested"}
MATCH_TYPE_ALIASES = {
    "eq_synonym": "eq_synonym",
    "exact": "eq_synonym",
    "exact_dict": "eq_synonym",
    "exact_synonym": "eq_synonym",
    "synonym": "eq_synonym",
    "eq_near_synonym": "eq_near_synonym",
    "near_synonym": "eq_near_synonym",
    "close_synonym": "eq_near_synonym",
    "semantic": "eq_near_synonym",
    "cognate": "eq_near_synonym",
    "corpus_attested": "corpus_attested",
}


def normalize_match_type(raw: str | None, layer: str = "dict_core") -> str:
    if not raw:
        return "corpus_attested" if layer == "corpus_ext" else "eq_synonym"
    key = raw.strip().lower()
    if key in MATCH_TYPE_ALIASES:
        return MATCH_TYPE_ALIASES[key]
    raise ValueError(f"Invalid match_type '{raw}'. Expected one of: {sorted(VALID_MATCH_TYPES)}")


def _se_db_has_headword(se_conn: sqlite3.Connection) -> bool:
    cols = {r[1] for r in se_conn.execute("PRAGMA table_info(dict_entries)").fetchall()}
    return "headword" in cols


def lookup_verified_headword(
    se_conn: sqlite3.Connection | None, entry_id: str, lang: str, has_headword: bool = False
) -> tuple[bool, str | None]:
    if se_conn is None:
        return True, None
    if not entry_id:
        return False, None
    if has_headword:
        row = se_conn.execute(
            "SELECT headword FROM dict_entries WHERE entry_id = ? AND lang = ? LIMIT 1",
            (entry_id, lang),
        ).fetchone()
        return (True, row[0]) if row is not None else (False, None)
    row = se_conn.execute(
        "SELECT 1 FROM dict_entries WHERE entry_id = ? AND lang = ? LIMIT 1",
        (entry_id, lang),
    ).fetchone()
    return (row is not None), None


def verify_entry_in_se_db(se_conn: sqlite3.Connection | None, entry_id: str, lang: str) -> bool:
    ok, _ = lookup_verified_headword(se_conn, entry_id, lang, has_headword=False)
    return ok


def apply_batch(batch_path: Path, db_path: Path, force: bool = False, se_db_path: Path | None = None) -> None:
    data = json.loads(batch_path.read_text(encoding="utf-8"))
    batch_id = data["batch_id"]
    default_layer = data.get("layer", "dict_core")
    ekilex_exact = data.get("stage") == "ekilex_exact"
    require_sense_evidence = data.get("schema_version", 1) >= 2

    se_conn = sqlite3.connect(f"file:{se_db_path}?mode=ro", uri=True) if se_db_path and se_db_path.exists() else None
    if se_conn is not None:
        require_sense_evidence = require_sense_evidence or any(
            column[1] == "source_evidence" for column in se_conn.execute("PRAGMA table_info(dict_definitions)")
        )
    if require_sense_evidence and se_conn is None and any(
        s.get("layer", item.get("layer", default_layer)) == "dict_core"
        and s.get("source_slug") != WIKI_SOURCE
        for item in data.get("items", []) for s in item.get("senses", [])
    ):
        raise FileNotFoundError("The South Estonian dictionary database is required to verify sense evidence.")
    se_has_headword = _se_db_has_headword(se_conn) if se_conn is not None else False
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys=OFF")
    conn.execute("BEGIN IMMEDIATE")
    has_ili_en = (
        conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ili_en'").fetchone() is not None
    )

    existing = conn.execute(
        "SELECT status FROM batch_runs WHERE batch_id = ?", (batch_id,)
    ).fetchone()
    if existing and existing[0] == "done" and not force:
        print(f"Batch '{batch_id}' already marked done. Skipping (use --force to re-apply).")
        conn.close()
        if se_conn:
            se_conn.close()
        return

    conn.execute(
        """
        INSERT INTO batch_runs (batch_id, stage, status, item_count, note)
        VALUES (?, ?, 'running', ?, ?)
        ON CONFLICT(batch_id) DO UPDATE SET
            status='running',
            started_at=datetime('now'),
            finished_at=NULL
        """,
        (batch_id, data.get("stage", "expand_merge"), len(data.get("items", [])), data.get("note", "")),
    )

    mapped_synsets = 0
    new_synsets = 0
    senses_added = 0
    senses_rejected = 0
    senses_held = 0
    gaps_marked = 0
    review_count = 0
    parked_count = 0
    ili_flagged_count = 0
    ili_queue_total = 0

    try:
        if "dictionary_evidence" not in {row[1] for row in conn.execute("PRAGMA table_info(lewn_senses)")}:
            conn.execute("ALTER TABLE lewn_senses ADD COLUMN dictionary_evidence TEXT")
        ensure_v2_schema(conn)
        harness = data.get("harness") or {"version": HARNESS_VERSION}
        existing_headwords = set()
        if ekilex_exact:
            if harness.get("model") != DETERMINISTIC:
                raise ValueError("Ekilex batches require deterministic provenance.")
            existing_headwords = {
                (lang, headword_key(lemma))
                for lang, lemma in conn.execute("SELECT lang, lemma FROM lewn_senses WHERE layer='dict_core'")
            }
        # Duplicate dictionary records seen during retrieval: {synset_id: {entry_id: [records]}}
        also_map = data.get("evidence_also_attested") or {}
        synset_cols = {row[1] for row in conn.execute("PRAGMA table_info(lewn_synsets)")}
        if "ili_status" not in synset_cols:
            conn.execute("ALTER TABLE lewn_synsets ADD COLUMN ili_status TEXT NOT NULL DEFAULT 'ok'")
        if "ili_note" not in synset_cols:
            conn.execute("ALTER TABLE lewn_synsets ADD COLUMN ili_note TEXT DEFAULT ''")
        for item in data.get("items", []):
            kind = item["kind"]
            layer = item.get("layer", default_layer)

            if kind in {"estwn_gap", "estwn_review"}:
                estwn_id = item["estwn_id"]
                conn.execute(
                    """UPDATE estwn_synsets SET status=CASE WHEN EXISTS (
                           SELECT 1 FROM lewn_senses WHERE synset_id=? AND verified_by='ekilex_exact'
                           AND link_status='active'
                       ) THEN 'mapped' ELSE ? END, batch_id=?, updated_at=datetime('now') WHERE synset_id=?""",
                    (estwn_id, "needs_review" if kind == "estwn_review" else "gap", batch_id, estwn_id),
                )
                review_count += kind == "estwn_review"
                gaps_marked += kind == "estwn_gap"
                continue

            synset_id = item["synset_id"]
            estwn_id = item.get("estwn_id")
            if kind == "estwn_mapped" and estwn_id:
                synset_id = estwn_id
            ili = item.get("ili", "")
            pos = item["pos"]
            def_et = item.get("definition_et", "")
            def_en = item.get("definition_en", "")
            if kind == "existing_le_concept" and not conn.execute(
                "SELECT 1 FROM lewn_synsets WHERE synset_id=? AND origin='new_le_concept' "
                "AND adversarial_status IN ('pending','survived')", (synset_id,)
            ).fetchone():
                continue
            adv_status = "pending" if kind == "new_le_concept" else "n/a"

            if kind == "estwn_mapped" and estwn_id:
                row = conn.execute(
                    "SELECT pos, ili, definition FROM estwn_synsets WHERE synset_id = ?",
                    (estwn_id,),
                ).fetchone()
                if row:
                    pos = pos or row[0]
                    ili = ili or row[1]
                    def_et = def_et or row[2]

            ili_flagged = bool(item.get("ili_mismatch")) or bool(item.get("ili_needs_check")) or not ili
            ili_status = "needs_check" if ili_flagged else item.get("ili_status", "ok")
            ili_note = item.get("ili_note", "") or ("judge_mismatch" if item.get("ili_mismatch") else ("missing_ili" if not ili else ""))

            if not def_en and has_ili_en and ili and ili_status != "needs_check":
                en_row = conn.execute(
                    "SELECT en_definition FROM ili_en WHERE ili = ?",
                    (ili,),
                ).fetchone()
                if en_row and en_row[0]:
                    def_en = en_row[0]

            verified_senses = []
            for s in item.get("senses", []):
                s_layer = s.get("layer", layer)
                evidence = None
                if s_layer == "dict_core" and require_sense_evidence:
                    verified = verified_evidence(
                        se_conn, s, lewn_conn=conn, dictionary_rowid=s.get("dictionary_rowid") if ekilex_exact else None,
                    )
                    if verified is None:
                        senses_rejected += 1
                        continue
                    db_hw, evidence = verified
                elif s_layer == "dict_core":
                    if s.get("source_slug") == WIKI_SOURCE:
                        verified = verified_evidence(None, s, lewn_conn=conn)
                        if verified is None:
                            senses_rejected += 1
                            continue
                        db_hw, evidence = verified
                    else:
                        ok, db_hw = lookup_verified_headword(
                            se_conn, s.get("entry_id", ""), s["lang"], has_headword=se_has_headword
                        )
                        if not ok:
                            senses_rejected += 1
                            continue
                else:
                    db_hw = None
                if s_layer == "dict_core" and s.get("corpus_evidence"):
                    corpus = s["corpus_evidence"]
                    verified_corpus = verified_corpus_usage(
                        se_conn, s["lang"], db_hw, corpus.get("unit_id"), corpus.get("quote")
                    )
                    if not verified_corpus or not s.get("citation"):
                        senses_rejected += 1
                        continue
                    evidence = {**evidence, "corpus_evidence": verified_corpus}
                if s_layer == "dict_core" and (s.get("citation") or data.get("schema_version", 1) >= 3):
                    citation = (s.get("citation") or "").strip()
                    if not citation or not (s.get("evidence_note") or "").strip() or not any(
                        citation in text for text in (
                            (evidence or {}).get("dictionary_gloss", ""),
                            (evidence or {}).get("dictionary_example", ""),
                            (evidence or {}).get("corpus_evidence", {}).get("quote", ""),
                        )
                    ):
                        senses_rejected += 1
                        continue
                    evidence = {**evidence, "citation": citation}
                exact_raw = db_hw if db_hw else s.get("raw_headword", s["lemma"])
                exact_lemma = canonical_lemma(exact_raw, lang=s["lang"])
                norm_mt = normalize_match_type(s.get("match_type"), layer=s_layer)
                if require_sense_evidence and s_layer == "dict_core" and norm_mt != "eq_synonym":
                    senses_held += 1
                    continue
                if ekilex_exact:
                    proof = s["ekilex"]
                    unit_key = (s["lang"], headword_key(exact_lemma))
                    ledger_unit = conn.execute(
                        """SELECT glosses_et FROM dict_sense_ledger
                           WHERE unit_id=? AND entry_id=? AND lang=? AND status='unmapped' AND unit_kind='sense'""",
                        (s["unit_id"], s["entry_id"], s["lang"]),
                    ).fetchone()
                    if (unit_key in existing_headwords or not ledger_unit
                            or json.loads(ledger_unit[0]) != [s["dictionary_gloss"]]):
                        continue
                    existing_headwords.add(unit_key)
                    evidence = {**evidence, "ekilex": proof}
                verified_senses.append((s, s_layer, exact_lemma, exact_raw, norm_mt, evidence))

            if kind == "estwn_mapped" and not verified_senses:
                if estwn_id and not ekilex_exact:
                    already_mapped = conn.execute(
                        """SELECT 1 FROM lewn_senses WHERE synset_id=? AND link_status='active'
                           AND (? OR verified_by='ekilex_exact') LIMIT 1""",
                        (estwn_id, data.get("stage") == "backfill"),
                    ).fetchone()
                    if not already_mapped:
                        conn.execute(
                            "UPDATE estwn_synsets SET status=?, batch_id=?, updated_at=datetime('now') WHERE synset_id=?",
                            ("needs_review" if require_sense_evidence else "gap", batch_id, estwn_id),
                        )
                        review_count += require_sense_evidence
                        gaps_marked += not require_sense_evidence
                    elif data.get("stage") == "expand":
                        conn.execute(
                            """UPDATE estwn_synsets SET status='mapped', batch_id=?, updated_at=datetime('now')
                               WHERE synset_id=?""", (batch_id, estwn_id),
                        )
                continue

            if kind == "new_le_concept" and require_sense_evidence and not verified_senses:
                continue

            if kind == "estwn_mapped" and estwn_id:
                conn.execute(
                    """UPDATE estwn_synsets SET status='mapped', batch_id=?, updated_at=datetime('now')
                       WHERE synset_id=? AND (NOT ? OR status NOT IN ('pending','needs_review'))""",
                    (batch_id, estwn_id, ekilex_exact),
                )
                rels = conn.execute(
                    "SELECT rel_type, target_synset FROM estwn_relations WHERE src_synset = ?",
                    (estwn_id,),
                ).fetchall()
                for rel_type, target in rels:
                    conn.execute(
                        "INSERT OR IGNORE INTO lewn_relations (src_synset, rel_type, target_synset, origin) VALUES (?, ?, ?, 'estwn_inherited')",
                        (synset_id, rel_type, target),
                    )
                mapped_synsets += 1
            elif kind == "new_le_concept":
                new_synsets += 1
            if ili_status == "needs_check":
                ili_flagged_count += 1

            conn.execute(
                """
                INSERT INTO lewn_synsets (
                    synset_id, origin, layer, estwn_id, ili, pos, definition_et, definition_en,
                    ili_status, ili_note, status, adversarial_status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(synset_id) DO UPDATE SET
                    ili=CASE WHEN lewn_synsets.ili_status IN ('verified', 'cleared') THEN lewn_synsets.ili ELSE excluded.ili END,
                    definition_et=excluded.definition_et,
                    definition_en=CASE
                        WHEN lewn_synsets.ili_status IN ('verified', 'cleared') THEN lewn_synsets.definition_en
                        ELSE COALESCE(NULLIF(excluded.definition_en, ''), lewn_synsets.definition_en)
                    END,
                    ili_status=CASE
                        WHEN lewn_synsets.ili_status IN ('verified', 'cleared') THEN lewn_synsets.ili_status
                        ELSE excluded.ili_status
                    END,
                    ili_note=CASE
                        WHEN lewn_synsets.ili_status IN ('verified', 'cleared') THEN lewn_synsets.ili_note
                        ELSE COALESCE(NULLIF(excluded.ili_note, ''), lewn_synsets.ili_note)
                    END,
                    status=excluded.status
                WHERE NOT ?
                """,
                (
                    synset_id, kind, layer, estwn_id, ili, pos, def_et, def_en,
                    ili_status, ili_note, item.get("status", "draft"), adv_status, ekilex_exact or kind == "existing_le_concept",
                ),
            )

            for rel in item.get("relations", []):
                conn.execute(
                    "INSERT OR IGNORE INTO lewn_relations (src_synset, rel_type, target_synset, origin) VALUES (?, ?, ?, ?)",
                    (synset_id, rel["rel_type"], rel["target_synset"], rel.get("origin", "new_hypernym")),
                )

            for s, s_layer, exact_lemma, exact_raw, norm_mt, evidence in verified_senses:
                link_harness = harness
                if data.get("stage") in {"reverse", "mint"}:
                    link_harness = s.get("connection_harness", harness)
                prior = conn.execute(
                    "SELECT id, entry_id FROM lewn_senses WHERE synset_id=? AND lang=? AND lemma=? AND layer=?",
                    (synset_id, s["lang"], exact_lemma, s_layer),
                ).fetchone()
                conn.execute(
                    """
                    INSERT INTO lewn_senses (
                        synset_id, lang, lemma, raw_headword, pos, layer,
                        source_slug, entry_id, match_type, confidence, evidence_note, verified_by, dictionary_evidence
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(synset_id, lang, lemma, layer) DO UPDATE SET
                        raw_headword=excluded.raw_headword,
                        source_slug=excluded.source_slug,
                        entry_id=excluded.entry_id,
                        match_type=excluded.match_type,
                        confidence=MAX(lewn_senses.confidence, excluded.confidence),
                        evidence_note=excluded.evidence_note,
                        dictionary_evidence=excluded.dictionary_evidence
                    WHERE ? != 'reverse'
                    """,
                    (
                        synset_id,
                        s["lang"],
                        exact_lemma,
                        exact_raw,
                        pos,
                        s_layer,
                        s.get("source_slug", ""),
                        s.get("entry_id", ""),
                        norm_mt,
                        s.get("confidence", 0.9),
                        s.get("evidence_note", ""),
                        s.get("verified_by", "llm_judge"),
                        json.dumps(evidence, ensure_ascii=False) if evidence is not None else None,
                        data.get("stage", ""),
                    ),
                )
                senses_added += 1
                sense_id = conn.execute(
                    "SELECT id FROM lewn_senses WHERE synset_id=? AND lang=? AND lemma=? AND layer=?",
                    (synset_id, s["lang"], exact_lemma, s_layer),
                ).fetchone()[0]
                if prior is None:
                    conn.execute(
                        """UPDATE lewn_senses SET harness_version=?, model=?, prompt_hash=?, run_id=?,
                           confirmed_harness=? WHERE id=?""",
                        (link_harness.get("version"), link_harness.get("model"), link_harness.get("prompt_hash"),
                         batch_id, link_harness.get("version"), sense_id),
                    )
                    record_link_event(conn, sense_id, "created", link_harness, batch_id)
                    if ekilex_exact:
                        conn.execute(
                            """UPDATE dict_sense_ledger SET status='mapped_pass2', synset_id=?, sense_id=?,
                               harness_version=?, run_id=?, updated_at=datetime('now') WHERE unit_id=?""",
                            (synset_id, sense_id, link_harness.get("version"), batch_id, s["unit_id"]),
                        )
                else:
                    conn.execute(
                        "UPDATE lewn_senses SET confirmed_harness=? WHERE id=?",
                        (link_harness.get("version"), sense_id),
                    )
                    if prior[1] and prior[1] != s.get("entry_id"):
                        record_link_event(
                            conn, sense_id, "conflict", link_harness, batch_id,
                            f"different primary entry: kept {prior[1]}, new {s.get('entry_id')}",
                        )
                    else:
                        record_link_event(conn, sense_id, "confirmed", link_harness, batch_id)
                if data.get("stage") == "reverse" and s.get("unit_id"):
                    conn.execute(
                        """UPDATE dict_sense_ledger SET status='mapped_pass2', synset_id=?, sense_id=?,
                           harness_version=?, run_id=?, updated_at=datetime('now')
                           WHERE unit_id=? AND entry_id=? AND lang=? AND status='unmapped'""",
                        (synset_id, sense_id, link_harness.get("version"), batch_id,
                         s["unit_id"], s["entry_id"], s["lang"]),
                    )
                    conn.execute("""UPDATE reverse_proposals SET status='applied' WHERE run_id=? AND unit_id=?
                                    AND synset_id=? AND decision='link' AND EXISTS (
                                        SELECT 1 FROM dict_sense_ledger WHERE unit_id=? AND run_id=? AND sense_id=?)""",
                                 (batch_id, s["unit_id"], synset_id, s["unit_id"], batch_id, sense_id))
                if data.get("stage") == "mint" and s.get("unit_id"):
                    conn.execute(
                        """UPDATE dict_sense_ledger SET status='candidate_new', synset_id=?, sense_id=?,
                           run_id=?, updated_at=datetime('now')
                           WHERE unit_id=? AND entry_id=? AND lang=? AND status='grouped'""",
                        (synset_id, sense_id, batch_id, s["unit_id"], s["entry_id"], s["lang"]),
                    )
                gloss = (evidence or {}).get("dictionary_gloss") if isinstance(evidence, dict) else None
                if s.get("entry_id"):
                    conn.execute(
                        """INSERT OR IGNORE INTO sense_evidence
                           (sense_id, entry_id, source_slug, role, matched_gloss, harness_version, run_id)
                           VALUES (?, ?, ?, 'primary', ?, ?, ?)""",
                        (sense_id, s["entry_id"], s.get("source_slug", ""), gloss,
                         harness.get("version"), batch_id),
                    )
                for dup in (also_map.get(synset_id) or {}).get(s.get("entry_id", ""), []):
                    ok, _ = lookup_verified_headword(se_conn, dup["entry_id"], s["lang"], has_headword=False)
                    if ok:
                        conn.execute(
                            """INSERT OR IGNORE INTO sense_evidence
                               (sense_id, entry_id, source_slug, role, matched_gloss, harness_version, run_id)
                               VALUES (?, ?, ?, 'also_attested', ?, ?, ?)""",
                            (sense_id, dup["entry_id"], dup.get("source_slug", ""),
                             dup.get("matched_gloss"), harness.get("version"), batch_id),
                        )

            for cand in item.get("parked_candidates", []):
                conn.execute(
                    """
                    INSERT OR IGNORE INTO new_concept_candidates (
                        lang, lemma, raw_headword, pos, gloss_et, source_slug, entry_id, discovered_from_estwn_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cand["lang"],
                        cand["lemma"],
                        cand.get("raw_headword", cand["lemma"]),
                        cand.get("pos", pos),
                        cand["gloss_et"],
                        cand.get("source_slug", ""),
                        cand.get("entry_id", ""),
                        estwn_id,
                    ),
                )
                parked_count += 1

        conn.execute(
            "UPDATE batch_runs SET status='done', finished_at=datetime('now') WHERE batch_id=?",
            (batch_id,),
        )
        ili_queue_total = conn.execute(
            "SELECT COUNT(*) FROM lewn_synsets WHERE ili_status='needs_check' AND adversarial_status != 'merged_to_estwn'"
        ).fetchone()[0]
        conn.commit()
    except Exception as exc:
        conn.rollback()
        conn.execute(
            """INSERT INTO batch_runs (batch_id, stage, status, note) VALUES (?, ?, 'failed', ?)
               ON CONFLICT(batch_id) DO UPDATE SET status='failed', note=excluded.note
               WHERE batch_runs.status != 'done'""",
            (batch_id, data.get("stage", "expand_merge"), str(exc)),
        )
        conn.commit()
        conn.close()
        if se_conn:
            se_conn.close()
        raise

    conn.close()
    if se_conn:
        se_conn.close()
    print(
        f"Batch '{batch_id}' ({default_layer}) applied: {mapped_synsets} mapped, "
        f"{new_synsets} new synsets, {gaps_marked} gaps, {review_count} need review, {senses_added} senses "
        f"({senses_rejected} rejected unverified, {senses_held} held as non-exact), {parked_count} parked candidates, "
        f"{ili_flagged_count} ILI flagged ({ili_queue_total}/20 queued)."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", type=Path)
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--se-db", type=Path, default=None, help="Verify entry_id against south_estonian.db")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    apply_batch(args.batch, args.db, args.force, args.se_db)
