#!/usr/bin/env python3
"""Parse estwn-et-2.7.0.xml into the resumable SQLite working database (lewn.db)
including FTS5 full-text search over EstWN lemmas & definitions.
"""

import argparse
import sqlite3
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS estwn_synsets (
    synset_id TEXT PRIMARY KEY,
    pos TEXT NOT NULL,
    ili TEXT DEFAULT '',
    definition TEXT DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending', -- 'pending' | 'mapped' | 'gap' | 'needs_review'
    batch_id TEXT,
    updated_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS estwn_lemmas (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    synset_id TEXT NOT NULL,
    lemma TEXT NOT NULL,
    pos TEXT NOT NULL,
    sense_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_estwn_lemmas_synset ON estwn_lemmas(synset_id);
CREATE INDEX IF NOT EXISTS idx_estwn_lemmas_lemma ON estwn_lemmas(lemma);

CREATE TABLE IF NOT EXISTS estwn_relations (
    src_synset TEXT NOT NULL,
    rel_type TEXT NOT NULL,
    target_synset TEXT NOT NULL,
    PRIMARY KEY (src_synset, rel_type, target_synset)
);
CREATE INDEX IF NOT EXISTS idx_estwn_rel_src ON estwn_relations(src_synset);

CREATE VIRTUAL TABLE IF NOT EXISTS estwn_fts USING fts5(
    synset_id UNINDEXED,
    pos UNINDEXED,
    lemmas,
    definition,
    tokenize='unicode61'
);

CREATE TABLE IF NOT EXISTS new_concept_candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    lang TEXT NOT NULL,
    lemma TEXT NOT NULL,
    raw_headword TEXT,
    pos TEXT DEFAULT 'n',
    gloss_et TEXT NOT NULL,
    source_slug TEXT,
    entry_id TEXT,
    discovered_from_estwn_id TEXT,
    status TEXT NOT NULL DEFAULT 'pending', -- 'pending' | 'matched_to_estwn' | 'promoted_new'
    resolved_synset_id TEXT,
    created_at TEXT DEFAULT (datetime('now')),
    UNIQUE(lang, lemma, gloss_et)
);

CREATE TABLE IF NOT EXISTS lewn_synsets (
    synset_id TEXT PRIMARY KEY,
    origin TEXT NOT NULL, -- 'estwn_mapped' | 'new_le_concept'
    layer TEXT NOT NULL DEFAULT 'dict_core', -- 'dict_core' | 'corpus_ext'
    estwn_id TEXT,
    ili TEXT DEFAULT '',
    pos TEXT NOT NULL,
    definition_et TEXT DEFAULT '',
    definition_en TEXT DEFAULT '',
    ili_status TEXT NOT NULL DEFAULT 'ok', -- 'ok' | 'needs_check' | 'verified' | 'cleared'
    ili_note TEXT DEFAULT '',
    status TEXT NOT NULL DEFAULT 'draft', -- 'draft' | 'verified'
    adversarial_status TEXT NOT NULL DEFAULT 'n/a', -- 'n/a' | 'pending' | 'survived' | 'merged_to_estwn'
    adversarial_note TEXT DEFAULT '',
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS lewn_senses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    synset_id TEXT NOT NULL,
    lang TEXT NOT NULL, -- vro, seto, mulgi, tartu, leivu, lutsi, kraasna
    lemma TEXT NOT NULL,
    raw_headword TEXT,
    pos TEXT NOT NULL,
    layer TEXT NOT NULL DEFAULT 'dict_core', -- 'dict_core' | 'corpus_ext'
    source_slug TEXT,
    entry_id TEXT,
    match_type TEXT, -- 'eq_synonym' | 'eq_near_synonym' | 'corpus_attested'
    confidence REAL DEFAULT 0.0,
    evidence_note TEXT,
    dictionary_evidence TEXT,
    verified_by TEXT DEFAULT 'llm_judge',
    created_at TEXT DEFAULT (datetime('now')),
    UNIQUE(synset_id, lang, lemma, layer)
);
CREATE INDEX IF NOT EXISTS idx_lewn_senses_synset ON lewn_senses(synset_id);
CREATE INDEX IF NOT EXISTS idx_lewn_senses_lang ON lewn_senses(lang);
CREATE INDEX IF NOT EXISTS idx_lewn_senses_layer ON lewn_senses(layer);

CREATE TABLE IF NOT EXISTS lewn_relations (
    src_synset TEXT NOT NULL,
    rel_type TEXT NOT NULL,
    target_synset TEXT NOT NULL,
    origin TEXT NOT NULL DEFAULT 'estwn_inherited', -- 'estwn_inherited' | 'new_hypernym'
    PRIMARY KEY (src_synset, rel_type, target_synset)
);

CREATE TABLE IF NOT EXISTS batch_runs (
    batch_id TEXT PRIMARY KEY,
    stage TEXT NOT NULL,
    status TEXT NOT NULL, -- 'running' | 'done' | 'failed'
    item_count INTEGER DEFAULT 0,
    started_at TEXT DEFAULT (datetime('now')),
    finished_at TEXT,
    note TEXT
);
"""


def parse_pos_from_synset_id(synset_id: str) -> str:
    parts = synset_id.rsplit("-", 1)
    return parts[1] if len(parts) == 2 else "n"


def init_db(xml_path: Path, db_path: Path, force: bool = False) -> None:
    if db_path.exists() and not force:
        conn = sqlite3.connect(db_path)
        count = conn.execute("SELECT COUNT(*) FROM estwn_synsets").fetchone()[0]
        if count > 0:
            print(f"Database {db_path} already initialized with {count:,} EstWN synsets. Use --force to rebuild.")
            conn.close()
            return
        conn.close()

    if force and db_path.exists():
        db_path.unlink()

    t0 = time.time()
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)

    lemma_batch = []
    synset_batch = []
    rel_batch = []
    lemmas_by_synset = defaultdict(list)

    print(f"Streaming {xml_path} into {db_path}...")
    for _, elem in ET.iterparse(xml_path, events=("end",)):
        tag = elem.tag
        if tag == "LexicalEntry":
            lemma_el = elem.find("Lemma")
            if lemma_el is not None:
                written_form = lemma_el.attrib.get("writtenForm", "")
                pos = lemma_el.attrib.get("partOfSpeech", "")
                for sense_el in elem.findall("Sense"):
                    synset_id = sense_el.attrib.get("synset", "")
                    sense_id = sense_el.attrib.get("id", "")
                    if synset_id and written_form:
                        lemma_batch.append((synset_id, written_form, pos, sense_id))
                        lemmas_by_synset[synset_id].append(written_form)
            elem.clear()

        elif tag == "Synset":
            synset_id = elem.attrib.get("id", "")
            ili = elem.attrib.get("ili", "")
            pos = parse_pos_from_synset_id(synset_id)
            def_el = elem.find("Definition")
            definition = (def_el.text or "").strip() if def_el is not None else ""
            if synset_id:
                synset_batch.append((synset_id, pos, ili, definition))
                for rel_el in elem.findall("SynsetRelation"):
                    rel_type = rel_el.attrib.get("relType", "")
                    target = rel_el.attrib.get("target", "")
                    if rel_type and target:
                        rel_batch.append((synset_id, rel_type, target))
            elem.clear()

        if len(lemma_batch) >= 10000:
            conn.executemany(
                "INSERT INTO estwn_lemmas (synset_id, lemma, pos, sense_id) VALUES (?, ?, ?, ?)",
                lemma_batch,
            )
            lemma_batch.clear()

        if len(synset_batch) >= 10000:
            conn.executemany(
                "INSERT OR IGNORE INTO estwn_synsets (synset_id, pos, ili, definition) VALUES (?, ?, ?, ?)",
                synset_batch,
            )
            synset_batch.clear()

        if len(rel_batch) >= 10000:
            conn.executemany(
                "INSERT OR IGNORE INTO estwn_relations (src_synset, rel_type, target_synset) VALUES (?, ?, ?)",
                rel_batch,
            )
            rel_batch.clear()

    if lemma_batch:
        conn.executemany(
            "INSERT INTO estwn_lemmas (synset_id, lemma, pos, sense_id) VALUES (?, ?, ?, ?)",
            lemma_batch,
        )
    if synset_batch:
        conn.executemany(
            "INSERT OR IGNORE INTO estwn_synsets (synset_id, pos, ili, definition) VALUES (?, ?, ?, ?)",
            synset_batch,
        )
    if rel_batch:
        conn.executemany(
            "INSERT OR IGNORE INTO estwn_relations (src_synset, rel_type, target_synset) VALUES (?, ?, ?)",
            rel_batch,
        )

    # Populate FTS5 index
    print("Building FTS5 index (estwn_fts)...")
    fts_rows = []
    for synset_id, pos, _, definition in conn.execute("SELECT synset_id, pos, ili, definition FROM estwn_synsets"):
        lemma_str = ", ".join(lemmas_by_synset.get(synset_id, []))
        fts_rows.append((synset_id, pos, lemma_str, definition))
        if len(fts_rows) >= 10000:
            conn.executemany(
                "INSERT INTO estwn_fts (synset_id, pos, lemmas, definition) VALUES (?, ?, ?, ?)",
                fts_rows,
            )
            fts_rows.clear()
    if fts_rows:
        conn.executemany(
            "INSERT INTO estwn_fts (synset_id, pos, lemmas, definition) VALUES (?, ?, ?, ?)",
            fts_rows,
        )

    conn.commit()
    n_synsets = conn.execute("SELECT COUNT(*) FROM estwn_synsets").fetchone()[0]
    n_lemmas = conn.execute("SELECT COUNT(*) FROM estwn_lemmas").fetchone()[0]
    n_rels = conn.execute("SELECT COUNT(*) FROM estwn_relations").fetchone()[0]
    conn.close()

    elapsed = time.time() - t0
    print(f"Done in {elapsed:.1f}s: {n_synsets:,} synsets, {n_lemmas:,} lemmas, {n_rels:,} relations (with FTS5).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--xml", type=Path, default=Path("estwn-et-2.7/estwn-et-2.7.0.xml"))
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    init_db(args.xml, args.db, args.force)
