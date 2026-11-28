"""Harness versioning and the v2 schema (provenance, evidence, sense ledger, groups).

Every link or proposal records the harness version that produced it, so that links made by
an older retrieval/prompt setup can be re-judged, confirmed or superseded later without
being deleted. A newer version is *not* assumed to be more correct: agreement is logged as a
confirmation, disagreement goes to the conflict queue.
"""

from __future__ import annotations

import hashlib
import inspect
import sqlite3

LEGACY_VERSION = "h1-legacy"
HARNESS_VERSION = "h2"
DETERMINISTIC = "deterministic"
HARNESS_CHANGELOG = {
    "h1-legacy": "Original synset-first expansion; 25-candidate retrieval with per-lemma cap of 7 "
                 "(exact dictionary hits could be dropped, e.g. Mulgi välk).",
    "h2": "Exact-gloss hits get their own budget (round-robin per lemma/variety), duplicates share a "
          "slot and keep also_attested_in, 8 slots reserved for fuzzy stages, overflow recorded; "
          "provenance, evidence table, sense ledger, reverse (dictionary-first) pass, candidate "
          "grouping and critic v2 decisions.",
}

V2_SENSE_COLUMNS = {
    "harness_version": "TEXT",
    "model": "TEXT",
    "prompt_hash": "TEXT",
    "run_id": "TEXT",
    "confirmed_harness": "TEXT",
    "link_status": "TEXT NOT NULL DEFAULT 'active'",  # active | superseded
    "superseded_by": "INTEGER",
}

V2_SCHEMA = """
CREATE TABLE IF NOT EXISTS sense_evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sense_id INTEGER NOT NULL,
    entry_id TEXT NOT NULL,
    source_slug TEXT,
    role TEXT NOT NULL DEFAULT 'primary',          -- primary | also_attested
    matched_gloss TEXT,
    harness_version TEXT,
    run_id TEXT,
    created_at TEXT DEFAULT (datetime('now')),
    UNIQUE(sense_id, entry_id)
);
CREATE INDEX IF NOT EXISTS idx_sense_evidence_entry ON sense_evidence(entry_id);

CREATE TABLE IF NOT EXISTS link_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sense_id INTEGER NOT NULL,
    event TEXT NOT NULL,                           -- created | confirmed | conflict | superseded | moved
    harness_version TEXT,
    run_id TEXT,
    model TEXT,
    note TEXT,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS dict_sense_ledger (
    unit_id TEXT PRIMARY KEY,                      -- entry_id '#' sense_key
    entry_id TEXT NOT NULL,
    source_slug TEXT NOT NULL,
    lang TEXT NOT NULL,
    headword TEXT NOT NULL,
    pos TEXT,
    sense_key TEXT NOT NULL,
    unit_kind TEXT NOT NULL DEFAULT 'sense',       -- sense | phrase
    glosses_et TEXT NOT NULL,                      -- JSON list
    freq INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'unmapped',
    -- unmapped | mapped_pass1 | mapped_pass2 | entry_linked_sense_unknown | duplicate | not_lexical
    -- | ambiguous | no_match | candidate_new | grouped | merged | survived | unresolved
    synset_id TEXT,
    sense_id INTEGER,
    harness_version TEXT,
    run_id TEXT,
    note TEXT,
    updated_at TEXT DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_ledger_status ON dict_sense_ledger(status, lang);
CREATE INDEX IF NOT EXISTS idx_ledger_entry ON dict_sense_ledger(entry_id);

CREATE TABLE IF NOT EXISTS reverse_source_uses (
    unit_id TEXT PRIMARY KEY, parent_id TEXT NOT NULL, evidence_json TEXT NOT NULL,
    quote TEXT NOT NULL, query_et TEXT NOT NULL, model TEXT, run_id TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_reverse_source_parent ON reverse_source_uses(parent_id);

CREATE TABLE IF NOT EXISTS reverse_entry_audits (
    unit_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, outcome TEXT NOT NULL
);

CREATE VIEW IF NOT EXISTS reverse_use_coverage AS
SELECT u.parent_id, count(*) AS uses_total,
       sum(CASE WHEN l.status='mapped_pass2' THEN 1 ELSE 0 END) AS uses_linked,
       sum(CASE WHEN l.status='unmapped' THEN 1 ELSE 0 END) AS uses_pending,
       sum(CASE WHEN l.status NOT IN ('mapped_pass2','unmapped') THEN 1 ELSE 0 END) AS uses_unresolved
FROM reverse_source_uses u JOIN dict_sense_ledger l ON l.unit_id=u.unit_id GROUP BY u.parent_id;

CREATE TABLE IF NOT EXISTS reverse_proposals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    unit_id TEXT NOT NULL,
    synset_id TEXT,
    decision TEXT NOT NULL,                        -- link | none | ambiguous | not_lexical
    match_type TEXT,
    confidence REAL,
    origin TEXT NOT NULL,                          -- exact_unique | judge
    candidates_json TEXT,
    evidence_json TEXT,
    status TEXT NOT NULL DEFAULT 'proposed',       -- proposed | applied | rejected | conflict
    harness_version TEXT,
    run_id TEXT,
    note TEXT,
    created_at TEXT DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_reverse_unit ON reverse_proposals(unit_id);

CREATE TABLE IF NOT EXISTS candidate_groups (
    group_id TEXT PRIMARY KEY,
    pos TEXT,
    definition_et TEXT DEFAULT '',
    status TEXT NOT NULL DEFAULT 'proposed',       -- proposed | confirmed | split | rejected | minted
    signals_json TEXT,
    synset_id TEXT,
    harness_version TEXT,
    run_id TEXT,
    created_at TEXT DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS candidate_group_members (
    group_id TEXT NOT NULL,
    unit_id TEXT NOT NULL,
    signals TEXT,
    PRIMARY KEY (group_id, unit_id)
);

CREATE TABLE IF NOT EXISTS hypernym_proposals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    synset_id TEXT NOT NULL,
    target_synset TEXT NOT NULL,
    reason TEXT,
    status TEXT NOT NULL DEFAULT 'proposed',       -- proposed | accepted | rejected
    harness_version TEXT,
    run_id TEXT,
    created_at TEXT DEFAULT (datetime('now')),
    UNIQUE(synset_id, target_synset)
);
"""


def prompt_fingerprint(*parts: object) -> str:
    """Short stable hash of prompt text / schema / function source."""
    digest = hashlib.sha256()
    for part in parts:
        text = inspect.getsource(part) if callable(part) else str(part)
        digest.update(text.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()[:12]


def harness_metadata(model: str | None, *prompt_parts: object, version: str = HARNESS_VERSION) -> dict:
    return {"version": version, "model": model, "prompt_hash": prompt_fingerprint(*prompt_parts)}


def agy_model_tag(model: str) -> str:
    return f"agy-{model}"


def ensure_v2_schema(conn: sqlite3.Connection) -> None:
    """Idempotent, additive migration. Tags pre-existing links as legacy and seeds evidence."""
    cols = {row[1] for row in conn.execute("PRAGMA table_info(lewn_senses)")}
    for name, decl in V2_SENSE_COLUMNS.items():
        if name not in cols:
            conn.execute(f"ALTER TABLE lewn_senses ADD COLUMN {name} {decl}")
    for statement in V2_SCHEMA.split(";\n"):
        if statement.strip():
            conn.execute(statement)
    if "evidence_json" not in {row[1] for row in conn.execute("PRAGMA table_info(reverse_proposals)")}:
        conn.execute("ALTER TABLE reverse_proposals ADD COLUMN evidence_json TEXT")
    if "confirmed_model" not in {row[1] for row in conn.execute("PRAGMA table_info(candidate_groups)")}:
        conn.execute("ALTER TABLE candidate_groups ADD COLUMN confirmed_model TEXT")
    if "confirmation_note" not in {row[1] for row in conn.execute("PRAGMA table_info(candidate_groups)")}:
        conn.execute("ALTER TABLE candidate_groups ADD COLUMN confirmation_note TEXT")
    conn.execute("UPDATE lewn_senses SET harness_version=? WHERE harness_version IS NULL", (LEGACY_VERSION,))
    conn.execute(
        """
        INSERT OR IGNORE INTO sense_evidence (sense_id, entry_id, source_slug, role, harness_version)
        SELECT id, entry_id, source_slug, 'primary', harness_version FROM lewn_senses
        WHERE entry_id IS NOT NULL AND entry_id != ''
        """
    )


def record_link_event(
    conn: sqlite3.Connection, sense_id: int, event: str, meta: dict | None, run_id: str, note: str = ""
) -> None:
    meta = meta or {}
    conn.execute(
        "INSERT INTO link_events (sense_id, event, harness_version, run_id, model, note) VALUES (?,?,?,?,?,?)",
        (sense_id, event, meta.get("version", HARNESS_VERSION), run_id, meta.get("model"), note),
    )
