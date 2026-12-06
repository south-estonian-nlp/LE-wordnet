"""Harness versioning and the v3 Word-Dossier schema + in-place migration.

Tables kept compatible with `voro-mcp-private`:
- `estwn_synsets`, `estwn_lemmas`, `estwn_relations`, `estwn_fts`
- `pwn_synsets`, `pwn_lemmas`, `pwn_fts`, `ili_en`, `ili_en_lemmas`, `ili_en_fts`
- `lewn_synsets`, `lewn_senses`, `lewn_relations`

Core pipeline tracking tables (simplified, zero redundant JSON batch round-trips):
- `dict_sense_ledger`: one row per dictionary meaning/MWE unit (`sense` | `mwe`), with canonical_lemma & target_lang
- `unit_links`: many-to-many `(unit_id, sense_id)` allowing one dictionary unit to map to 0..N synsets
- `sense_evidence`: entry-level provenance (`primary` | `also_attested`) per active sense
- `archived_senses`: lossless archive of superseded `h1-legacy` or replaced senses (keeps `lewn_senses` clean)
- `review_decisions`: unified log of dossier judgements, legacy overrides, conflicts, and token usage
- `unmatched_concepts`: deferred queue of attested unmatched concepts for global clustering & minting
- `candidate_groups` / `candidate_group_members` / `hypernym_proposals`: global new-concept minting & critic
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

from ortho import canonical_lemma

LEGACY_VERSION = "h1-legacy"
HARNESS_VERSION = "h3-dossier"
DETERMINISTIC = "deterministic"
DERIVED_SOURCES = {"smugri4_vasted_n"}

V2_SENSE_COLUMNS = {
    "harness_version": "TEXT",
    "model": "TEXT",
    "prompt_hash": "TEXT",
    "run_id": "TEXT",
    "confirmed_harness": "TEXT",
    "link_status": "TEXT NOT NULL DEFAULT 'active'",
    "superseded_by": "INTEGER",
}

V3_LEDGER_COLUMNS = {
    "canonical_lemma": "TEXT",
    "target_lang": "TEXT NOT NULL DEFAULT 'et'",
    "example_text": "TEXT DEFAULT ''",
}

V3_SCHEMA = """
CREATE TABLE IF NOT EXISTS sense_evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sense_id INTEGER NOT NULL,
    entry_id TEXT NOT NULL,
    source_slug TEXT,
    role TEXT NOT NULL DEFAULT 'primary',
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
    event TEXT NOT NULL,
    harness_version TEXT,
    run_id TEXT,
    model TEXT,
    note TEXT,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS dict_sense_ledger (
    unit_id TEXT PRIMARY KEY,
    entry_id TEXT NOT NULL,
    source_slug TEXT NOT NULL,
    lang TEXT NOT NULL,
    headword TEXT NOT NULL,
    canonical_lemma TEXT,
    pos TEXT,
    sense_key TEXT NOT NULL,
    unit_kind TEXT NOT NULL DEFAULT 'sense',
    target_lang TEXT NOT NULL DEFAULT 'et',
    glosses_et TEXT NOT NULL,
    example_text TEXT DEFAULT '',
    freq INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'unmapped',
    synset_id TEXT,
    sense_id INTEGER,
    harness_version TEXT,
    run_id TEXT,
    note TEXT,
    updated_at TEXT DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_ledger_status ON dict_sense_ledger(status, lang);
CREATE INDEX IF NOT EXISTS idx_ledger_entry ON dict_sense_ledger(entry_id);
CREATE INDEX IF NOT EXISTS idx_ledger_canonical ON dict_sense_ledger(lang, canonical_lemma);

CREATE TABLE IF NOT EXISTS unit_links (
    unit_id TEXT NOT NULL,
    sense_id INTEGER NOT NULL,
    synset_id TEXT NOT NULL,
    citation TEXT DEFAULT '',
    reason TEXT DEFAULT '',
    harness_version TEXT,
    run_id TEXT,
    created_at TEXT DEFAULT (datetime('now')),
    PRIMARY KEY (unit_id, sense_id)
);
CREATE INDEX IF NOT EXISTS idx_unit_links_sense ON unit_links(sense_id);
CREATE INDEX IF NOT EXISTS idx_unit_links_synset ON unit_links(synset_id);

CREATE TABLE IF NOT EXISTS archived_senses (
    archive_id INTEGER PRIMARY KEY AUTOINCREMENT,
    original_sense_id INTEGER NOT NULL,
    synset_id TEXT NOT NULL,
    lang TEXT NOT NULL,
    lemma TEXT NOT NULL,
    raw_headword TEXT,
    pos TEXT,
    layer TEXT,
    source_slug TEXT,
    entry_id TEXT,
    match_type TEXT,
    confidence REAL,
    evidence_note TEXT,
    dictionary_evidence TEXT,
    verified_by TEXT,
    harness_version TEXT,
    model TEXT,
    run_id TEXT,
    replaced_by_sense_id INTEGER,
    archive_reason TEXT NOT NULL,
    archived_run_id TEXT,
    archived_at TEXT DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_archived_senses_entry ON archived_senses(entry_id, lang);

CREATE TABLE IF NOT EXISTS review_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    dossier_key TEXT NOT NULL,
    unit_id TEXT,
    action TEXT NOT NULL,
    synset_id TEXT,
    old_synset_id TEXT,
    model TEXT,
    harness_version TEXT,
    citation TEXT,
    note TEXT,
    usage_json TEXT,
    created_at TEXT DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_review_decisions_unit ON review_decisions(unit_id);
CREATE INDEX IF NOT EXISTS idx_review_decisions_run ON review_decisions(run_id);

CREATE TABLE IF NOT EXISTS unmatched_concepts (
    unit_id TEXT PRIMARY KEY,
    entry_id TEXT NOT NULL,
    lang TEXT NOT NULL,
    lemma TEXT NOT NULL,
    raw_headword TEXT,
    source_slug TEXT NOT NULL,
    pos TEXT,
    glosses_json TEXT NOT NULL,
    definition_et TEXT NOT NULL,
    citation TEXT DEFAULT '',
    evidence_json TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    group_id TEXT,
    resolved_synset_id TEXT,
    model TEXT,
    run_id TEXT,
    created_at TEXT DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_unmatched_status ON unmatched_concepts(status, lang);

CREATE TABLE IF NOT EXISTS candidate_groups (
    group_id TEXT PRIMARY KEY,
    pos TEXT,
    definition_et TEXT DEFAULT '',
    definition_en TEXT DEFAULT '',
    status TEXT NOT NULL DEFAULT 'proposed',
    signals_json TEXT,
    synset_id TEXT,
    harness_version TEXT,
    run_id TEXT,
    confirmed_model TEXT,
    confirmation_note TEXT,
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
    status TEXT NOT NULL DEFAULT 'proposed',
    harness_version TEXT,
    run_id TEXT,
    created_at TEXT DEFAULT (datetime('now')),
    UNIQUE(synset_id, target_synset)
);
"""


def prompt_fingerprint(*parts: object) -> str:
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
    """Idempotent additive schema setup (v3 dossier schema, kept under ensure_v2_schema alias)."""
    sense_cols = {row[1] for row in conn.execute("PRAGMA table_info(lewn_senses)")}
    for name, decl in V2_SENSE_COLUMNS.items():
        if name not in sense_cols:
            conn.execute(f"ALTER TABLE lewn_senses ADD COLUMN {name} {decl}")

    # Create dict_sense_ledger first if absent, or add missing v3 columns if pre-existing
    has_ledger = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='dict_sense_ledger'"
    ).fetchone()
    if has_ledger:
        ledger_cols = {row[1] for row in conn.execute("PRAGMA table_info(dict_sense_ledger)")}
        for name, decl in V3_LEDGER_COLUMNS.items():
            if name not in ledger_cols:
                conn.execute(f"ALTER TABLE dict_sense_ledger ADD COLUMN {name} {decl}")

    for statement in V3_SCHEMA.split(";\n"):
        if statement.strip():
            conn.execute(statement)

    # Ensure extra columns on candidate_groups for pre-existing DBs
    cg_cols = {row[1] for row in conn.execute("PRAGMA table_info(candidate_groups)")}
    for name, decl in {
        "definition_en": "TEXT DEFAULT ''",
        "confirmed_model": "TEXT",
        "confirmation_note": "TEXT",
    }.items():
        if name not in cg_cols:
            conn.execute(f"ALTER TABLE candidate_groups ADD COLUMN {name} {decl}")

    # Fast case-insensitive index on estwn_lemmas for L1 retrieval
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='estwn_lemmas'").fetchone():
        conn.execute("CREATE INDEX IF NOT EXISTS idx_estwn_lemmas_lower ON estwn_lemmas(LOWER(lemma))")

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


def _sense_priority(row: tuple) -> tuple:
    """Lower tuple = higher priority surviving sense during orthographic deduplication."""
    # row = (id, synset_id, lang, lemma, raw_headword, layer, source_slug, verified_by, harness_version, confidence)
    _, _, _, _, _, _, src, vby, hvers, conf = row
    src_rank = 2 if src in DERIVED_SOURCES else (1 if src in {"eki_ems_dictionary", "eki_vms_dictionary"} else 0)
    ver_rank = 0 if vby in {"ekilex_exact", "wikidata_exact"} else (1 if hvers != LEGACY_VERSION else 2)
    return (ver_rank, src_rank, -(conf or 0.0), row[0])


def migrate_v3(db_path: Path, run_id: str = "migrate_v3") -> dict:
    """In-place v3 migration:
    1. Apply v3 schema.
    2. Normalize existing `lewn_senses.lemma` to practical orthography, preserving `raw_headword`.
    3. Losslessly collapse orthographic duplicate senses into `sense_evidence`.
    4. Seed `unit_links` from already-mapped ledger rows.
    5. Drop dead empty legacy tables (`new_concept_candidates`, `reverse_proposals`, etc.).
    """
    conn = sqlite3.connect(db_path)
    ensure_v2_schema(conn)

    # 1. Populate raw_headword wherever null/empty before normalizing lemma
    conn.execute("UPDATE lewn_senses SET raw_headword = lemma WHERE raw_headword IS NULL OR raw_headword = ''")

    # 2. Group all lewn_senses by (synset_id, lang, canonical_lemma, layer)
    rows = conn.execute(
        """SELECT id, synset_id, lang, lemma, raw_headword, layer, source_slug, verified_by, harness_version, confidence
           FROM lewn_senses ORDER BY id"""
    ).fetchall()

    lower_estwn_sids = {
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT synset_id FROM estwn_lemmas WHERE substr(lemma, 1, 1) != upper(substr(lemma, 1, 1))"
        ).fetchall()
    } if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='estwn_lemmas'").fetchone() else set()

    groups: dict[tuple[str, str, str, str], list[tuple]] = defaultdict(list)
    for row in rows:
        sid, lang, old_lemma, raw_hw, layer, src = row[1], row[2], row[3], row[4], row[5], row[6]
        clean = canonical_lemma(raw_hw or old_lemma, lang=lang)
        # Wiki article titles are always Sentence-cased; lowercase common nouns when EstWN has a lowercase lemma
        if src in {"fiu_vrowiki", "fiu_vrowiki_dictionary"} and sid in lower_estwn_sids:
            if clean and clean[0].isupper() and (len(clean) == 1 or clean[1].islower()):
                clean = clean[0].lower() + clean[1:]
        groups[(sid, lang, clean, layer)].append(row)

    merged_dups = 0
    renamed = 0
    # Pass A: merge duplicate rows that collapse to the same canonical key
    for (sid, lang, clean, layer), members in groups.items():
        members.sort(key=_sense_priority)
        keeper = members[0]
        keeper_id = keeper[0]
        for dup in members[1:]:
            dup_id = dup[0]
            # Transfer all sense_evidence from dup -> keeper as also_attested
            for ev_entry, ev_src, ev_gloss, ev_hver, ev_run in conn.execute(
                "SELECT entry_id, source_slug, matched_gloss, harness_version, run_id FROM sense_evidence WHERE sense_id=?",
                (dup_id,),
            ).fetchall():
                conn.execute(
                    """INSERT OR IGNORE INTO sense_evidence
                       (sense_id, entry_id, source_slug, role, matched_gloss, harness_version, run_id)
                       VALUES (?, ?, ?, 'also_attested', ?, ?, ?)""",
                    (keeper_id, ev_entry, ev_src, ev_gloss, ev_hver, ev_run),
                )
            conn.execute("DELETE FROM sense_evidence WHERE sense_id=?", (dup_id,))
            conn.execute("UPDATE dict_sense_ledger SET sense_id=? WHERE sense_id=?", (keeper_id, dup_id))
            conn.execute("UPDATE OR IGNORE unit_links SET sense_id=? WHERE sense_id=?", (keeper_id, dup_id))
            conn.execute("DELETE FROM unit_links WHERE sense_id=?", (dup_id,))
            conn.execute(
                """INSERT INTO review_decisions (run_id, dossier_key, action, synset_id, harness_version, note)
                   VALUES (?, ?, 'ortho_dedup', ?, ?, ?)""",
                (run_id, f"{lang}:{clean}", sid, HARNESS_VERSION,
                 f"merged duplicate sense {dup_id} ({dup[3]}) into {keeper_id} ({keeper[3]})"),
            )
            conn.execute("DELETE FROM lewn_senses WHERE id=?", (dup_id,))
            merged_dups += 1

    # Pass B: update keeper lemmas to clean canonical practical orthography
    # (Done after Pass A so UNIQUE(synset_id, lang, lemma, layer) never collides mid-update)
    for (sid, lang, clean, layer), members in groups.items():
        members.sort(key=_sense_priority)
        keeper = members[0]
        keeper_id, old_lemma = keeper[0], keeper[3]
        if old_lemma != clean:
            # Handle case where another keeper still temporarily holds `clean`? Impossible because
            # groups are keyed by exact `(sid, lang, clean, layer)` — unless an older un-updated row
            # has `lemma == clean` whose OWN canonical is different. Safe two-step via temp prefix if needed:
            clash = conn.execute(
                "SELECT id FROM lewn_senses WHERE synset_id=? AND lang=? AND lemma=? AND layer=? AND id!=?",
                (sid, lang, clean, layer, keeper_id),
            ).fetchone()
            if clash:
                conn.execute("UPDATE lewn_senses SET lemma=? WHERE id=?", (f"__tmp_{clash[0]}__", clash[0]))
            conn.execute("UPDATE lewn_senses SET lemma=? WHERE id=?", (clean, keeper_id))
            renamed += 1

    # 3. Seed unit_links from already-mapped dict_sense_ledger rows
    seeded_links = conn.execute(
        """INSERT OR IGNORE INTO unit_links (unit_id, sense_id, synset_id, harness_version, run_id)
           SELECT l.unit_id, l.sense_id, l.synset_id, l.harness_version, l.run_id
           FROM dict_sense_ledger l
           JOIN lewn_senses s ON s.id = l.sense_id
           WHERE l.sense_id IS NOT NULL AND l.synset_id IS NOT NULL"""
    ).rowcount

    # 4. Drop dead empty legacy tables/views cleanly
    dropped: list[str] = []
    for view_name in ("reverse_use_coverage",):
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='view' AND name=?", (view_name,)).fetchone():
            conn.execute(f"DROP VIEW {view_name}")
            dropped.append(view_name)
    for tbl in ("new_concept_candidates", "reverse_proposals", "reverse_source_uses", "reverse_entry_audits"):
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (tbl,)).fetchone():
            cnt = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            if cnt == 0:
                conn.execute(f"DROP TABLE {tbl}")
                dropped.append(tbl)

    conn.commit()
    active_senses = conn.execute("SELECT COUNT(*) FROM lewn_senses").fetchone()[0]
    conn.close()
    return {
        "renamed_lemmas": renamed,
        "merged_orthographic_duplicates": merged_dups,
        "seeded_unit_links": seeded_links,
        "dropped_empty_tables": dropped,
        "active_senses_after": active_senses,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run v3 schema migration on lewn.db")
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    args = parser.parse_args()
    print(json.dumps(migrate_v3(args.db), indent=2, ensure_ascii=False))
