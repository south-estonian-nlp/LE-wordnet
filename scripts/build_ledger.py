#!/usr/bin/env python3
"""Build / refresh the dictionary sense ledger.

A ledger *unit* is one dictionary meaning: a definition row of an entry, split further at ';'
(commas separate synonymous glosses inside one meaning). Sense labels ("1", "2", phrase labels)
are stored as context but do not define units, because many entries have unlabelled rows that are
different meanings. Every eligible unit ends up with a status; the goal is not that every unit
maps, but that none is silently never looked at. Unit ids are
``entry_id#sense_label#row.clause`` and depend on the row order of the dictionary snapshot.

Only Estonian-glossed definitions are tracked (English-only sources are out of scope for now).
The South Estonian database is opened read-only.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

from dictionary_evidence import DERIVED_SOURCES, USAGE_SOURCES, normalized
from harness import HARNESS_VERSION, ensure_v2_schema

DEFAULT_SE_DB = Path(__file__).resolve().parents[2] / "voro-mcp-private/data/south_estonian.db"
SENSE_LABEL = re.compile(r"\d+[a-z]?|[IVX]+|[a-z]")
# Statuses a rebuild may recompute; anything later passes decided is preserved.
REFRESHABLE = ("unmapped", "entry_linked_sense_unknown")


def classify_sense_label(label: str | None) -> tuple[str, str]:
    """Return (sense_key, unit_kind) for a dict_definitions.sense value."""
    label = normalized(label or "")
    if not label or SENSE_LABEL.fullmatch(label):
        return label, "sense"
    return label, "phrase"


def headword_key(text: str) -> str:
    return normalized(text or "").lower().translate(str.maketrans("", "", "´'`|."))


def split_glosses(text: str) -> list[str]:
    return [normalized(part) for part in re.split(r"[;,]", text) if normalized(part)]


def build_ledger(db_path: Path, se_db_path: Path = DEFAULT_SE_DB, sources: set[str] | None = None) -> dict:
    se = sqlite3.connect(f"file:{se_db_path}?mode=ro", uri=True)
    conn = sqlite3.connect(db_path)
    ensure_v2_schema(conn)

    excluded = sorted(USAGE_SOURCES)
    placeholders = ",".join("?" for _ in excluded)
    rows = se.execute(
        f"""
        SELECT e.entry_id, e.source_slug, e.lang, e.headword, e.pos, d.sense, d.definition_text, d.id
        FROM dict_entries e JOIN dict_definitions d ON d.entry_rowid = e.id
        WHERE d.target_lang = 'et' AND e.lookup_key != '' AND e.source_slug NOT IN ({placeholders})
        ORDER BY e.id, d.id
        """,
        excluded,
    )
    freq: dict[tuple[str, str], int] = {}
    for lang, key, total in se.execute("SELECT lang, lookup_key, SUM(freq) FROM word_frequencies GROUP BY lang, lookup_key"):
        freq[(lang, key)] = total or 0
    keys = {
        (entry_id): (lang, key)
        for entry_id, lang, key in se.execute("SELECT entry_id, lang, lookup_key FROM dict_entries WHERE lookup_key != ''")
    }

    # A unit is one *meaning*: a definition row, further split at ';' (EMS/synaq/Seto use ';' between
    # different meanings; ',' separates synonymous glosses within one meaning). Sense labels are kept
    # as context only: unlabelled rows (e.g. Mulgi "pää": pea / aru / ots / tipp) are distinct meanings.
    units: dict[str, dict] = {}
    ordinal: dict[str, int] = defaultdict(int)
    for entry_id, source, lang, headword, pos, sense, text, _ in rows:
        if sources and source not in sources:
            continue
        sense_key, kind = classify_sense_label(sense)
        row_no = ordinal[entry_id]
        ordinal[entry_id] += 1
        for clause_no, clause in enumerate(part for part in text.split(";") if part.strip()):
            glosses = [g for g in dict.fromkeys(normalized(x) for x in clause.split(",")) if g]
            if not glosses:
                continue
            unit_id = f"{entry_id}#{sense_key}#{row_no}.{clause_no}"
            units[unit_id] = {
                "entry_id": entry_id, "source_slug": source, "lang": lang, "headword": headword,
                "pos": pos, "sense_key": sense_key, "kind": kind, "glosses": glosses,
                "freq": freq.get(keys.get(entry_id, ("", "")), 0),
            }

    # Derived-dictionary units that merely repeat an original record are tracked as duplicates of it.
    primary_index: dict[tuple[str, str], list[tuple[str, set[str]]]] = defaultdict(list)
    for unit_id, u in units.items():
        if u["source_slug"] not in DERIVED_SOURCES:
            primary_index[(u["lang"], headword_key(u["headword"]))].append((unit_id, set(u["glosses"])))
    duplicate_of: dict[str, str] = {}
    for unit_id, u in units.items():
        if u["source_slug"] in DERIVED_SOURCES:
            for holder_id, holder_glosses in primary_index.get((u["lang"], headword_key(u["headword"])), []):
                if set(u["glosses"]) <= holder_glosses:
                    duplicate_of[unit_id] = holder_id
                    break

    added = 0
    for unit_id, u in units.items():
        cur = conn.execute(
            """INSERT OR IGNORE INTO dict_sense_ledger
               (unit_id, entry_id, source_slug, lang, headword, pos, sense_key, unit_kind, glosses_et, freq,
                harness_version)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (unit_id, u["entry_id"], u["source_slug"], u["lang"], u["headword"], u["pos"], u["sense_key"],
             u["kind"], json.dumps(u["glosses"], ensure_ascii=False), u["freq"], HARNESS_VERSION),
        )
        added += cur.rowcount
        if unit_id in duplicate_of:
            conn.execute(
                "UPDATE dict_sense_ledger SET status='duplicate', note=? WHERE unit_id=? AND status='unmapped'",
                (f"dup_of:{duplicate_of[unit_id]}", unit_id),
            )

    mapped = mark_mapped_units(conn)
    conn.commit()
    counts = dict(conn.execute("SELECT status, COUNT(*) FROM dict_sense_ledger GROUP BY status"))
    conn.close()
    se.close()
    return {"units_seen": len(units), "units_added": added, "newly_mapped": mapped, "by_status": counts}


def mark_mapped_units(conn: sqlite3.Connection) -> int:
    """Link ledger units to existing WordNet senses via sense_evidence (gloss-exact where known)."""
    conn.execute(
        "UPDATE dict_sense_ledger SET status='unmapped' WHERE status='entry_linked_sense_unknown'"
    )
    linked = conn.execute(
        """
        SELECT ev.entry_id, ev.sense_id, ls.synset_id, ls.harness_version,
               COALESCE(ev.matched_gloss, json_extract(ls.dictionary_evidence, '$.dictionary_gloss'))
        FROM sense_evidence ev JOIN lewn_senses ls ON ls.id = ev.sense_id
        WHERE ls.link_status = 'active'
        """
    ).fetchall()
    by_entry: dict[str, list[tuple]] = {}
    for row in linked:
        by_entry.setdefault(row[0], []).append(row[1:])
    changed = 0
    for entry_id, links in by_entry.items():
        units = conn.execute(
            "SELECT unit_id, glosses_et, status FROM dict_sense_ledger WHERE entry_id=? AND unit_kind!='use'", (entry_id,)
        ).fetchall()
        hit_units: set[str] = set()
        for sense_id, synset_id, version, gloss in links:
            norm_gloss = normalized(gloss or "")
            for unit_id, glosses, status in units:
                if not norm_gloss or status not in REFRESHABLE:
                    continue
                unit_glosses = {normalized(g) for g in json.loads(glosses)}
                parts = set(split_glosses(norm_gloss))
                if parts and (parts <= unit_glosses or unit_glosses <= parts):
                    conn.execute(
                        "UPDATE dict_sense_ledger SET status='mapped_pass1', synset_id=?, sense_id=?, "
                        "harness_version=?, updated_at=datetime('now') WHERE unit_id=?",
                        (synset_id, sense_id, version, unit_id),
                    )
                    hit_units.add(unit_id)
                    changed += 1
        if not hit_units and not any(status.startswith('mapped') for _, _, status in units):
            for unit_id, _, status in units:
                if status in REFRESHABLE:
                    conn.execute(
                        "UPDATE dict_sense_ledger SET status='entry_linked_sense_unknown', "
                        "updated_at=datetime('now') WHERE unit_id=?", (unit_id,),
                    )
    return changed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--se-db", type=Path, default=DEFAULT_SE_DB)
    parser.add_argument("--source", action="append", help="limit to these source slugs")
    args = parser.parse_args()
    print(json.dumps(build_ledger(args.db, args.se_db, set(args.source or ())), ensure_ascii=False, indent=2))
