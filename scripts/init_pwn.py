#!/usr/bin/env python3
"""Parse Open English WordNet (WN-LMF .xml.gz) into lewn.db for ILI-linked EstWN synsets.

Creates:
  - pwn_synsets (ili PRIMARY KEY, pwn_synset_id, pos, lemmas, definition)
  - pwn_lemmas (ili, lemma, pos)
  - pwn_fts (FTS5 over lemmas, definition)
"""

import argparse
import gzip
import sqlite3
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

PWN_SCHEMA = """
CREATE TABLE IF NOT EXISTS pwn_synsets (
    ili TEXT PRIMARY KEY,
    pwn_synset_id TEXT NOT NULL,
    pos TEXT NOT NULL,
    lemmas TEXT DEFAULT '',
    definition TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS pwn_lemmas (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ili TEXT NOT NULL,
    lemma TEXT NOT NULL,
    pos TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pwn_lemmas_ili ON pwn_lemmas(ili);
CREATE INDEX IF NOT EXISTS idx_pwn_lemmas_lemma ON pwn_lemmas(LOWER(lemma));

CREATE VIRTUAL TABLE IF NOT EXISTS pwn_fts USING fts5(
    ili UNINDEXED,
    pos UNINDEXED,
    lemmas,
    definition,
    tokenize='unicode61'
);
"""


def init_pwn(xml_gz_path: Path, db_path: Path, force: bool = False) -> None:
    t0 = time.time()
    conn = sqlite3.connect(db_path)
    conn.executescript(PWN_SCHEMA)

    existing = conn.execute("SELECT COUNT(*) FROM pwn_synsets").fetchone()[0]
    if existing > 0 and not force:
        print(f"pwn_synsets already has {existing:,} rows. Use --force to rebuild.")
        conn.close()
        return

    if force:
        conn.execute("DELETE FROM pwn_synsets")
        conn.execute("DELETE FROM pwn_lemmas")
        conn.execute("DELETE FROM pwn_fts")
        conn.commit()

    target_ilis = {
        r[0]
        for r in conn.execute("SELECT DISTINCT ili FROM estwn_synsets WHERE ili IS NOT NULL AND ili != ''").fetchall()
    }
    print(f"Target EstWN ILIs to match: {len(target_ilis):,}")

    lemmas_by_pwn_synset: dict[str, list[str]] = defaultdict(list)
    synsets_by_ili: dict[str, tuple[str, str, str]] = {}

    print(f"Streaming {xml_gz_path}...")
    with gzip.open(xml_gz_path, "rb") as f:
        for _, elem in ET.iterparse(f, events=("end",)):
            tag = elem.tag
            if tag == "LexicalEntry":
                lemma_el = elem.find("Lemma")
                if lemma_el is not None:
                    written_form = (lemma_el.attrib.get("writtenForm") or "").strip()
                    if written_form:
                        for sense_el in elem.findall("Sense"):
                            sid = sense_el.attrib.get("synset", "")
                            if sid:
                                lemmas_by_pwn_synset[sid].append(written_form)
                elem.clear()
            elif tag == "Synset":
                ili = (elem.attrib.get("ili") or "").strip()
                if ili and ili in target_ilis and ili not in synsets_by_ili:
                    pwn_id = elem.attrib.get("id", "")
                    pos = elem.attrib.get("partOfSpeech", "") or (pwn_id.rsplit("-", 1)[-1] if "-" in pwn_id else "n")
                    def_el = elem.find("Definition")
                    defn = (def_el.text or "").strip() if def_el is not None else ""
                    synsets_by_ili[ili] = (pwn_id, pos, defn)
                elem.clear()

    synset_rows = []
    lemma_rows = []
    fts_rows = []

    for ili, (pwn_id, pos, defn) in sorted(synsets_by_ili.items()):
        seen = set()
        unique_lemmas = []
        for lem in lemmas_by_pwn_synset.get(pwn_id, []):
            if lem not in seen:
                seen.add(lem)
                unique_lemmas.append(lem)
                lemma_rows.append((ili, lem, pos))
        lemma_str = ", ".join(unique_lemmas)
        synset_rows.append((ili, pwn_id, pos, lemma_str, defn))
        fts_rows.append((ili, pos, lemma_str, defn))

    conn.executemany(
        "INSERT INTO pwn_synsets (ili, pwn_synset_id, pos, lemmas, definition) VALUES (?, ?, ?, ?, ?)",
        synset_rows,
    )
    conn.executemany(
        "INSERT INTO pwn_lemmas (ili, lemma, pos) VALUES (?, ?, ?)",
        lemma_rows,
    )
    conn.executemany(
        "INSERT INTO pwn_fts (ili, pos, lemmas, definition) VALUES (?, ?, ?, ?)",
        fts_rows,
    )
    conn.commit()
    conn.close()

    elapsed = time.time() - t0
    print(
        f"Inserted {len(synset_rows):,} pwn_synsets ({len(lemma_rows):,} lemmas) "
        f"out of {len(target_ilis):,} EstWN ILIs in {elapsed:.1f}s."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--xml", type=Path, default=Path("oewn-2024/english-wordnet-2024.xml.gz"))
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    init_pwn(args.xml, args.db, force=args.force)
