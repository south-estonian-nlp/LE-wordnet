#!/usr/bin/env python3
"""Index Open English WordNet (Princeton WN / OEWN) by ILI into lewn.db (`ili_en` table)."""

import argparse
import gzip
import sqlite3
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path


def index_oewn(xml_gz_path: Path, db_path: Path) -> None:
    t0 = time.time()
    conn = sqlite3.connect(db_path)
    conn.execute("DROP TABLE IF EXISTS ili_en")
    conn.execute("DROP TABLE IF EXISTS ili_en_lemmas")
    conn.execute("DROP TABLE IF EXISTS ili_en_fts")
    conn.execute(
        """
        CREATE TABLE ili_en (
            ili TEXT PRIMARY KEY,
            pos TEXT NOT NULL DEFAULT '',
            en_lemmas TEXT NOT NULL,
            en_definition TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE ili_en_lemmas (
            ili TEXT NOT NULL,
            lemma_lower TEXT NOT NULL,
            pos TEXT NOT NULL DEFAULT ''
        )
        """
    )
    conn.execute("CREATE INDEX idx_ili_en_lemmas_lookup ON ili_en_lemmas(lemma_lower, pos)")
    conn.execute(
        """
        CREATE VIRTUAL TABLE ili_en_fts USING fts5(
            ili UNINDEXED,
            pos UNINDEXED,
            en_lemmas,
            en_definition,
            tokenize='unicode61'
        )
        """
    )

    lemmas_by_synset: dict[str, list[str]] = defaultdict(list)
    synset_rows: list[tuple[str, str, str, str]] = []  # (synset_id, ili, pos, defn)

    print(f"Streaming {xml_gz_path}...")
    with gzip.open(xml_gz_path, "rb") as f:
        for _, elem in ET.iterparse(f, events=("end",)):
            tag = elem.tag
            if tag == "LexicalEntry":
                lemma_el = elem.find("Lemma")
                if lemma_el is not None:
                    w = lemma_el.attrib.get("writtenForm", "")
                    if w:
                        for sense_el in elem.findall("Sense"):
                            sid = sense_el.attrib.get("synset", "")
                            if sid:
                                lemmas_by_synset[sid].append(w)
                elem.clear()
            elif tag == "Synset":
                sid = elem.attrib.get("id", "")
                ili = elem.attrib.get("ili", "")
                if sid and ili:
                    pos = elem.attrib.get("partOfSpeech", "") or (sid.rsplit("-", 1)[-1] if "-" in sid else "")
                    def_el = elem.find("Definition")
                    defn = (def_el.text or "").strip() if def_el is not None else ""
                    synset_rows.append((sid, ili, pos, defn))
                elem.clear()

    seen_ilis: set[str] = set()
    batch = []
    lemma_batch = []
    for sid, ili, pos, defn in synset_rows:
        if ili in seen_ilis:
            continue
        raw_lemmas = list(dict.fromkeys(lemmas_by_synset.get(sid, [])))
        lemmas = ", ".join(raw_lemmas)
        if lemmas or defn:
            seen_ilis.add(ili)
            batch.append((ili, pos, lemmas, defn))
            for lem in raw_lemmas:
                lemma_batch.append((ili, lem.strip().lower(), pos))

    conn.executemany("INSERT OR IGNORE INTO ili_en (ili, pos, en_lemmas, en_definition) VALUES (?, ?, ?, ?)", batch)
    conn.executemany("INSERT INTO ili_en_lemmas (ili, lemma_lower, pos) VALUES (?, ?, ?)", lemma_batch)
    conn.executemany("INSERT INTO ili_en_fts (ili, pos, en_lemmas, en_definition) VALUES (?, ?, ?, ?)", batch)

    has_pwn = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='pwn_synsets'"
    ).fetchone()
    if has_pwn:
        fallback_rows = conn.execute(
            """
            SELECT ili, pos, lemmas, definition FROM pwn_synsets
            WHERE ili != '' AND (lemmas != '' OR definition != '')
            """
        ).fetchall()
        fb_batch = []
        fb_lemmas = []
        for ili, pos, lemmas, defn in fallback_rows:
            if ili in seen_ilis:
                continue
            seen_ilis.add(ili)
            fb_batch.append((ili, pos, lemmas, defn))
            for lem in (lemmas or "").split(","):
                clean = lem.strip().lower()
                if clean:
                    fb_lemmas.append((ili, clean, pos))
        if fb_batch:
            conn.executemany("INSERT OR IGNORE INTO ili_en (ili, pos, en_lemmas, en_definition) VALUES (?, ?, ?, ?)", fb_batch)
            conn.executemany("INSERT INTO ili_en_lemmas (ili, lemma_lower, pos) VALUES (?, ?, ?)", fb_lemmas)
            conn.executemany("INSERT INTO ili_en_fts (ili, pos, en_lemmas, en_definition) VALUES (?, ?, ?, ?)", fb_batch)
    conn.commit()
    total = conn.execute("SELECT COUNT(*) FROM ili_en").fetchone()[0]
    matched_estwn = conn.execute(
        "SELECT COUNT(*) FROM estwn_synsets s JOIN ili_en e ON e.ili = s.ili WHERE s.ili != ''"
    ).fetchone()[0]
    conn.close()
    print(f"Indexed {total:,} OEWN ILI entries in {time.time() - t0:.1f}s ({matched_estwn:,} EstWN synsets linked).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--xml-gz", type=Path, default=Path("data/english-wordnet-2025.xml.gz"))
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    args = parser.parse_args()
    index_oewn(args.xml_gz, args.db)
