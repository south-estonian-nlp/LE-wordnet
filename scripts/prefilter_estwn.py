#!/usr/bin/env python3
"""Pre-filter EstWN synsets before running `agy` to skip synsets with zero
chance of matching South Estonian dictionaries.

Modes:
1. `--se-db /path/to/south_estonian.db` (or `--vocab-file words.txt`):
   Extracts all Estonian words from South Estonian dictionary definitions and
   marks EstWN synsets with ZERO overlapping Estonian lemmas as `gap_prefiltered`.
2. `--heuristic-only`:
   Marks obvious non-lexical EstWN entries (pure numbers, ordinals like `100.`,
   symbols) as `gap_prefiltered` without needing `south_estonian.db`.

Reversible: run `--reset` to set `gap_prefiltered` back to `pending`.
"""

import argparse
import re
import sqlite3
from pathlib import Path

from dictionary_evidence import USAGE_SOURCES, WIKI_DICT_SOURCE

WORD_RE = re.compile(r"[a-zA-ZõäöüÕÄÖÜšžŠŽ]+")


def extract_et_vocab_from_se_db(se_db_path: Path) -> set[str]:
    conn = sqlite3.connect(f"file:{se_db_path}?mode=ro", uri=True)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    vocab: set[str] = set()
    if "dict_definitions" in tables:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(dict_definitions)").fetchall()]
        text_col = next((c for c in ("definition_text", "definition", "text", "gloss") if c in cols), None)
        lang_col = next((c for c in ("target_lang", "lang") if c in cols), None)
        if text_col:
            sql = f"SELECT {text_col} FROM dict_definitions"
            if lang_col:
                sql += f" WHERE {lang_col} = 'et'"
            for (txt,) in conn.execute(sql):
                if txt:
                    for w in WORD_RE.findall(txt.lower()):
                        if len(w) >= 2:
                            vocab.add(w)
    conn.close()
    return vocab


def extract_en_glosses_from_se_db(se_db_path: Path) -> set[str]:
    """Extract normalized English dictionary glosses (exact norm_def) for ILI-based matching."""
    conn = sqlite3.connect(f"file:{se_db_path}?mode=ro", uri=True)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    glosses: set[str] = set()
    if "dict_definitions" in tables and "dict_entries" in tables:
        def_cols = {r[1] for r in conn.execute("PRAGMA table_info(dict_definitions)").fetchall()}
        ent_cols = {r[1] for r in conn.execute("PRAGMA table_info(dict_entries)").fetchall()}
        if {"definition_text", "target_lang", "entry_rowid"} <= def_cols and {"id", "source_slug"} <= ent_cols:
            excluded = sorted(USAGE_SOURCES | {WIKI_DICT_SOURCE})
            placeholders = ",".join("?" for _ in excluded)
            lookup_clause = " AND e.lookup_key != ''" if "lookup_key" in ent_cols else ""
            text_expr = "d.norm_def" if "norm_def" in def_cols else "LOWER(TRIM(d.definition_text))"
            sql = (
                f"SELECT DISTINCT {text_expr} FROM dict_definitions d "
                f"JOIN dict_entries e ON e.id = d.entry_rowid "
                f"WHERE d.target_lang = 'en'{lookup_clause} AND e.source_slug NOT IN ({placeholders})"
            )
            for (txt,) in conn.execute(sql, excluded):
                if txt and txt.strip():
                    glosses.add(txt.strip().lower())
    conn.close()
    return glosses


def prefilter_heuristic(conn: sqlite3.Connection) -> int:
    # Mark pending synsets whose ONLY lemmas are numbers/ordinals/symbols (no letters)
    rows = conn.execute(
        """
        SELECT s.synset_id, GROUP_CONCAT(l.lemma, ' ')
        FROM estwn_synsets s
        JOIN estwn_lemmas l ON l.synset_id = s.synset_id
        WHERE s.status = 'pending'
        GROUP BY s.synset_id
        """
    ).fetchall()
    to_skip = []
    for sid, lemmas_str in rows:
        if not WORD_RE.search(lemmas_str or ""):
            to_skip.append((sid,))
    if to_skip:
        conn.executemany(
            "UPDATE estwn_synsets SET status = 'gap_prefiltered', updated_at = datetime('now') WHERE synset_id = ?",
            to_skip,
        )
        conn.commit()
    return len(to_skip)


def _load_ili_en_map(conn: sqlite3.Connection) -> dict[str, list[str]]:
    has_ili_en = (
        conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ili_en'").fetchone() is not None
    )
    if not has_ili_en:
        return {}
    ili_to_en: dict[str, list[str]] = {}
    for ili, en_lemmas in conn.execute("SELECT ili, en_lemmas FROM ili_en WHERE en_lemmas != ''"):
        ili_to_en[ili] = [w.strip().lower() for w in en_lemmas.split(",") if w.strip()]
    return ili_to_en


def prefilter_by_vocab(
    conn: sqlite3.Connection, vocab: set[str], en_glosses: set[str] | None = None
) -> int:
    rows = conn.execute(
        """
        SELECT s.synset_id, s.ili, GROUP_CONCAT(LOWER(l.lemma), '||')
        FROM estwn_synsets s
        JOIN estwn_lemmas l ON l.synset_id = s.synset_id
        WHERE s.status = 'pending'
        GROUP BY s.synset_id
        """
    ).fetchall()
    ili_to_en = _load_ili_en_map(conn) if en_glosses else {}
    to_skip = []
    for sid, ili, lemmas_blob in rows:
        lemmas = (lemmas_blob or "").split("||")
        has_overlap = False
        for lem in lemmas:
            tokens = WORD_RE.findall(lem)
            if tokens and all(t in vocab for t in tokens):
                has_overlap = True
                break
        if not has_overlap and en_glosses and ili and ili in ili_to_en:
            if any(en_lem in en_glosses for en_lem in ili_to_en[ili]):
                has_overlap = True
        if not has_overlap:
            to_skip.append((sid,))
    if to_skip:
        conn.executemany(
            "UPDATE estwn_synsets SET status = 'gap_prefiltered', updated_at = datetime('now') WHERE synset_id = ?",
            to_skip,
        )
        conn.commit()
    return len(to_skip)


def unfilter_se_db_matches(conn: sqlite3.Connection, se_db_path: Path) -> dict[str, int]:
    """Promote gap_prefiltered EstWN synsets that now match updated south_estonian.db ET vocab or EN glosses."""
    vocab = extract_et_vocab_from_se_db(se_db_path) | extract_et_vocab_from_vrowiki(conn)
    en_glosses = extract_en_glosses_from_se_db(se_db_path)
    ili_to_en = _load_ili_en_map(conn) if en_glosses else {}

    rows = conn.execute(
        """
        SELECT s.synset_id, s.ili, GROUP_CONCAT(LOWER(l.lemma), '||')
        FROM estwn_synsets s
        JOIN estwn_lemmas l ON l.synset_id = s.synset_id
        WHERE s.status = 'gap_prefiltered'
        GROUP BY s.synset_id
        """
    ).fetchall()

    to_promote: list[tuple[str]] = []
    et_count = 0
    en_count = 0
    for sid, ili, lemmas_blob in rows:
        lemmas = (lemmas_blob or "").split("||")
        et_match = False
        for lem in lemmas:
            tokens = WORD_RE.findall(lem)
            if tokens and all(t in vocab for t in tokens):
                et_match = True
                break
        en_match = False
        if not et_match and en_glosses and ili and ili in ili_to_en:
            en_match = any(en_lem in en_glosses for en_lem in ili_to_en[ili])
        if et_match or en_match:
            to_promote.append((sid,))
            if et_match:
                et_count += 1
            else:
                en_count += 1

    if to_promote:
        conn.executemany(
            "UPDATE estwn_synsets SET status = 'pending', updated_at = datetime('now') WHERE synset_id = ?",
            to_promote,
        )
        conn.commit()
    return {"et_vocab": et_count, "en_gloss": en_count, "total": len(to_promote)}


def reset_prefilter(conn: sqlite3.Connection) -> int:
    cur = conn.execute(
        "UPDATE estwn_synsets SET status = 'pending', updated_at = datetime('now') WHERE status = 'gap_prefiltered'"
    )
    conn.commit()
    return cur.rowcount


def extract_et_vocab_from_vrowiki(conn: sqlite3.Connection) -> set[str]:
    has_table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='vrowiki_articles'"
    ).fetchone()
    if not has_table:
        return set()
    vocab: set[str] = set()
    for (et_norm,) in conn.execute("SELECT et_norm FROM vrowiki_articles WHERE is_disambig = 0 AND et_norm != ''"):
        for w in WORD_RE.findall(et_norm.lower()):
            if len(w) >= 2:
                vocab.add(w)
    return vocab


def unfilter_wiki_matches(conn: sqlite3.Connection, include_gaps: bool = False) -> dict[str, int]:
    """Promote gap_prefiltered (and optionally gap/needs_review) EstWN synsets that match
    a Võro Wikipedia et/en sitelink back to `pending` so `run_batches.py` processes them.
    """
    has_wiki = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='vrowiki_articles'"
    ).fetchone()
    if not has_wiki:
        return {"gap_prefiltered": 0, "gap": 0, "needs_review": 0}

    et_titles = {
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT et_norm FROM vrowiki_articles WHERE is_disambig = 0 AND et_norm != ''"
        )
    }
    en_titles = {
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT en_norm FROM vrowiki_articles WHERE is_disambig = 0 AND en_norm != ''"
        )
    }
    has_ili_en = (
        conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ili_en'").fetchone() is not None
    )
    target_statuses = ("gap_prefiltered", "gap", "needs_review") if include_gaps else ("gap_prefiltered",)
    placeholders = ",".join("?" for _ in target_statuses)
    sql = f"""
        SELECT s.synset_id, s.status, s.ili, GROUP_CONCAT(LOWER(l.lemma), '||')
        FROM estwn_synsets s
        JOIN estwn_lemmas l ON l.synset_id = s.synset_id
        WHERE s.status IN ({placeholders})
        GROUP BY s.synset_id
    """
    ili_to_en: dict[str, list[str]] = {}
    if has_ili_en and en_titles:
        for ili, en_lemmas in conn.execute("SELECT ili, en_lemmas FROM ili_en WHERE en_lemmas != ''"):
            ili_to_en[ili] = [w.strip().lower() for w in en_lemmas.split(",") if w.strip()]

    to_promote: list[tuple[str, str]] = []
    for sid, status, ili, lemmas_blob in conn.execute(sql, target_statuses).fetchall():
        lemmas = [w.strip() for w in (lemmas_blob or "").split("||") if w.strip()]
        matched = any(lem in et_titles for lem in lemmas)
        if not matched and ili and ili in ili_to_en:
            matched = any(en_lem in en_titles for en_lem in ili_to_en[ili])
        if matched:
            to_promote.append((sid, status))

    counts = {"gap_prefiltered": 0, "gap": 0, "needs_review": 0}
    if to_promote:
        conn.executemany(
            "UPDATE estwn_synsets SET status = 'pending', updated_at = datetime('now') WHERE synset_id = ?",
            [(sid,) for sid, _ in to_promote],
        )
        conn.commit()
        for _, status in to_promote:
            counts[status] = counts.get(status, 0) + 1
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--se-db", type=Path, default=None, help="Path to south_estonian.db")
    parser.add_argument("--vocab-file", type=Path, default=None, help="Text file of Estonian gloss words")
    parser.add_argument("--heuristic-only", action="store_true")
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--unfilter-wiki", action="store_true", help="Promote wiki-matched gap_prefiltered synsets to pending")
    parser.add_argument("--unfilter-se-db", action="store_true", help="Promote gap_prefiltered synsets matching updated --se-db (ET vocab + EN glosses)")
    parser.add_argument("--include-gaps", action="store_true", help="With --unfilter-wiki, also promote wiki-matched gap/needs_review")
    args = parser.parse_args()

    conn = sqlite3.connect(args.db)
    if args.reset:
        n = reset_prefilter(conn)
        print(f"Reset {n:,} gap_prefiltered synsets back to pending.")
    elif args.unfilter_wiki:
        counts = unfilter_wiki_matches(conn, include_gaps=args.include_gaps)
        print(f"Promoted wiki-matched synsets back to pending: {counts}")
    elif args.unfilter_se_db:
        if not args.se_db:
            parser.error("--unfilter-se-db requires --se-db")
        counts = unfilter_se_db_matches(conn, args.se_db)
        print(f"Promoted south_estonian.db-matched gap_prefiltered synsets back to pending: {counts}")
    elif args.se_db or args.vocab_file:
        en_glosses: set[str] | None = None
        if args.se_db:
            vocab = extract_et_vocab_from_se_db(args.se_db)
            en_glosses = extract_en_glosses_from_se_db(args.se_db)
        else:
            vocab = set(WORD_RE.findall(args.vocab_file.read_text(encoding="utf-8").lower()))
        wiki_vocab = extract_et_vocab_from_vrowiki(conn)
        if wiki_vocab:
            vocab |= wiki_vocab
            print(f"Included {len(wiki_vocab):,} Võro Wikipedia Estonian title words.")
        print(f"Loaded {len(vocab):,} Estonian gloss words" + (f" and {len(en_glosses):,} English glosses." if en_glosses else "."))
        n = prefilter_by_vocab(conn, vocab, en_glosses=en_glosses)
        print(f"Marked {n:,} zero-overlap EstWN synsets as gap_prefiltered.")
    else:
        n = prefilter_heuristic(conn)
        print(f"Heuristic pre-filter marked {n:,} non-lexical synsets as gap_prefiltered.")
    conn.close()
