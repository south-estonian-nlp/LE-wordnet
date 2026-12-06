#!/usr/bin/env python3
"""Check exact-gloss candidates against Ekilex and apply the verified links."""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import partial
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import build_opener

from apply_batch import apply_batch
from audit_exact_links import NoRedirect, check_ekilex, exact_gloss_units, get_ekilex_json, index_ekilex_headwords
from build_ledger import DEFAULT_SE_DB
from dictionary_evidence import evidence_options
from embed_estwn import load_env_key
from harness import DETERMINISTIC, HARNESS_VERSION

POS_MAP = {"s": "n", "v": "v", "adj": "a", "adv": "b"}


def retry_delay(error: HTTPError) -> float:
    value = error.headers.get("Retry-After")
    if not value:
        return 0
    try:
        return max(0, int(value))
    except ValueError:
        try:
            return max(0, parsedate_to_datetime(value).timestamp() - time.time())
        except (TypeError, ValueError, OverflowError):
            return 0


def check_candidates(db_path: Path, cache_path: Path, key: str, interval: float,
                     apply_verified: Callable[[], None] | None = None) -> None:
    _, candidates = exact_gloss_units(db_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(cache_path, timeout=30) as cache:
        cache.execute("PRAGMA journal_mode=WAL")
        cache.execute("CREATE TABLE IF NOT EXISTS headwords (lemma TEXT PRIMARY KEY, word_ids TEXT NOT NULL)")
        cache.execute("""CREATE TABLE IF NOT EXISTS checks (
            lemma TEXT PRIMARY KEY, word_ids TEXT NOT NULL, outcome TEXT NOT NULL, checked_at TEXT NOT NULL
        )""")
        cached_words = {word: set(json.loads(ids)) for word, ids in cache.execute(
            "SELECT lemma, word_ids FROM headwords"
        )}
        get_json = partial(get_ekilex_json, build_opener(NoRedirect()), key)
        next_start = 0.0

        def get(path: str):
            nonlocal next_start
            for attempt in range(6):
                time.sleep(max(0, next_start - time.monotonic()))
                next_start = time.monotonic() + interval
                try:
                    return get_json(path)
                except HTTPError as error:
                    if error.code not in (429, 500, 502, 503, 504) or attempt == 5:
                        raise
                    delay = max(2 ** (attempt + 1), retry_delay(error))
                    print(f"Ekilex HTTP {error.code}. Retrying in {delay:.0f}s.", flush=True)
                except (URLError, TimeoutError):
                    if attempt == 5:
                        raise
                    delay = 2 ** (attempt + 1)
                    print(f"Ekilex connection interrupted. Retrying in {delay}s.", flush=True)
                time.sleep(delay)

        new_words = set(candidates) - cached_words.keys()
        if new_words:
            print(f"Fetching the bulk headword list for {len(new_words):,} candidate spellings.", flush=True)
            current = index_ekilex_headwords(get("public_word/eki"), new_words)
            cache.executemany("INSERT OR IGNORE INTO headwords VALUES (?,?)",
                              [(word, json.dumps(sorted(current.get(word, ())))) for word in new_words])
            cache.commit()
            cached_words.update({word: current.get(word, set()) for word in new_words})

        checked = {word for word, word_ids in cache.execute("SELECT lemma, word_ids FROM checks")
                   if set(json.loads(word_ids)) == cached_words.get(word)}
        pending = sorted(candidates.keys() - checked,
                         key=lambda word: (len(cached_words[word]) == 1, -len(candidates[word]), word))
        print(f"{len(pending):,} spellings to classify, including "
              f"{sum(len(cached_words[word]) == 1 for word in pending):,} detail requests.", flush=True)
        counts = Counter()
        for index, word in enumerate(pending, start=1):
            outcome = check_ekilex([word], get, cached_words)[word]
            cache.execute("INSERT OR REPLACE INTO checks VALUES (?,?,?,?)",
                          (word, json.dumps(outcome["word_ids"]), json.dumps(outcome),
                           datetime.now(timezone.utc).isoformat()))
            cache.commit()
            counts[outcome["status"]] += 1
            if index % 100 == 0:
                print(f"Classified {index:,}/{len(pending):,} this run. {dict(counts)}", flush=True)
            if apply_verified and index % 500 == 0:
                apply_verified()
        print(f"Ekilex checks complete. {dict(counts)}", flush=True)
        if apply_verified:
            apply_verified()


def apply_cached(db_path: Path, se_db: Path, cache_path: Path, batches_dir: Path) -> None:
    _, candidates = exact_gloss_units(db_path)
    with sqlite3.connect(cache_path.resolve().as_uri() + "?mode=ro", uri=True) as cache:
        checks = {
            word: (json.loads(outcome), checked_at)
            for word, outcome, checked_at in cache.execute(
                """SELECT c.lemma, c.outcome, c.checked_at FROM checks c JOIN headwords h USING (lemma)
                   WHERE c.word_ids=h.word_ids AND json_extract(c.outcome, '$.status')='one_sense'"""
            )
        }
    with sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        synset_pos = dict(conn.execute("SELECT synset_id, pos FROM estwn_synsets"))
    items = defaultdict(list)
    skipped = Counter()
    with sqlite3.connect(se_db.resolve().as_uri() + "?mode=ro", uri=True) as dictionary:
        wanted = {
            (sense["entry_id"], sense["lang"], sense["source_slug"])
            for word in checks for sense in candidates.get(word, ())
        }
        rowids = {
            (entry_id, lang, source): rowid for rowid, entry_id, lang, source in dictionary.execute(
                "SELECT id, entry_id, lang, source_slug FROM dict_entries WHERE lookup_key!='' ORDER BY id DESC"
            ) if (entry_id, lang, source) in wanted
        }
        for word, units in candidates.items():
            if word not in checks:
                continue
            outcome, checked_at = checks[word]
            proof = {"dataset": "eki", "lemma": word, "word_id": outcome["word_ids"][0],
                     "meaning_id": outcome["meaning_ids"][0], "checked_at": checked_at}
            for sense in units:
                synset_id = sense["synset_id"]
                known_pos = {POS_MAP[p.strip()] for p in (sense["pos"] or "").split(",") if p.strip() in POS_MAP}
                if known_pos and synset_pos[synset_id] not in known_pos:
                    skipped["part_of_speech"] += 1
                    continue
                rowid = rowids.get((sense["entry_id"], sense["lang"], sense["source_slug"]))
                if rowid is None:
                    skipped["dictionary_entry"] += 1
                    continue
                raw_entry, localities = dictionary.execute(
                    "SELECT raw_entry, localities FROM dict_entries WHERE id=?", (rowid,)
                ).fetchone()
                evidence = next(
                    (option for option in evidence_options(dictionary, rowid, sense["lang"], sense["source_slug"],
                                                           raw_entry, localities)
                     if option["dictionary_gloss"] == word), None,
                )
                if evidence is None:
                    skipped["exact_dictionary_evidence"] += 1
                    continue
                items[synset_id].append({
                    **sense, "dictionary_rowid": rowid, "dictionary_example": evidence.get("dictionary_example", ""),
                    "verified_by": "ekilex_exact", "ekilex": proof, "match_type": "eq_synonym",
                    "evidence_note": f"Exact Estonian gloss: {word}. One synset and one Ekilex sense.",
                })
    if not items:
        print(f"No new verified candidates. Skipped during evidence checks: {dict(skipped)}.", flush=True)
        return

    batch_id = datetime.now(timezone.utc).strftime("ekilex_exact_%Y%m%d_%H%M%S_%f")
    batches_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "batch_id": batch_id, "stage": "ekilex_exact", "schema_version": 2, "layer": "dict_core",
        "harness": {"version": HARNESS_VERSION, "model": DETERMINISTIC},
        "items": [{"kind": "estwn_mapped", "synset_id": sid, "estwn_id": sid, "pos": synset_pos[sid], "senses": senses}
                  for sid, senses in sorted(items.items())],
    }
    path = batches_dir / f"{batch_id}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    apply_batch(path, db_path, se_db_path=se_db)
    print(f"Skipped during evidence checks: {dict(skipped)}.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--cache", type=Path, default=Path("output/ekilex_exact_links.sqlite"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--se-db", type=Path, default=DEFAULT_SE_DB)
    parser.add_argument("--batches-dir", type=Path, default=Path("batches"))
    apply_mode = parser.add_mutually_exclusive_group()
    apply_mode.add_argument("--apply", action="store_true", help="Apply verified links as the Ekilex checks run.")
    apply_mode.add_argument("--apply-cached", action="store_true", help="Apply cached passes without making requests.")
    parser.add_argument("--interval", type=float, default=0.35, help="Minimum seconds between requests.")
    args = parser.parse_args()
    if args.apply_cached:
        apply_cached(args.db, args.se_db, args.cache, args.batches_dir)
        return
    if args.interval <= 0:
        parser.error("--interval must be positive.")
    key = load_env_key(args.env_file, "EKILEX_API_KEY")
    if not key:
        parser.error("Set EKILEX_API_KEY in the environment or the selected env file.")
    try:
        apply_verified = partial(apply_cached, args.db, args.se_db, args.cache, args.batches_dir) if args.apply else None
        check_candidates(args.db, args.cache, key, args.interval, apply_verified)
    except HTTPError as error:
        raise SystemExit(f"Ekilex returned HTTP {error.code}. Cached checks can be resumed.") from None
    except (URLError, TimeoutError):
        raise SystemExit("Could not connect to Ekilex. Cached checks can be resumed.") from None


if __name__ == "__main__":
    main()
