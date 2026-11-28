#!/usr/bin/env python3
"""Count exact-gloss candidates and optionally check named Estonian lemmas in Ekilex."""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Callable
from functools import partial
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, Request, build_opener

from build_ledger import headword_key
from dictionary_evidence import normalized
from embed_estwn import load_env_key


def exact_gloss_units(db_path: Path) -> tuple[dict[str, set[str]], dict[str, list[dict]]]:
    with sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        synsets = defaultdict(set)
        for lemma, synset_id in conn.execute("SELECT lemma, synset_id FROM estwn_lemmas"):
            synsets[normalized(lemma)].add(synset_id)
        units = conn.execute(
            """SELECT entry_id, lang, headword, glosses_et, status, unit_id, source_slug, pos FROM dict_sense_ledger
               WHERE unit_kind = 'sense' AND status != 'duplicate'"""
        ).fetchall()

    senses_per_entry = Counter(entry_id for entry_id, *_ in units)
    senses_per_headword = Counter((lang, headword_key(headword)) for _, lang, headword, *_ in units)
    candidates = defaultdict(list)
    for entry_id, lang, headword, glosses, status, unit_id, source, pos in units:
        if (status != "unmapped" or senses_per_entry[entry_id] != 1
                or senses_per_headword[lang, headword_key(headword)] != 1):
            continue
        glosses = json.loads(glosses)
        if len(glosses) == 1:
            lemma = normalized(glosses[0])
            if len(synsets.get(lemma, ())) == 1:
                candidates[lemma].append({
                    "entry_id": entry_id, "lang": lang, "lemma": headword, "unit_id": unit_id,
                    "source_slug": source, "pos": pos, "dictionary_gloss": lemma,
                    "synset_id": next(iter(synsets[lemma])),
                })
    return synsets, candidates


def exact_gloss_candidates(db_path: Path) -> tuple[dict[str, set[str]], Counter[str]]:
    synsets, units = exact_gloss_units(db_path)
    return synsets, Counter({lemma: len(candidates) for lemma, candidates in units.items()})


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def get_ekilex_json(opener, key: str, path: str):
    request = Request(f"https://ekilex.ee/api/{path}", headers={
        "Accept": "application/json",
        "ekilex-api-key": key,
    })
    timeout = 120 if path == "public_word/eki" else 20
    with opener.open(request, timeout=timeout) as response:
        return json.load(response)


def index_ekilex_headwords(rows: list[dict], words: set[str]) -> dict[str, set[int]]:
    """Index every distinct Estonian word ID for the requested exact spellings."""
    headwords = defaultdict(set)
    for row in rows:
        if row["lang"] == "est":
            word = normalized(row["value"])
            if word in words:
                headwords[word].add(row["wordId"])
    return headwords


def check_ekilex(words: list[str], get: Callable,
                 headwords: dict[str, set[int]] | None = None) -> dict:
    checks = {}
    for word in words:
        if headwords is None:
            word_ids = sorted(set(get(f"word/ids/{quote(word, safe='')}/eki/est")))
        else:
            word_ids = sorted(headwords.get(word, ()))
        result = {"word_ids": word_ids}
        if not word_ids:
            result["status"] = "missing"
        elif len(word_ids) > 1:
            result["status"] = "multiple_headword_ids"
        else:
            details = get(f"word/details/{word_ids[0]}/eki")
            entry = details["word"]
            if entry["lang"] != "est" or normalized(entry["wordValue"]) != word:
                result["status"] = "headword_mismatch"
            else:
                meaning_ids = sorted({row["meaningId"] for row in details["lexemes"]
                                      if row["datasetCode"] == "eki" and row["meaningId"] is not None})
                result["meaning_ids"] = meaning_ids
                result["status"] = {0: "missing", 1: "one_sense"}.get(len(meaning_ids), "multiple_senses")
        checks[word] = result
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--word", action="append", default=[], help="Check this lemma in Ekilex. Repeat to check several.")
    parser.add_argument("--bulk-headwords", action="store_true",
                        help="Fetch the EKI headword list once. Count candidate headwords and use it for --word checks.")
    args = parser.parse_args()

    synsets, candidates = exact_gloss_candidates(args.db)
    summary = {
        "estwn_lemmas": len(synsets),
        "estwn_lemmas_with_one_synset": sum(len(ids) == 1 for ids in synsets.values()),
        "exact_gloss_candidate_senses": candidates.total(),
        "exact_gloss_candidate_lemmas": len(candidates),
    }
    if args.word or args.bulk_headwords:
        key = load_env_key(args.env_file, "EKILEX_API_KEY")
        if not key:
            parser.error("Set EKILEX_API_KEY in the environment or the selected env file.")
        words = list(dict.fromkeys(normalized(word) for word in args.word))
        get = partial(get_ekilex_json, build_opener(NoRedirect()), key)
        try:
            headwords = None
            if args.bulk_headwords:
                headwords = index_ekilex_headwords(get("public_word/eki"), set(candidates) | set(words))
                counts = Counter(min(2, len(headwords.get(word, ()))) for word in candidates)
                summary["bulk_headword_candidates"] = {
                    "missing": counts[0],
                    "one_headword_id": counts[1],
                    "multiple_headword_ids": counts[2],
                    "detail_requests_for_single_headwords": counts[1],
                }
            checks = check_ekilex(words, get, headwords)
        except HTTPError as exc:
            raise SystemExit(f"Ekilex returned HTTP {exc.code}.") from None
        except (URLError, TimeoutError):
            raise SystemExit("Could not connect to Ekilex.") from None
        if words:
            summary["ekilex_checks"] = {
                word: {"estwn_synsets": sorted(synsets.get(word, ())),
                       "exact_gloss_candidate_senses": candidates[word], **checks[word]}
                for word in words
            }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
