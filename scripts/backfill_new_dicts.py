#!/usr/bin/env python3
"""Targeted backfill for synsets processed before new/English-glossed dictionaries were added.

Two modes (can be run together or separately):
1. `--promote-gaps`: Promotes `gap` and `needs_review` synsets that now have candidates in
   new ET dictionaries or English-glossed sources back to `pending` so `run_batches.py`
   processes them normally.
2. `--backfill-mapped`: Finds already-`mapped` synsets missing a variety (e.g. `seto`, `vro`,
   `lutsi`) where new ET or English-glossed sources now provide candidates, judges ONLY those
   new-variety candidates via `agy`, and applies verified additions via `apply_batch.py`
   (strictly additive — existing senses are never modified or downgraded).
"""

import argparse
import json
import re
import sqlite3
import subprocess
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from apply_batch import apply_batch
from dictionary_evidence import WIKI_DICT_SOURCE, verified_evidence
from fix_ili import IliSimilarityScorer
from run_batches import (
    AGY_BIN,
    AGY_MODEL,
    DEFAULT_SE_DB,
    ILI_HIDE_THRESHOLD,
    _serialize_batch_items,
    find_potential_matches,
)

NEW_ET_SOURCES = {
    "voru_dialect_dictionary_2011_vro",
    "voru_dialect_dictionary_2011_seto",
    "eki_setoeri_dictionary",
}
EN_ONLY_SOURCES = {
    "lutsimaa_legacy_wordlist",
    "puutri_opera",
    "puutri_wcmd_mnu",
    "puutri_wcmd_lng",
    "ids_vro",
    "ivps",
    "lutsi_org_paradigms",
}
NEW_OR_EN_SOURCES = NEW_ET_SOURCES | EN_ONLY_SOURCES
NEW_ET_CUTOFF_UTC = "2026-11-24 19:44:00"

BACKFILL_SCHEMA = json.dumps({
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "estwn_id": {"type": "string"},
                    "pos": {"type": "string"},
                    "senses": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "lang": {"type": "string"},
                                "lemma": {"type": "string"},
                                "raw_headword": {"type": "string"},
                                "source_slug": {"type": "string"},
                                "entry_id": {"type": "string"},
                                "dictionary_gloss": {"type": "string"},
                                "dictionary_example": {"type": "string"},
                                "match_type": {"type": "string", "enum": ["eq_synonym", "eq_near_synonym"]},
                                "confidence": {"type": "number"},
                                "evidence_note": {"type": "string"},
                            },
                            "required": [
                                "lang",
                                "lemma",
                                "source_slug",
                                "entry_id",
                                "dictionary_gloss",
                                "match_type",
                                "confidence",
                            ],
                        },
                    },
                },
                "required": ["estwn_id", "pos", "senses"],
            },
        }
    },
    "required": ["items"],
})


def _norm_key(word: str) -> str:
    """Fold phonetic transcription marks (palatalization, glottal stop, raised vowels)
    so we don't treat pure orthographic variants like 'näĺg' vs 'nälg' as new synonyms."""
    s = unicodedata.normalize("NFD", (word or "").lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace("ʔ", "q").replace("’", "").replace("'", "").replace("ʹ", "").replace("`", "")
    s = re.sub(r"[()\[\]\s\-·•.,]+", "", s)
    return s


def _collect_targets(
    db_path: Path,
    se_db_path: Path,
    embed_dir: Path,
    cutoff_utc: str = NEW_ET_CUTOFF_UTC,
    include_synonyms: bool = False,
) -> tuple[list[tuple[str, str]], list[dict]]:
    conn = sqlite3.connect(db_path)
    se_conn = sqlite3.connect(f"file:{se_db_path}?mode=ro", uri=True)
    scorer = IliSimilarityScorer(embed_dir)

    has_ili_en = (
        conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ili_en'").fetchone() is not None
    )
    ili_en = (
        {ili: (lemmas, defn) for ili, lemmas, defn in conn.execute("SELECT ili, en_lemmas, en_definition FROM ili_en")}
        if has_ili_en
        else {}
    )
    existing_langs: dict[str, set[str]] = {}
    existing_lemmas: dict[str, dict[str, list[str]]] = {}
    existing_keys: dict[str, dict[str, set[str]]] = {}
    existing_entries: dict[str, set[str]] = {}
    for sid, lang, lemma, eid in conn.execute("SELECT synset_id, lang, lemma, entry_id FROM lewn_senses"):
        existing_langs.setdefault(sid, set()).add(lang)
        existing_lemmas.setdefault(sid, {}).setdefault(lang, []).append(lemma)
        existing_keys.setdefault(sid, {}).setdefault(lang, set()).add(_norm_key(lemma))
        if eid:
            existing_entries.setdefault(sid, set()).add(eid)

    # Pre-index glosses from NEW_OR_EN_SOURCES in memory so we skip synsets with zero
    # possible matches instead of running thousands of SQL LIKE scans on all 310k definitions.
    src_placeholders = ",".join("?" for _ in NEW_OR_EN_SOURCES)
    new_et_clauses: set[str] = set()
    new_en_defs: set[str] = set()
    for tlang, nd in se_conn.execute(
        f"""
        SELECT d.target_lang, d.norm_def
        FROM dict_definitions d
        JOIN dict_entries e ON e.id = d.entry_rowid
        WHERE e.lookup_key != '' AND d.target_lang IN ('et', 'en')
          AND e.source_slug IN ({src_placeholders})
        """,
        tuple(sorted(NEW_OR_EN_SOURCES)),
    ):
        if not nd:
            continue
        if tlang == "et":
            for clause in re.split(r"[,;]", nd):
                c = clause.strip()
                if c:
                    new_et_clauses.add(c)
        else:
            new_en_defs.add(nd.strip().lower())

    gap_review_targets: list[tuple[str, str]] = []
    mapped_targets: list[dict] = []

    rows = conn.execute(
        """
        SELECT s.synset_id, s.status, s.pos, s.ili, s.definition, s.updated_at, GROUP_CONCAT(l.lemma, ', ')
        FROM estwn_synsets s
        JOIN estwn_lemmas l ON l.synset_id = s.synset_id
        WHERE s.status IN ('mapped', 'gap', 'needs_review') AND s.definition != ''
        GROUP BY s.synset_id
        ORDER BY s.synset_id
        """
    ).fetchall()

    for sid, status, pos, ili, defn, updated_at, lemmas in rows:
        en_lemmas = ""
        en_defn = ""
        if ili and ili in ili_en:
            sim = scorer.similarity(sid, ili)
            if sim is None or sim >= ILI_HIDE_THRESHOLD:
                en_lemmas, en_defn = ili_en[ili]

        et_list = [w.strip().lower() for w in (lemmas or "").split(",") if w.strip()]
        en_list = [w.strip().lower() for w in (en_lemmas or "").split(",") if w.strip()]
        if not (any(w in new_et_clauses for w in et_list) or any(w in new_en_defs for w in en_list)):
            continue

        matches = find_potential_matches(
            se_conn,
            lemmas,
            en_lemmas_str=en_lemmas,
            exclude_sources={WIKI_DICT_SOURCE},
        )
        new_matches = [m for m in matches if m["source_slug"] in NEW_OR_EN_SOURCES]
        if not new_matches:
            continue

        if status in ("gap", "needs_review"):
            has_en = any(m["source_slug"] in EN_ONLY_SOURCES for m in new_matches)
            if (updated_at or "") < cutoff_utc or has_en:
                gap_review_targets.append((sid, status))
        elif status == "mapped":
            have = existing_langs.get(sid, set())
            have_entries = existing_entries.get(sid, set())
            have_keys_by_lang = existing_keys.get(sid, {})
            if include_synonyms:
                is_pre_cutoff = (updated_at or "") < cutoff_utc
                cand_matches = []
                for m in new_matches:
                    if m["entry_id"] in have_entries:
                        continue
                    if not is_pre_cutoff and m["source_slug"] not in EN_ONLY_SOURCES:
                        continue
                    if _norm_key(m["headword"]) in have_keys_by_lang.get(m["lang"], set()):
                        continue
                    cand_matches.append(m)
            else:
                cand_matches = [m for m in new_matches if m["lang"] not in have]
            if cand_matches:
                item = {
                    "estwn_id": sid,
                    "pos": pos,
                    "ili": ili,
                    "estwn_lemmas": lemmas,
                    "definition_et": defn,
                    "existing_langs": sorted(have),
                    "existing_lemmas": existing_lemmas.get(sid, {}),
                    "new_candidates": cand_matches,
                }
                if en_lemmas:
                    item["pwn_en_lemmas"] = en_lemmas
                    item["pwn_en_definition"] = en_defn
                mapped_targets.append(item)

    scorer.close()
    se_conn.close()
    conn.close()
    return gap_review_targets, mapped_targets


def promote_gaps(db_path: Path, targets: list[tuple[str, str]], dry_run: bool = False) -> Counter:
    counts = Counter(status for _, status in targets)
    if dry_run or not targets:
        return counts
    conn = sqlite3.connect(db_path)
    conn.executemany(
        "UPDATE estwn_synsets SET status = 'pending', updated_at = datetime('now') WHERE synset_id = ?",
        [(sid,) for sid, _ in targets],
    )
    conn.commit()
    conn.close()
    return counts


def run_agy_backfill_batch(items: list[dict], include_synonyms: bool = False) -> dict:
    scope_desc = (
        "for EITHER missing varieties OR genuinely distinct additional synonyms in already-present varieties "
        "(do NOT add pure orthographic/phonetic spelling variants of lemmas already in `existing_lemmas[lang]`)."
        if include_synonyms
        else "for varieties currently MISSING from the synset."
    )
    rule_1 = (
        "1. ONLY select candidates from `new_candidates` (do NOT invent entries, and skip pure spelling/diacritic "
        "variants of lemmas already in `existing_lemmas[lang]`)."
        if include_synonyms
        else "1. ONLY select candidates from `new_candidates` (do NOT repeat `existing_langs`, do NOT invent entries)."
    )
    prompt = (
        "You are performing a STRICTLY ADDITIVE backfill for the South Estonian WordNet (LE-WordNet).\n"
        "Each EstWN synset below is ALREADY mapped (`existing_lemmas`). Your job is ONLY to judge "
        "the newly surfaced `new_candidates` (from newly added Seto/Võro dictionaries and English-glossed sources like "
        f"`lutsimaa_legacy_wordlist`, `ids_vro`, `ivps`, `puutri_*`) {scope_desc}\n\n"
        "RULES:\n"
        f"{rule_1}\n"
        "2. Keep ONLY true exact conceptual equivalents (`match_type='eq_synonym'`) whose `dictionary_gloss` and any "
        "`entry_examples` match THIS exact EstWN synset definition (`definition_et`). Reject false friends, hyponyms, "
        "hypernyms, and ambiguous/wrong senses.\n"
        "3. For English-glossed candidates (`dictionary_gloss_lang='en'`), confirm the English gloss matches `definition_et` "
        "(do not blindly trust `pwn_en_lemmas` if it conflicts with `definition_et`).\n"
        "4. Quote `entry_id`, `source_slug`, `lang`, `lemma`/`raw_headword` (exact dictionary headword with all diacritics), "
        "and `dictionary_gloss` VERBATIM from `new_candidates`.\n"
        "5. If NO candidate in `new_candidates` is an exact match for this synset, return `senses: []` for that `estwn_id`.\n"
        "6. Return one item per input `estwn_id`.\n\n"
        f"Backfill Batch:\n{_serialize_batch_items(items)}"
    )
    proc = subprocess.run(
        [
            AGY_BIN,
            "-p",
            prompt,
            "--model",
            AGY_MODEL,
            "--dangerously-skip-permissions",
            "--disable-slash-commands",
            "--output-format",
            "json",
            "--json-schema",
            BACKFILL_SCHEMA,
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode:
        raise RuntimeError(f"agy exited with status {proc.returncode}: {proc.stderr[:300]}")
    outer = json.loads(proc.stdout)
    if isinstance(outer, dict) and outer.get("status") == "ERROR":
        raise RuntimeError(f"agy error: {outer.get('error')}")
    for key in ("structured_output", "response", "result"):
        if isinstance(outer, dict) and outer.get(key):
            val = outer[key]
            return json.loads(val) if isinstance(val, str) else val
    return outer


def run_mapped_backfill(
    db_path: Path,
    se_db_path: Path,
    batches_dir: Path,
    targets: list[dict],
    batch_size: int = 20,
    max_batches: int = 0,
    include_synonyms: bool = False,
) -> dict[str, int]:
    batches_dir.mkdir(parents=True, exist_ok=True)
    se_conn = sqlite3.connect(f"file:{se_db_path}?mode=ro", uri=True)
    total_batches = 0
    total_synsets_enriched = 0
    total_senses_verified = 0
    prefix = "backfill_synonyms" if include_synonyms else "backfill_newdicts"

    for offset in range(0, len(targets), batch_size):
        if max_batches > 0 and total_batches >= max_batches:
            break
        chunk = targets[offset : offset + batch_size]
        total_batches += 1
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        batch_id = f"{prefix}_{ts}_{total_batches:04d}"
        print(f"[Backfill {total_batches}] Judging {len(chunk)} mapped synsets ({AGY_MODEL})...")

        judged_items = None
        for attempt in range(1, 4):
            try:
                judged = run_agy_backfill_batch(chunk, include_synonyms=include_synonyms)
                judged_items = judged.get("items", [])
                break
            except Exception as exc:
                print(f"[Backfill {total_batches} attempt {attempt}] Error: {exc}; retrying...")
        if judged_items is None:
            raise RuntimeError(f"Backfill batch {batch_id} failed after 3 attempts")

        pos_by_id = {item["estwn_id"]: item["pos"] for item in chunk}
        apply_items = []
        for j in judged_items:
            eid = j.get("estwn_id")
            if eid not in pos_by_id:
                continue
            valid_senses = []
            for s in j.get("senses", []):
                if s.get("match_type") != "eq_synonym":
                    continue
                if verified_evidence(se_conn, s) is not None:
                    valid_senses.append(s)
            if valid_senses:
                apply_items.append(
                    {
                        "kind": "estwn_mapped",
                        "estwn_id": eid,
                        "synset_id": eid,
                        "pos": j.get("pos") or pos_by_id[eid],
                        "senses": valid_senses,
                    }
                )
                total_synsets_enriched += 1
                total_senses_verified += len(valid_senses)

        out_path = batches_dir / f"{batch_id}.json"
        payload = {
            "schema_version": 2,
            "batch_id": batch_id,
            "stage": "backfill",
            "layer": "dict_core",
            "note": f"Additive backfill for new ET/EN dictionaries ({len(chunk)} inspected, {len(apply_items)} enriched).",
            "items": apply_items,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        apply_batch(out_path, db_path, se_db_path=se_db_path)

    se_conn.close()
    return {
        "batches": total_batches,
        "synsets_enriched": total_synsets_enriched,
        "senses_added": total_senses_verified,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--se-db", type=Path, default=DEFAULT_SE_DB)
    parser.add_argument("--batches-dir", type=Path, default=Path("batches"))
    parser.add_argument("--embed-dir", type=Path, default=Path("embeddings"))
    parser.add_argument("--promote-gaps", action="store_true")
    parser.add_argument("--backfill-mapped", action="store_true")
    parser.add_argument("--include-synonyms", action="store_true", help="Also enrich already-present varieties with distinct new synonyms")
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    gap_targets, mapped_targets = _collect_targets(
        args.db, args.se_db, args.embed_dir, include_synonyms=args.include_synonyms
    )
    print(f"Found {len(gap_targets)} gap/needs_review targets and {len(mapped_targets)} mapped targets.")

    if args.promote_gaps:
        counts = promote_gaps(args.db, gap_targets, dry_run=args.dry_run)
        verb = "Would promote" if args.dry_run else "Promoted"
        print(f"{verb} gap/needs_review to pending: {dict(counts)}")

    if args.backfill_mapped and not args.dry_run:
        stats = run_mapped_backfill(
            args.db,
            args.se_db,
            args.batches_dir,
            mapped_targets,
            batch_size=args.batch_size,
            max_batches=args.max_batches,
            include_synonyms=args.include_synonyms,
        )
        print(f"Mapped backfill complete: {stats}")
