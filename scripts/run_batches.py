#!/usr/bin/env python3
"""Resumable batch runner for LE-WordNet using Antigravity CLI and the South Estonian MCP.

Uses `gemini-4-neon-medium` (--effort medium) with zero external LLM API keys.
"""

import argparse
import json
import os
import re
import shutil
import sqlite3
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from adversarial_critic import run_adversarial_critic
from apply_batch import apply_batch
from dictionary_evidence import (
    DERIVED_SOURCES,
    SHARED_SOURCES,
    USAGE_SOURCES,
    WIKI_DICT_SOURCE,
    WIKI_SOURCE,
    evidence_options,
    normalized,
    wiki_gloss,
)
from fix_ili import IliSimilarityScorer, run_fix_ili
from harness import agy_model_tag, harness_metadata

AGY_BIN = os.environ.get("AGY_BIN") or shutil.which("agy") or str(Path.home() / ".local/bin/agy")
AGY_MODEL = os.environ.get("LEWN_AGY_MODEL", "gemini-4-neon-medium")
DEFAULT_SE_DB = Path("/Users/leokas/developer/voro-mcp-private/data/south_estonian.db")
# Keep per-batch candidate density comparable to a normal 16-synset batch (~150-180 matches, <90k compact chars)
# so the model doesn't lose accuracy on dense polysemous clusters or hit agy's 200k-char prompt limit.
MAX_BATCH_JSON_CHARS = 90_000
MAX_BATCH_MATCHES = 180
ILI_HIDE_THRESHOLD = 0.42
ILI_FIX_BATCH_SIZE = 20

EXPAND_SCHEMA = json.dumps({
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["estwn_mapped", "estwn_gap", "estwn_review"]},
                    "synset_id": {"type": "string"},
                    "estwn_id": {"type": "string"},
                    "pos": {"type": "string"},
                    "ili_mismatch": {"type": "boolean"},
                    "review_note": {"type": "string"},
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
                                "citation": {"type": "string"},
                            },
                            "required": ["lang", "lemma", "source_slug", "entry_id", "dictionary_gloss", "match_type", "confidence", "citation", "evidence_note"],
                        },
                    },
                    "parked_candidates": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "lang": {"type": "string"},
                                "lemma": {"type": "string"},
                                "pos": {"type": "string"},
                                "gloss_et": {"type": "string"},
                                "source_slug": {"type": "string"},
                                "entry_id": {"type": "string"},
                            },
                            "required": ["lang", "lemma", "gloss_et"],
                        },
                    },
                },
                "required": ["kind", "synset_id", "estwn_id", "pos"],
            },
        }
    },
    "required": ["items"],
})


def _compact_options(
    options: list[dict], matched_gloss: str, lemmas: list[str], max_options: int = 10
) -> list[dict]:
    if len(options) <= max_options:
        return options
    target = normalized(matched_gloss or "")
    lemma_set = [lem for lem in lemmas if len(lem) >= 2]
    selected: list[dict] = []
    seen_keys: set[tuple[str, str, str]] = set()
    gloss_counts: dict[str, int] = defaultdict(int)

    def _try_add(opt: dict, per_gloss_cap: int) -> None:
        if len(selected) >= max_options:
            return
        g = opt.get("dictionary_gloss", "")
        if gloss_counts[g] >= per_gloss_cap:
            return
        key = (g, opt.get("dictionary_locality", ""), opt.get("dictionary_example", ""))
        if key in seen_keys:
            return
        seen_keys.add(key)
        gloss_counts[g] += 1
        selected.append(opt)

    for opt in options:
        if opt.get("dictionary_gloss") == target:
            _try_add(opt, per_gloss_cap=3)
    for opt in options:
        gl = (opt.get("dictionary_gloss") or "").lower()
        if any(lem in gl for lem in lemma_set):
            _try_add(opt, per_gloss_cap=2)
    for opt in options:
        _try_add(opt, per_gloss_cap=1)
    return selected


def _interleave_by_lang(rows: list[tuple], lang_idx: int = 2) -> list[tuple]:
    """Round-robin rows across languages so high-volume varieties don't starve smaller ones."""
    by_lang: dict[str, list[tuple]] = defaultdict(list)
    for row in rows:
        by_lang[row[lang_idx]].append(row)
    interleaved: list[tuple] = []
    buckets = list(by_lang.values())
    i = 0
    while buckets:
        next_buckets = []
        for bucket in buckets:
            interleaved.append(bucket[i])
            if i + 1 < len(bucket):
                next_buckets.append(bucket)
        buckets = next_buckets
        i += 1
    return interleaved


# Exact Estonian-gloss hits are the strongest retrieval signal, so they get their own budget
# instead of competing with fuzzy hits under the general per-lemma / per-language caps.
# Buckets are per (EstWN lemma, variety) and filled round-robin, one hit per bucket per
# round, so one variety (or one frequent lemma) cannot starve another. Hits beyond the
# budget are reported as overflow rather than silently dropped.
EXACT_MAX = 40
# Slots always left for the non-exact stages (cognates, gloss clauses, English) so exact hits
# of synonym-rich synsets cannot crowd them out entirely.
FUZZY_RESERVE = 8
_HEADWORD_MARKS = str.maketrans("", "", "´'`|.")


def _headword_key(headword: str) -> str:
    return normalized(headword or "").lower().translate(_HEADWORD_MARKS)


def _source_rank(source: str) -> int:
    if source in DERIVED_SOURCES:
        return 2
    if source in SHARED_SOURCES:
        return 1
    return 0


def find_potential_matches(
    se_conn: sqlite3.Connection | None,
    estwn_lemmas_str: str,
    en_lemmas_str: str = "",
    limit: int = 25,
    exclude_sources: set[str] | None = None,
    overflow: list[dict] | None = None,
    exclude_entries: set[str] | None = None,
) -> list[dict]:
    """Retrieve dictionary entries that may belong to an EstWN synset.

    Duplicate records (same variety, headword and matched gloss in several dictionaries)
    occupy one slot: the preferred record is shown and the rest are listed under
    ``also_attested_in`` so their evidence is not lost. If ``overflow`` is given, exact
    hits that did not fit the exact-match quota are appended to it.
    """
    if se_conn is None or (not estwn_lemmas_str and not en_lemmas_str):
        return []
    lemmas = [w.strip().lower() for w in (estwn_lemmas_str or "").split(",") if w.strip()]
    en_lemmas = [w.strip().lower() for w in (en_lemmas_str or "").split(",") if w.strip()]
    seen_ids: set[str] = set()
    by_key: dict[tuple[str, str, str], dict] = {}
    lang_counts: dict[str, int] = defaultdict(int)
    fuzzy_lang_counts: dict[str, int] = defaultdict(int)
    per_lang_cap = max(6, limit // 3)
    matches: list[dict] = []
    excluded_sources = USAGE_SOURCES | set(exclude_sources or ())
    excluded_entries = exclude_entries or set()
    usage_list = sorted(excluded_sources)
    usage_placeholders = ",".join("?" for _ in usage_list)
    usage_filter = f" AND e.source_slug NOT IN ({usage_placeholders})" if usage_list else ""

    def _attach_duplicate(
        keys: tuple[tuple[str, str, str], ...], entry_id: str, src: str, matched_gloss: str
    ) -> bool:
        """Record a duplicate record on the match that already holds its slot."""
        holder = next((by_key[k] for k in keys if k in by_key), None)
        if holder is None:
            return False
        if entry_id not in seen_ids:
            seen_ids.add(entry_id)
            holder.setdefault("also_attested_in", []).append(
                {"entry_id": entry_id, "source_slug": src, "matched_gloss": normalized(matched_gloss or "")}
            )
        return True

    def _add(
        rowid: int, entry_id: str, lang: str, hw: str, src: str, raw_entry: str, localities: str,
        matched_gloss: str, max_total: int | None = None, exact: bool = False,
    ) -> bool:
        if entry_id in seen_ids or entry_id in excluded_entries or src in excluded_sources:
            return False
        # Exact hits group by (variety, headword): every gloss they matched is a lemma of this
        # synset. Other stages group by (variety, headword, gloss) but also join an exact holder.
        hw_key = _headword_key(hw)
        exact_key = (lang, hw_key, "")
        key = exact_key if exact else (lang, hw_key, normalized(matched_gloss or "").lower())
        if _attach_duplicate((exact_key,) if exact else (key, exact_key), entry_id, src, matched_gloss):
            return False
        if not exact and fuzzy_lang_counts[lang] >= per_lang_cap:
            return False
        options = evidence_options(se_conn, rowid, lang, src, raw_entry, localities)
        if not options:
            return False
        if src in SHARED_SOURCES and not any(
            option["dictionary_gloss"] == normalized(matched_gloss or "") for option in options
        ):
            return False
        seen_ids.add(entry_id)
        lang_counts[lang] += 1
        if not exact:
            fuzzy_lang_counts[lang] += 1
        match = {
            "entry_id": entry_id,
            "lang": lang,
            "headword": hw,
            "source_slug": src,
            "dictionary_senses": _compact_options(options, matched_gloss, lemmas + en_lemmas),
        }
        if src not in SHARED_SOURCES:
            examples = se_conn.execute(
                """SELECT source_text, target_text FROM dict_examples
                   WHERE entry_rowid=? AND lang=? AND length(source_text)<=250 ORDER BY id LIMIT 4""",
                (rowid, lang),
            ).fetchall()
            if examples:
                match["entry_examples"] = [
                    {"text": example, "translation": (translation or "")[:250]}
                    for example, translation in examples
                ]
        matches.append(match)
        by_key[key] = match
        return len(matches) >= (max_total or limit)

    def _rank(row: tuple, lem: str) -> tuple:
        # Variety-specific source, then headword identical to the Estonian lemma, then the
        # matched gloss being the entry's first meaning.
        return (_source_rank(row[4]), 0 if _headword_key(row[3]) == lem else 1, 0 if row[8] else 1, row[0])

    # 1. Exact norm_def match in dict_definitions (all varieties). Group duplicate records,
    # then fill per-(lemma, variety) buckets round-robin under the exact-match budget.
    buckets: dict[tuple[str, str], list[list[tuple]]] = {}
    bucket_order: list[tuple[str, str]] = []
    for lem in lemmas[:10]:
        rows = se_conn.execute(
            f"""
            SELECT e.id, e.entry_id, e.lang, e.headword, e.source_slug, e.raw_entry, e.localities,
                   d.definition_text,
                   d.id = (SELECT MIN(d2.id) FROM dict_definitions d2
                           WHERE d2.entry_rowid = e.id AND d2.target_lang = 'et') AS is_first
            FROM dict_definitions d
            JOIN dict_entries e ON e.id = d.entry_rowid
            WHERE d.target_lang = 'et' AND d.norm_def = ? AND e.lookup_key != ''{usage_filter}
            ORDER BY e.id
            """,
            (lem, *usage_list),
        ).fetchall()
        groups: dict[tuple[str, str], list[tuple]] = {}
        for row in rows:
            if row[1] in excluded_entries:
                continue
            groups.setdefault((row[2], _headword_key(row[3])), []).append(row)
        for (lang, _), members in groups.items():
            # Preferred record first: variety-specific source, gloss as the entry's first meaning.
            members.sort(key=lambda r, lem=lem: _rank(r, lem))
            bucket = (lem, lang)
            if bucket not in buckets:
                buckets[bucket] = []
                bucket_order.append(bucket)
            buckets[bucket].append(members)
    for (lem, _), groups_in_bucket in buckets.items():
        groups_in_bucket.sort(key=lambda g, lem=lem: _rank(g[0], lem))

    cursor: dict[tuple[str, str], int] = defaultdict(int)
    progress = True
    while progress and len(matches) < EXACT_MAX:
        progress = False
        for bucket in bucket_order:
            if len(matches) >= EXACT_MAX:
                break
            groups_in_bucket = buckets[bucket]
            while cursor[bucket] < len(groups_in_bucket):
                members = groups_in_bucket[cursor[bucket]]
                cursor[bucket] += 1
                before = len(matches)
                rejected: set[str] = set()
                for member in members:
                    _add(*member[:8], exact=True)
                    if len(matches) > before:
                        break
                    rejected.add(member[1])
                for member in members:  # remaining records of the group become also_attested_in
                    if member[1] not in rejected:
                        _add(*member[:8], exact=True)
                if len(matches) > before:
                    progress = True
                    break

    def _finish() -> list[dict]:
        # Report exact hits left out of the quota, unless a later stage still retrieved them.
        if overflow is not None:
            for bucket in bucket_order:
                for members in buckets[bucket][cursor[bucket]:]:
                    for row in members:
                        if row[1] in seen_ids:
                            continue
                        overflow.append({
                            "entry_id": row[1], "lang": row[2], "headword": row[3],
                            "source_slug": row[4], "matched_gloss": row[7], "reason": "exact_quota",
                        })
        return matches

    # Non-exact stages fill up to the normal limit, but always get FUZZY_RESERVE extra slots.
    limit = max(limit, len(matches) + FUZZY_RESERVE)

    # 2. dict_cognates concept_key match
    for lem in lemmas[:5]:
        rows = se_conn.execute(
            f"""
            SELECT e.id, e.entry_id, e.lang, e.headword, e.source_slug, e.raw_entry, e.localities, c.definition_text
            FROM dict_cognates c
            JOIN dict_entries e ON e.id = c.entry_rowid
            WHERE LOWER(c.concept_key) = ? AND e.lookup_key != ''{usage_filter}
            LIMIT 100
            """,
            (lem, *usage_list),
        ).fetchall()
        for row in _interleave_by_lang(rows):
            if _add(*row):
                return _finish()

    # 3. Multi-gloss clause match (catches 'kirjutis, kirjutatu; kirjutamine; ...')
    if len(matches) < limit:
        for lem in lemmas[:4]:
            if len(lem) < 3:
                continue
            clause_re = re.compile(rf"(?:^|[,;]\s*){re.escape(lem)}(?:\s*[,;]|$)")
            rows = se_conn.execute(
                f"""
                SELECT e.id, e.entry_id, e.lang, e.headword, e.source_slug, e.raw_entry, e.localities,
                       d.definition_text, d.norm_def
                FROM dict_definitions d
                JOIN dict_entries e ON e.id = d.entry_rowid
                WHERE d.target_lang = 'et' AND d.norm_def LIKE ? AND e.lookup_key != ''{usage_filter}
                LIMIT 120
                """,
                (f"%{lem}%", *usage_list),
            ).fetchall()
            for *row, norm_def in _interleave_by_lang(rows):
                if norm_def and clause_re.search(norm_def):
                    if _add(*row):
                        break

    # 4. Exact English norm_def match via PWN/ILI lemmas (catches EN-only sources like
    # lutsimaa_legacy_wordlist, ids_vro, ivps, puutri_*). Reserve up to 3 extra slots
    # for unrepresented varieties so sparse languages (e.g. lutsi) are not crowded out.
    if en_lemmas:
        en_cap = max(limit, len(matches) + 3)
        only_new_langs = len(matches) >= limit
        for en_lem in en_lemmas[:8]:
            rows = se_conn.execute(
                f"""
                SELECT e.id, e.entry_id, e.lang, e.headword, e.source_slug, e.raw_entry, e.localities, d.definition_text
                FROM dict_definitions d
                JOIN dict_entries e ON e.id = d.entry_rowid
                WHERE d.target_lang = 'en' AND d.norm_def = ? AND e.lookup_key != ''{usage_filter}
                LIMIT 100
                """,
                (en_lem, *usage_list),
            ).fetchall()
            for row in _interleave_by_lang(rows):
                if only_new_langs and lang_counts[row[2]] > 0:
                    continue
                if _add(*row, max_total=en_cap):
                    return _finish()

    return _finish()


def find_wiki_matches(
    conn: sqlite3.Connection,
    estwn_lemmas_str: str,
    en_lemmas_str: str = "",
    limit: int = 5,
) -> list[dict]:
    """Find Võro Wikipedia (fiu-vro) articles aligned to this EstWN synset via et/en sitelinks."""
    has_table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='vrowiki_articles'"
    ).fetchone()
    if not has_table:
        return []

    et_lemmas = [w.strip().lower() for w in (estwn_lemmas_str or "").split(",") if w.strip()]
    en_lemmas = [w.strip().lower() for w in (en_lemmas_str or "").split(",") if w.strip()]
    seen_ids: set[str] = set()
    matches: list[dict] = []

    def _add_row(row: tuple) -> bool:
        entry_id, vro_title, vro_lemma, et_title, en_title, qid, lead_extract = row
        if entry_id in seen_ids:
            return False
        gloss = wiki_gloss(et_title, en_title)
        if not gloss:
            return False
        seen_ids.add(entry_id)
        sense_opt: dict[str, str] = {"dictionary_gloss": gloss}
        if lead_extract:
            sense_opt["dictionary_example"] = normalized(lead_extract)
        match: dict = {
            "entry_id": entry_id,
            "lang": "vro",
            "headword": vro_lemma,
            "raw_title": vro_title,
            "source_slug": WIKI_SOURCE,
            "dictionary_senses": [sense_opt],
        }
        if qid:
            match["qid"] = qid
        matches.append(match)
        return len(matches) >= limit

    for lem in et_lemmas[:10]:
        rows = conn.execute(
            """
            SELECT entry_id, vro_title, vro_lemma, et_title, en_title, qid, lead_extract
            FROM vrowiki_articles
            WHERE is_disambig = 0 AND et_norm = ?
            LIMIT ?
            """,
            (lem, limit),
        ).fetchall()
        for row in rows:
            if _add_row(row):
                return matches

    for lem in en_lemmas[:8]:
        rows = conn.execute(
            """
            SELECT entry_id, vro_title, vro_lemma, et_title, en_title, qid, lead_extract
            FROM vrowiki_articles
            WHERE is_disambig = 0 AND en_norm = ?
            LIMIT ?
            """,
            (lem, limit),
        ).fetchall()
        for row in rows:
            if _add_row(row):
                return matches

    return matches


def _serialize_batch_items(items: list[dict]) -> str:
    cleaned = [{k: v for k, v in item.items() if not k.startswith("_")} for item in items]
    body = ",\n".join(json.dumps(item, ensure_ascii=False, separators=(",", ":")) for item in cleaned)
    return f"[\n{body}\n]"


def _lemma_set(lemmas_str: str) -> set[str]:
    return {w.strip().lower() for w in (lemmas_str or "").split(",") if w.strip()}


def lookup_output(output: str | dict, conversation_id: str, step_index: int) -> dict:
    if isinstance(output, dict):
        return output
    # The CLI's stream can abbreviate tool output. Read the system-generated
    # file for this exact conversation and step when one exists.
    if (re.fullmatch(r"[0-9a-f-]{36}", conversation_id or "")
            and isinstance(step_index, int) and step_index >= 0):
        brain = (Path.home() / ".gemini/antigravity-cli/brain").resolve()
        saved = (brain / conversation_id / ".system_generated/steps" / str(step_index) / "output.txt")
        if saved.resolve() == saved and saved.is_file():
            try:
                output = saved.read_text()
            except OSError:
                return {}
    if not isinstance(output, str):
        return {}
    try:
        value, _ = json.JSONDecoder().raw_decode(output[output.index("{"):])
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def fetch_pending_batch(
    db_path: Path,
    batch_size: int,
    pos: str | None = None,
    se_db_path: Path | None = None,
    max_json_chars: int = MAX_BATCH_JSON_CHARS,
    max_matches: int = MAX_BATCH_MATCHES,
    ili_scorer: IliSimilarityScorer | None = None,
    replay_ids: tuple[str, ...] = (),
) -> list[dict]:
    conn = sqlite3.connect(db_path)
    se_conn = sqlite3.connect(f"file:{se_db_path}?mode=ro", uri=True) if se_db_path and se_db_path.exists() else None
    has_ili_en = (
        conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ili_en'").fetchone() is not None
    )
    has_vrowiki = (
        conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='vrowiki_articles'").fetchone() is not None
        and conn.execute("SELECT 1 FROM vrowiki_articles LIMIT 1").fetchone() is not None
    )
    wiki_exclude = {WIKI_DICT_SOURCE} if has_vrowiki else None
    params: list = []
    where = "WHERE s.definition != ''"
    if replay_ids:
        where += f" AND s.synset_id IN ({','.join('?' for _ in replay_ids)})"
        params.extend(replay_ids)
    else:
        where += " AND s.status = 'pending'"
    if pos:
        where += " AND s.pos = ?"
        params.append(pos)
    sql = f"""
        SELECT s.synset_id, s.pos, s.ili, s.definition, GROUP_CONCAT(l.lemma, ', ')
        FROM estwn_synsets s
        JOIN estwn_lemmas l ON l.synset_id = s.synset_id
        {where}
        GROUP BY s.synset_id
        ORDER BY (CASE WHEN s.ili != '' THEN 0 ELSE 1 END), s.synset_id
        LIMIT ?
    """
    params.append(batch_size)
    rows = conn.execute(sql, params).fetchall()
    has_link_status = "link_status" in {row[1] for row in conn.execute("PRAGMA table_info(lewn_senses)")}

    items = []
    running_chars = 4
    running_matches = 0
    for sid, s_pos, ili, defn, lemmas in rows:
        hyp_rows = conn.execute(
            """
            SELECT GROUP_CONCAT(hl.lemma, ', ')
            FROM estwn_relations r
            JOIN estwn_lemmas hl ON hl.synset_id = r.target_synset
            WHERE r.src_synset = ? AND r.rel_type = 'hypernym'
            GROUP BY r.target_synset
            LIMIT 3
            """,
            (sid,),
        ).fetchall()
        item = {
            "estwn_id": sid,
            "pos": s_pos,
            "ili": ili,
            "estwn_lemmas": lemmas,
            "definition_et": defn,
            "hypernyms": [h[0] for h in hyp_rows if h[0]],
        }
        if has_ili_en and ili:
            sim = ili_scorer.similarity(sid, ili) if ili_scorer else None
            if sim is not None and sim < ILI_HIDE_THRESHOLD:
                item["_ili_low_sim"] = round(sim, 3)
            else:
                en_row = conn.execute(
                    "SELECT en_lemmas, en_definition FROM ili_en WHERE ili = ?", (ili,)
                ).fetchone()
                if en_row:
                    item["pwn_en_lemmas"] = en_row[0]
                    item["pwn_en_definition"] = en_row[1]
        potential: list[dict] = []
        if se_conn is not None:
            overflow: list[dict] = []
            covered_entries = set()
            if has_link_status:
                verified = conn.execute(
                    """SELECT entry_id, lang FROM lewn_senses WHERE synset_id=? AND verified_by='ekilex_exact'
                       AND link_status='active' AND layer='dict_core'""", (sid,)
                ).fetchall()
                if verified:
                    covered_entries = {entry_id for entry_id, _ in verified}
                    item["verified_varieties"] = sorted({lang for _, lang in verified})
            potential.extend(
                find_potential_matches(
                    se_conn,
                    lemmas,
                    en_lemmas_str=item.get("pwn_en_lemmas", ""),
                    exclude_sources=wiki_exclude,
                    overflow=overflow,
                    exclude_entries=covered_entries,
                )
            )
            if overflow:
                item["_retrieval_overflow"] = overflow
        wiki_hits = find_wiki_matches(conn, lemmas, item.get("pwn_en_lemmas", ""))
        if wiki_hits:
            potential.extend(wiki_hits)
        if se_conn is not None or wiki_hits:
            item["potential_matches"] = potential
        prompt_view = {k: v for k, v in item.items() if not k.startswith("_")}
        item_chars = len(json.dumps(prompt_view, ensure_ascii=False, separators=(",", ":"))) + 2
        item_matches = len(item.get("potential_matches", []))
        over_chars = max_json_chars > 0 and (running_chars + item_chars) > max_json_chars
        over_matches = max_matches > 0 and (running_matches + item_matches) > max_matches
        if items and (over_chars or over_matches):
            # Prefer cutting before an entire shared-lemma cluster (e.g. all senses of 'hea')
            # so sister senses stay together in the next batch rather than getting split across batches.
            cur_lemmas = _lemma_set(lemmas)
            if cur_lemmas & _lemma_set(items[-1].get("estwn_lemmas", "")):
                cut = len(items)
                while cut > 0 and (_lemma_set(items[cut - 1].get("estwn_lemmas", "")) & cur_lemmas):
                    cut -= 1
                if cut > 0:
                    items = items[:cut]
            break
        items.append(item)
        running_chars += item_chars
        running_matches += item_matches

    if se_conn:
        se_conn.close()
    conn.close()
    return items


def run_agy_expand_batch(items: list[dict], *, replay: bool = False) -> tuple[dict, dict]:
    query_terms = list(dict.fromkeys(first_lemma(item) for item in items if replay or needs_lookup(item)))
    lookup_instruction = (
        "Before judging, use the real south_estonian MCP lookup_words tool to look up these "
        "exact terms (batch up to 15 terms, target_lang='et', include_inflections=false, "
        "include_examples=false, include_raw=false, include_paradigm=false, limit=3). "
        "Follow up on plausible candidates and uncertain "
        "senses. Do not use shell or file tools as a substitute for MCP. Terms: "
        f"{json.dumps(query_terms, ensure_ascii=False)}\n\n"
        if query_terms else ""
    )
    prompt = (
        "You are building the South Estonian WordNet (LE-WordNet) across 7 varieties: "
        "vro, seto, mulgi, tartu, leivu, lutsi, kraasna.\n\n"
        "INSTRUCTIONS:\n"
        "1. Review `potential_matches` already pre-fetched for each EstWN synset. The varieties in `verified_varieties` "
        "already have verified links. ALWAYS use the `south_estonian` MCP server "
        "(`lookup_words` with `target_lang='et'`, `find_cognates`, or `search_dictionary_semantic`) whenever candidates and verified links "
        "together miss a major variety (`vro`, `seto`, `mulgi`, `tartu`), or the EstWN synset has multi-word lemmas "
        "(e.g. `hakkama saama`, `toime tulema`).\n"
        "2. VERIFY & GATHER CONTEXT via MCP before deciding:\n"
        "   - Whenever `find_cognates` or `search_dictionary_semantic` returns a plausible candidate, call `lookup_words` "
        "on that South Estonian word (`lang=<variety>`) to inspect all its definitions and localities. "
        "For every lookup, use include_inflections=false, include_raw=false, include_paradigm=false, "
        "and a small limit. Enable examples when a shortlisted sense needs usage or locality evidence "
        "(including when verifying EMS evidence). Use the relevant target language, or omit target_lang "
        "when comparing definitions across gloss languages.\n"
        "   - For ambiguous senses or sparse varieties, use `search_parallel_examples`, `get_word_usage_examples`, or `search_corpus` "
        "to check real usage in context, `analyze_word` (for `vro` POS/lemma verification), and `word_exists_in_bag` / "
        "`classify_language` / `check_purity_with_rules` to confirm it is genuinely South Estonian and not Standard Estonian.\n"
        "3. PROPOSE -> VERIFY (Bridging Gloss Mismatches):\n"
        "   - If MCP retrieval misses a word because the EstWN gloss uses different wording, you MAY hypothesize a South Estonian word "
        "from your own knowledge, PROVIDED you immediately call `lookup_words(words=<proposed>, lang=<variety>)` (and/or `analyze_word` / "
        "`word_exists_in_bag`) and ONLY include it if a real dictionary entry exists and its definition matches this exact synset.\n"
        "4. ACT STRICTLY AS A JUDGE (never include any word without a verified MCP `entry_id` & `source_slug`):\n"
        "   - Keep only true synonyms whose dictionary definition & usage context match THIS exact EstWN synset sense.\n"
        "   - Use the Estonian synset definition to distinguish senses. If the English gloss (`pwn_en_lemmas` / `pwn_en_definition`) conflicts with it, disregard the English gloss AND set `ili_mismatch: true` so the ILI link is queued for repair.\n"
        "   - For EACH proposed sense, quote the exact complete `dictionary_gloss` from the source. Preserve reflexive, figurative, "
        "register and domain restrictions. Decline ambiguous glosses when the context does not establish the intended meaning. "
        "Check the source usage examples, including any `entry_examples` provided. When a bare gloss admits several readings "
        "and its examples support only a different reading, hold the candidate. Treat a qualified gloss such as '(vilja)vihk' "
        "as evidence for the narrower grain-sheaf sense.\n"
        "   - Copy the distinguishing span of dictionary_example or dictionary_gloss into citation and explain in one sentence in evidence_note how this use matches the target definition.\n"
        "   - When filling `dictionary_example`, quote one source-language example verbatim, including its punctuation.\n"
        "   - EMS (eki_ems_dictionary) articles contain evidence from all Estonia, even on a row labeled for one variety. "
        "For EMS, also quote the exact `dictionary_example` that attests that gloss in the requested variety, "
        "unless the source evidence directly labels the sense with a matching locality and has no example. "
        "Use the paired gloss and example from `dictionary_senses` when available. A headword locality or an example "
        "under a different sense is insufficient. Never borrow evidence across varieties. VMS is accepted only when its "
        "entry localities attest a single shared gloss.\n"
        "   - Reject false friends (e.g. vro 'lind' = flight, not bird), narrower hyponyms, AND broader hypernyms (e.g. do NOT put 'aig' = time into 'hooaeg' = season).\n"
        "   - Always populate `entry_id` and `source_slug` from `lookup_words` or the supplied `potential_matches`.\n"
        "   - VÕRO WIKIPEDIA (`source_slug='fiu_vrowiki'`): Interlanguage-linked `fiu_vrowiki` articles in `potential_matches` are a valid `vro` core source "
        "when the linked Estonian/English title AND the Võro lead extract confirm it denotes this exact EstWN synset concept. "
        "Use the exact `entry_id` (`vrowiki:...`), `source_slug='fiu_vrowiki'`, and exact `dictionary_gloss` from `dictionary_senses`. "
        "Lowercase the initial capital of `lemma` for common nouns (keep capitals for proper nouns like place/language names). "
        "Reject plural article titles (e.g. `Tsirguq` for singular `lind`), different homonym senses, or obvious non-Võro/stub errors.\n"
        "   - ENGLISH-GLOSSED SOURCES (`dictionary_gloss_lang='en'`, e.g. `lutsimaa_legacy_wordlist`, `ids_vro`, `ivps`, `puutri_*`): "
        "Valid core sources when the English gloss unambiguously matches this exact EstWN synset concept (confirmed by the Estonian definition); "
        "quote the exact English `dictionary_gloss` verbatim.\n"
        "   - EXACT DICTIONARY FORM: Keep `lemma` (and `raw_headword`) EXACTLY as `headword` appears in the MCP dictionary entry. "
        "Do NOT strip diacritics, palatalization marks, dots, or parentheses, and do NOT convert palatalization into ASCII apostrophes.\n"
        "   - Use `eq_synonym` only for an exact conceptual equivalent. Use `eq_near_synonym` for a plausible close match "
        "that warrants manual review. Only exact equivalents will be added to the core synset.\n"
        "   - Return exactly one item per input, always setting `synset_id` equal to `estwn_id`.\n"
        "   - If there are plausible candidates but the required evidence is missing, return `kind='estwn_review'`, "
        "with a short `review_note` naming the candidates and missing evidence. If no candidate was found, return `kind='estwn_gap'`.\n"
        "   - `parked_candidates`: ONLY park a word if it denotes a genuinely South-Estonian-unique / cultural / dialect-specific concept "
        "that likely has NO synset in Standard Estonian WordNet at all. NEVER park ordinary Estonian concepts, hypernyms, or polysemes "
        "(e.g. 'aig', 'ala', 'tegeme', 'kamp', 'kuulutus') — those already belong to other EstWN synsets.\n\n"
        f"{lookup_instruction}EstWN Synsets Batch:\n{_serialize_batch_items(items)}"
    )
    proc = subprocess.run(
        [
            AGY_BIN,
            "-p",
            prompt,
            "--model",
            AGY_MODEL,
            "--disable-slash-commands",
            "--output-format",
            "stream-json",
            "--json-schema",
            EXPAND_SCHEMA,
        ],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    outer = next((event["result"] for event in reversed(events) if event.get("event") == "result"), {})
    mcp_tools = Counter()
    looked_up = set()
    for event in events:
        if event.get("event") != "step_update":
            continue
        step = event["step_update"]
        info = step.get("tool_info") or {}
        name = step.get("tool_name") or info.get("name", "")
        args = info.get("parameters") or {}
        if name == "call_mcp_tool" and args.get("ServerName") == "south_estonian":
            name = f"mcp_south_estonian_{args.get('ToolName', '')}"
            args = args.get("Arguments") or {}
        output = info.get("output")
        if (step.get("state") != "DONE" or not name.startswith("mcp_south_estonian_")
                or info.get("error") or info.get("is_error") or info.get("isError")):
            continue
        mcp_tools[name] += 1
        if name == "mcp_south_estonian_lookup_words":
            words = args.get("words", [])
            # Require the keyed dictionary response, including valid empty hits.
            payload = lookup_output(output, step.get("conversation_id") or outer.get("conversation_id"),
                                    step.get("step_index"))
            for word in [words] if isinstance(words, str) else words:
                if isinstance(payload.get(word), list):
                    looked_up.add(word)
    if proc.returncode or outer.get("status") != "SUCCESS":
        raise RuntimeError(f"agy did not complete (exit {proc.returncode}): {outer.get('error') or outer.get('status')}")
    receipt = {
        "conversation_id": outer.get("conversation_id"),
        "usage": outer.get("usage"),
        "mcp_tools": dict(mcp_tools),
        "lookup_words": sorted(looked_up),
    }
    for key in ("structured_output", "response", "result"):
        if isinstance(outer, dict) and outer.get(key):
            val = outer[key]
            return (json.loads(val) if isinstance(val, str) else val), receipt
    raise ValueError("agy did not return structured decisions")


def first_lemma(item: dict) -> str:
    return item["estwn_lemmas"].split(",", 1)[0].strip()


def needs_lookup(item: dict) -> bool:
    varieties = {match["lang"] for match in item.get("potential_matches", [])}
    varieties.update(item.get("verified_varieties", ()))
    return not {"vro", "seto", "mulgi", "tartu"} <= varieties or any(
        " " in lemma.strip() for lemma in item["estwn_lemmas"].split(",")
    )


def judge_expansion(items: list[dict], *, replay: bool = False) -> tuple[list[dict], list[dict]]:
    """Keep valid decisions and retry only missing, malformed or duplicated IDs."""
    accepted = {}
    receipts = []
    for attempt in range(1, 4):
        unresolved = {item["estwn_id"]: item for item in items if item["estwn_id"] not in accepted}
        if not unresolved:
            break
        try:
            result, receipt = run_agy_expand_batch(list(unresolved.values()), replay=replay)
            receipts.append(receipt)
        except (RuntimeError, ValueError) as exc:
            print(f"Expansion attempt {attempt} failed: {exc}", flush=True)
            if re.search(r"quota|rate.limit|resource.exhausted|429", str(exc), re.IGNORECASE):
                break
            continue
        responses = defaultdict(list)
        for decision in result.get("items", []):
            if isinstance(decision, dict) and isinstance(decision.get("estwn_id"), str):
                responses[decision["estwn_id"]].append(decision)
        looked_up = {word.strip().casefold() for word in receipt["lookup_words"]}
        for eid, item in unresolved.items():
            if len(responses[eid]) != 1:
                continue
            decision = responses[eid][0]
            if (decision.get("synset_id") != eid or decision.get("pos") != item["pos"]
                    or decision.get("kind") not in {"estwn_mapped", "estwn_review", "estwn_gap"}):
                continue
            if (replay or needs_lookup(item)) and first_lemma(item).casefold() not in looked_up:
                continue
            if "_ili_low_sim" in item:
                decision["ili_needs_check"] = True
                decision["ili_note"] = f"low_sim:{item['_ili_low_sim']:.3f}"
            accepted[eid] = decision
        remaining = len(items) - len(accepted)
        if remaining:
            print(f"Expansion attempt {attempt}: {remaining} decisions still unresolved", flush=True)
    return [accepted[item["estwn_id"]] for item in items if item["estwn_id"] in accepted], receipts


def start_pipeline(
    db_path: Path,
    batches_dir: Path,
    embed_dir: Path,
    batch_size: int = 20,
    max_batches: int = 0,
    pos: str | None = None,
    with_critic: bool = False,
    se_db_path: Path | None = None,
) -> None:
    batches_dir.mkdir(parents=True, exist_ok=True)
    effective_se_db = se_db_path if se_db_path else (DEFAULT_SE_DB if DEFAULT_SE_DB.exists() else None)
    if effective_se_db is None or not effective_se_db.is_file():
        raise FileNotFoundError("The South Estonian dictionary database is required to verify sense evidence.")
    ili_scorer = IliSimilarityScorer(embed_dir)
    batch_num = 0
    try:
        while True:
            if max_batches > 0 and batch_num >= max_batches:
                break
            pending = fetch_pending_batch(
                db_path, batch_size, pos=pos, se_db_path=effective_se_db, ili_scorer=ili_scorer
            )
            if not pending:
                print("No pending EstWN synsets remaining.")
                break

            batch_num += 1
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            batch_id = f"expand_{ts}_{batch_num:04d}"
            print(f"[Batch {batch_num}] Running agy ({AGY_MODEL}) on {len(pending)} EstWN synsets...")

            judged_items, receipts = judge_expansion(pending)
            if not judged_items:
                raise ValueError(f"Batch {batch_id} returned no valid decisions")

            out_path = batches_dir / f"{batch_id}.json"
            out_payload = {
                "schema_version": 3,
                "batch_id": batch_id,
                "stage": "expand",
                "layer": "dict_core",
                "items": judged_items,
                "agy_runs": receipts,
            }
            # Exact dictionary hits that were not shown to the model (exact-match quota),
            # recorded so a dictionary-first pass can pick them up.
            retrieval_overflow = {
                item["estwn_id"]: item["_retrieval_overflow"]
                for item in pending if item.get("_retrieval_overflow")
            }
            if retrieval_overflow:
                out_payload["retrieval_overflow"] = retrieval_overflow
            out_payload["harness"] = harness_metadata(agy_model_tag(AGY_MODEL), EXPAND_SCHEMA, run_agy_expand_batch)
            also_map: dict[str, dict[str, list]] = {}
            for item in pending:
                for match in item.get("potential_matches", []):
                    if match.get("also_attested_in"):
                        also_map.setdefault(item["estwn_id"], {})[match["entry_id"]] = match["also_attested_in"]
            if also_map:
                out_payload["evidence_also_attested"] = also_map
            out_path.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
            apply_batch(out_path, db_path, se_db_path=effective_se_db)
            if len(judged_items) < len(pending):
                raise RuntimeError(f"Batch {batch_id} saved {len(judged_items)} valid decisions; unresolved IDs remain pending")
            run_fix_ili(
                db_path,
                embed_dir=embed_dir,
                batch_size=ILI_FIX_BATCH_SIZE,
                max_batches=1,
                min_queue=ILI_FIX_BATCH_SIZE,
            )

        if max_batches == 0:
            run_fix_ili(db_path, embed_dir=embed_dir, batch_size=ILI_FIX_BATCH_SIZE, max_batches=0, min_queue=1)
    finally:
        ili_scorer.close()

    if with_critic:
        print("Running Adversarial Critic (agy) on pending new_le_concept synsets...")
        adv_stats = run_adversarial_critic(db_path, embed_dir=embed_dir if embed_dir.exists() else None)
        print(f"Adversarial critic done: {adv_stats}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--batches-dir", type=Path, default=Path("batches"))
    parser.add_argument("--embed-dir", type=Path, default=Path("embeddings"))
    parser.add_argument("--se-db", type=Path, default=None, help="Path to south_estonian.db for pre-matching & verification")
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--max-batches", type=int, default=0, help="0 = run until all pending synsets are processed")
    parser.add_argument("--pos", default=None)
    parser.add_argument("--with-critic", action="store_true", help="Also run Adversarial Critic after Expand")
    args = parser.parse_args()
    start_pipeline(
        args.db, args.batches_dir, args.embed_dir, args.batch_size, args.max_batches, args.pos, args.with_critic, args.se_db
    )
