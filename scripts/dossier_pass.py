#!/usr/bin/env python3
"""Word-Dossier dictionary-first WordNet mapping pass (v3 architecture).

Pools all unmapped dictionary units (and optionally active `h1-legacy` links) by
`(lang, canonical_lemma)` into compact Word Dossiers, retrieves top EstWN+PWN candidates
locally (L1 + L2 FTS5 + L3 Voyage 512-d Matryoshka vectors) with hypernyms & EN glosses,
fetches local inflected corpus/parallel examples when bare & polysemous, and judges
15-20 dossiers per single-turn `agy` call with compact positive-only JSON.

Supports:
- Many-to-many linking (`unit_links`: one dictionary gloss/unit -> 0..N synsets).
- Prompt-budgeted dynamic batching (`max_dossiers`, `max_units`, `max_chars`).
- Lossless auto-superseding of bad `h1-legacy` links (`archived_senses` + `review_decisions`).
- Deferred global new-concept queuing (`unmatched_concepts`).
- Direct Python verification & SQLite commit (zero intermediate `batches/*.json` round-trips).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from agy_call import AGY_MODEL, BACKEND_MODELS, llm_json_with_meta
from build_ledger import DEFAULT_SE_DB
from dictionary_evidence import verified_corpus_usage, verified_evidence
from harness import (
    HARNESS_VERSION,
    LEGACY_VERSION,
    agy_model_tag,
    ensure_v2_schema,
    harness_metadata,
    record_link_event,
)
from ortho import canonical_lemmas, normalized, strip_phonetic_marks
from retrieval import HybridWordNetRetriever, SouthEstonianIndex, estwn_pos_set

DOSSIER_SCHEMA = {
    "type": "object",
    "properties": {
        "dossiers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "dossier_key": {"type": "string"},
                    "links": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "unit_id": {"type": "string"},
                                "synset_id": {"type": "string"},
                                "citation": {"type": "string"},
                                "reason": {"type": "string"},
                                "corpus_unit_id": {"type": ["string", "null"]},
                            },
                            "required": ["unit_id", "synset_id", "citation", "reason"],
                        },
                    },
                    "unmatched": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "unit_id": {"type": "string"},
                                "pos": {"type": "string", "enum": ["n", "v", "a", "b"]},
                                "definition_et": {"type": "string"},
                                "citation": {"type": "string"},
                                "reason": {"type": "string"},
                            },
                            "required": ["unit_id", "pos", "definition_et", "citation", "reason"],
                        },
                    },
                    "skips": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "unit_id": {"type": "string"},
                                "decision": {"type": "string", "enum": ["ambiguous", "not_lexical", "no_match"]},
                                "reason": {"type": "string"},
                            },
                            "required": ["unit_id", "decision", "reason"],
                        },
                    },
                    "legacy_verdicts": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "sense_id": {"type": "integer"},
                                "action": {"type": "string", "enum": ["confirm", "supersede"]},
                                "replacement_synset_id": {"type": ["string", "null"]},
                                "reason": {"type": "string"},
                            },
                            "required": ["sense_id", "action", "reason"],
                        },
                    },
                },
                "required": ["dossier_key", "links", "unmatched", "skips"],
            },
        }
    },
    "required": ["dossiers"],
}

JudgeFn = Callable[[list[dict], str], tuple[dict, dict]]


def build_dossier_prompt(dossiers: list[dict]) -> str:
    return (
        "You are an expert South Estonian & Estonian WordNet lexicographer. "
        "Each DOSSIER pools all dictionary entries for one South Estonian (variety, lemma) with pre-fetched "
        "EstWN candidates (including hypernyms and English ILI glosses), dictionary examples, cognates, and "
        "(when needed) verified corpus examples and Ekilex definitions.\n\n"
        "RULES:\n"
        "1. Do NOT call any tools; decide solely from the supplied dossier data.\n"
        "2. For each unit_id in `units`, output ONLY what applies (omit rejected candidates!):\n"
        "   - `links`: Exact conceptual equivalents (`eq_synonym`) from `candidates`. One `unit_id` MAY have "
        "MULTIPLE links if the dictionary sense genuinely covers multiple EstWN synsets. Reject hypernyms, "
        "hyponyms, and false friends (e.g. vro 'lind'=flight, not bird). Copy a verbatim distinguishing span "
        "from the unit's gloss, dictionary example, or corpus quote into `citation` (if using a corpus quote, "
        "also set `corpus_unit_id`, otherwise set `corpus_unit_id` to null). Give a 1-sentence `reason`.\n"
        "   - `unmatched`: ONLY if a unit clearly attests a genuine lexical concept missing from `candidates` "
        "(e.g. regional/kinship/cultural term like 'isapoolne vanaonu' where EstWN only has broader 'vanaonu'). "
        "Give `pos` (n/v/a/b), concise `definition_et`, verbatim `citation`, and `reason`. Never put bare "
        "ambiguous single-word glosses or closed-class function words in `unmatched`.\n"
        "   - `skips`: If a unit yielded no links and is not a clear new concept, record `ambiguous` (competing "
        "senses not distinguishable from the evidence), `not_lexical` (grammar/affix/UI/cross-ref), or `no_match`.\n"
        "3. BARE POLYSEMOUS RULE: Use pooled sibling entries across dictionaries, POS, cognates, and corpus "
        "examples to disambiguate. You MAY link a bare gloss when competing EstWN synsets are clearly "
        "non-competing (e.g. acronym 'ISA' computer architecture vs 'isa' father), but mark genuinely "
        "ambiguous bare polysemes with zero disambiguating context (e.g. 'palk'=log vs salary) as `ambiguous`.\n"
        "4. LEGACY AUDIT: If `legacy_links` is present, return one `legacy_verdicts` entry per `sense_id`: "
        "`confirm` if the existing `h1-legacy` synset is an exact match supported by the dossier, or `supersede` "
        "if it is wrong/unsupported (optionally setting `replacement_synset_id` from `candidates`, else null). "
        "If no `legacy_links`, return an empty `legacy_verdicts` list `[]`.\n"
        "5. Return exactly one dossier object per input `dossier_key`. Return strict JSON.\n\n"
        + json.dumps(dossiers, ensure_ascii=False, separators=(",", ":"))
    )


def make_dossier_judge(backend: str = "agy") -> JudgeFn:
    def _judge(dossiers: list[dict], model: str) -> tuple[dict, dict]:
        return llm_json_with_meta(build_dossier_prompt(dossiers), DOSSIER_SCHEMA, model=model, backend=backend)
    return _judge


def agy_dossier_judge(dossiers: list[dict], model: str = AGY_MODEL) -> tuple[dict, dict]:
    return llm_json_with_meta(build_dossier_prompt(dossiers), DOSSIER_SCHEMA, model=model, backend="agy")


def _select_dossier_keys(
    conn: sqlite3.Connection,
    *,
    lang: str | None,
    source: str | None,
    unit_kind: str,
    review_legacy: bool,
    limit: int,
    dossier_keys: list[str] | None = None,
) -> list[tuple[str, str]]:
    if dossier_keys:
        out: list[tuple[str, str]] = []
        for dk in dossier_keys:
            l, _, lem = dk.partition(":")
            if l and lem:
                out.append((l, lem))
        return out[:limit]

    clauses = ["l.canonical_lemma IS NOT NULL", "l.canonical_lemma != ''"]
    params: list = [LEGACY_VERSION, HARNESS_VERSION]
    if review_legacy:
        cte = """
            WITH legacy_lemmas AS MATERIALIZED (
                SELECT DISTINCT ls.lang, ls.lemma
                FROM lewn_senses ls
                WHERE ls.harness_version = ? AND ls.link_status = 'active'
                  AND (ls.confirmed_harness IS NULL OR ls.confirmed_harness != ?)
            )
        """
        join_sql = "JOIN legacy_lemmas ll ON ll.lang = l.lang AND ll.lemma = l.canonical_lemma"
    else:
        cte = """
            WITH legacy_entries AS MATERIALIZED (
                SELECT DISTINCT ls.lang, ev.entry_id
                FROM lewn_senses ls
                JOIN sense_evidence ev ON ev.sense_id = ls.id
                WHERE ls.harness_version = ? AND ls.link_status = 'active'
                  AND (ls.confirmed_harness IS NULL OR ls.confirmed_harness != ?)
            )
        """
        join_sql = "LEFT JOIN legacy_entries le ON le.lang = l.lang AND le.entry_id = l.entry_id"
        clauses.append("l.status = 'unmapped'")
        clauses.append("l.unit_kind = ?")
        clauses.append("le.entry_id IS NULL")
        params.append(unit_kind)
    if lang:
        clauses.append("l.lang = ?")
        params.append(lang)
    if source:
        clauses.append("l.source_slug = ?")
        params.append(source)

    sql = f"""
        {cte}
        SELECT l.lang, l.canonical_lemma, MAX(l.freq) AS max_freq
        FROM dict_sense_ledger l
        {join_sql}
        WHERE {' AND '.join(clauses)}
        GROUP BY l.lang, l.canonical_lemma
        ORDER BY max_freq DESC, l.lang, l.canonical_lemma
        LIMIT ?
    """
    params.append(limit)
    return [(r[0], r[1]) for r in conn.execute(sql, params).fetchall()]


def build_dossier(
    conn: sqlite3.Connection,
    se_idx: SouthEstonianIndex,
    retriever: HybridWordNetRetriever,
    lang: str,
    lemma: str,
    *,
    unit_kind: str = "sense",
    review_legacy: bool = False,
    ekilex_lookup: Callable[[str], list[dict]] | None = None,
    max_units_per_dossier: int = 12,
    top_k_per_unit: int = 8,
) -> dict | None:
    """Assemble one compact Word Dossier for `(lang, canonical_lemma)`."""
    if review_legacy:
        rows = conn.execute(
            """SELECT unit_id, entry_id, source_slug, lang, headword, pos, sense_key, unit_kind,
                      target_lang, glosses_et, example_text, status, freq
               FROM dict_sense_ledger
               WHERE lang=? AND canonical_lemma=? AND status IN ('unmapped','mapped_pass1','entry_linked_sense_unknown')
                 AND unit_kind IN ('sense','mwe')
               ORDER BY CASE status WHEN 'mapped_pass1' THEN 0 WHEN 'entry_linked_sense_unknown' THEN 1 ELSE 2 END,
                        unit_id
               LIMIT ?""",
            (lang, lemma, max_units_per_dossier),
        ).fetchall()
    else:
        rows = conn.execute(
            """SELECT unit_id, entry_id, source_slug, lang, headword, pos, sense_key, unit_kind,
                      target_lang, glosses_et, example_text, status, freq
               FROM dict_sense_ledger
               WHERE lang=? AND canonical_lemma=? AND status='unmapped' AND unit_kind=?
               ORDER BY CASE source_slug
                   WHEN 'eki_ems_dictionary' THEN 0
                   WHEN 'eki_mulgi_dictionary' THEN 1
                   WHEN 'eki_seto_dictionary' THEN 1
                   WHEN 'voru_dialect_dictionary_2011_vro' THEN 1
                   WHEN 'synaq' THEN 2
                   ELSE 3 END, unit_id
               LIMIT ?""",
            (lang, lemma, unit_kind, max_units_per_dossier),
        ).fetchall()
    if not rows:
        return None

    # Fetch existing active senses (especially h1-legacy links for this dossier)
    legacy_rows = conn.execute(
        """SELECT id, synset_id, entry_id, source_slug, dictionary_evidence, harness_version, confirmed_harness
           FROM lewn_senses
           WHERE lang=? AND lemma=? AND link_status='active' AND layer='dict_core'""",
        (lang, lemma),
    ).fetchall()
    legacy_links = []
    existing_sids: list[str] = []
    for s_id, sid, eid, src, dev_json, hvers, chvers in legacy_rows:
        existing_sids.append(sid)
        if review_legacy and hvers == LEGACY_VERSION and chvers != HARNESS_VERSION:
            meta = retriever.hydrate_synset(sid)
            legacy_links.append({
                "sense_id": s_id,
                "synset_id": sid,
                "entry_id": eid,
                "source_slug": src,
                "synset_lemmas": meta.get("lemmas", ""),
                "synset_def_et": meta.get("def_et", ""),
            })

    units_payload: list[dict] = []
    unit_meta_internal: dict[str, dict] = {}
    cand_pool: dict[str, dict] = {}
    reserved_sids: set[str] = set()
    all_forms: set[str] = {f.lower() for f in canonical_lemmas(lemma, lang=lang) if f}
    has_any_dict_example = False
    bare_polysemous = False
    ekilex_context: dict[str, list[dict]] = {}

    for r in rows:
        uid, eid, src, u_lang, hw, pos, skey, ukind, tlang, gj, ex_txt, st, freq = r
        glosses = json.loads(gj)
        unit_dict = {
            "unit_id": uid,
            "entry_id": eid,
            "source_slug": src,
            "lang": u_lang,
            "headword": hw,
            "pos": pos,
            "sense_key": skey,
            "unit_kind": ukind,
            "target_lang": tlang,
            "glosses": glosses,
            "example_text": ex_txt or "",
            "status": st,
        }
        ev, examples = se_idx.unit_evidence_and_examples(unit_dict)
        if ev is None:
            continue
        if examples:
            has_any_dict_example = True

        rowid = se_idx.rowid_for(eid, u_lang, src)
        vec = se_idx.entry_def_vectors(rowid, tlang, glosses) if rowid else None
        cognates = se_idx.cognates_for(rowid) if rowid else []
        if rowid:
            all_forms |= se_idx.inflected_forms(rowid, hw, u_lang)

        cands = retriever.candidates_for_unit(
            unit_dict, query_vec=vec, existing_synsets=existing_sids if review_legacy else None, top_k=top_k_per_unit
        )
        exact_hits = [c for c in cands if "L1_exact" in c["matched_by"] or "L1_en_lemma" in c["matched_by"]]
        if len(glosses) == 1 and len(glosses[0].split()) == 1 and not examples and len(exact_hits) > 1:
            bare_polysemous = True
            if ekilex_lookup and tlang == "et" and glosses[0] not in ekilex_context:
                ekilex_context[glosses[0]] = ekilex_lookup(glosses[0])

        for rank, c in enumerate(cands):
            if rank < 2:
                reserved_sids.add(c["synset_id"])
            prev = cand_pool.get(c["synset_id"])
            if prev is None or c["score"] > prev["score"]:
                cand_pool[c["synset_id"]] = c

        u_out: dict = {
            "unit_id": uid,
            "src": src,
            "glosses": glosses,
        }
        if tlang != "et":
            u_out["gloss_lang"] = tlang
        if pos:
            u_out["pos"] = pos
        if skey:
            u_out["sense"] = skey
        if hw != lemma:
            u_out["raw_hw"] = hw
        if examples:
            u_out["examples"] = examples[:3]
        if cognates:
            u_out["cognates"] = cognates
        units_payload.append(u_out)
        unit_meta_internal[uid] = {
            **unit_dict,
            "evidence": ev,
            "examples": examples,
            "rowid": rowid,
            "top_score": cands[0]["score"] if cands else 0.0,
            "exact_count": len(exact_hits),
        }

    if not units_payload:
        return None

    # Local zero-token inflected corpus lookup ONLY if bare & polysemous with no dictionary examples
    corpus_examples: list[dict] = []
    if bare_polysemous and not has_any_dict_example:
        corpus_examples = se_idx.local_corpus_examples(lang, lemma, all_forms, limit=4)

    # Deduplicated candidate list: reserve top-2 per unit so polysemous glosses are never truncated out,
    # and scale cap dynamically with dossier size.
    cand_cap = min(36, max(18, len(units_payload) * 4))
    all_sorted = sorted(cand_pool.values(), key=lambda c: (-c["score"], c["synset_id"]))
    reserved_list = [c for c in all_sorted if c["synset_id"] in reserved_sids]
    extra_list = [c for c in all_sorted if c["synset_id"] not in reserved_sids]
    sorted_cands = (reserved_list + extra_list)[:cand_cap]

    dossier_key = f"{lang}:{lemma}"
    prompt_view: dict = {
        "dossier_key": dossier_key,
        "lang": lang,
        "lemma": lemma,
        "units": units_payload,
        "candidates": sorted_cands,
    }
    if corpus_examples:
        prompt_view["corpus_examples"] = [
            {"corpus_unit_id": c["unit_id"], "quote": c["quote"], **({"et": c["human_translations_et"]} if c.get("human_translations_et") else {})}
            for c in corpus_examples
        ]
    if ekilex_context:
        prompt_view["ekilex_senses"] = ekilex_context
    if legacy_links:
        prompt_view["legacy_links"] = legacy_links

    return {
        "dossier_key": dossier_key,
        "lang": lang,
        "lemma": lemma,
        "prompt_view": prompt_view,
        "units": unit_meta_internal,
        "valid_synsets": {c["synset_id"] for c in sorted_cands},
        "corpus_by_id": {c["unit_id"]: c for c in corpus_examples},
        "all_forms": all_forms,
        "legacy_ids": {l["sense_id"] for l in legacy_links},
    }


def _ensure_estwn_synset(conn: sqlite3.Connection, synset_id: str) -> str | None:
    row = conn.execute("SELECT pos, ili, definition FROM estwn_synsets WHERE synset_id=?", (synset_id,)).fetchone()
    if not row:
        return None
    pos, ili, def_et = row
    def_en = ""
    if ili and conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ili_en'").fetchone():
        er = conn.execute("SELECT en_definition FROM ili_en WHERE ili=?", (ili,)).fetchone()
        if er and er[0]:
            def_en = er[0]
    ili_status = "needs_check" if not ili else "ok"
    ili_note = "missing_ili" if not ili else ""
    conn.execute(
        """INSERT OR IGNORE INTO lewn_synsets
           (synset_id, origin, layer, estwn_id, ili, pos, definition_et, definition_en,
            ili_status, ili_note, status, adversarial_status)
           VALUES (?, 'estwn_mapped', 'dict_core', ?, ?, ?, ?, ?, ?, ?, 'draft', 'n/a')""",
        (synset_id, synset_id, ili, pos, def_et or "", def_en, ili_status, ili_note),
    )
    for rel_type, target in conn.execute(
        "SELECT rel_type, target_synset FROM estwn_relations WHERE src_synset=?", (synset_id,)
    ).fetchall():
        conn.execute(
            "INSERT OR IGNORE INTO lewn_relations (src_synset, rel_type, target_synset, origin) "
            "VALUES (?, ?, ?, 'estwn_inherited')",
            (synset_id, rel_type, target),
        )
    conn.execute("UPDATE estwn_synsets SET status='mapped', updated_at=datetime('now') WHERE synset_id=?", (synset_id,))
    return pos


def _archive_sense(
    conn: sqlite3.Connection, sense_id: int, reason: str, run_id: str, replaced_by: int | None = None
) -> None:
    """Losslessly archive a superseded sense out of `lewn_senses` into `archived_senses`."""
    row = conn.execute(
        """SELECT id, synset_id, lang, lemma, raw_headword, pos, layer, source_slug, entry_id,
                  match_type, confidence, evidence_note, dictionary_evidence, verified_by,
                  harness_version, model, run_id
           FROM lewn_senses WHERE id=?""",
        (sense_id,),
    ).fetchone()
    if not row:
        return
    conn.execute(
        """INSERT INTO archived_senses
           (original_sense_id, synset_id, lang, lemma, raw_headword, pos, layer, source_slug, entry_id,
            match_type, confidence, evidence_note, dictionary_evidence, verified_by,
            harness_version, model, run_id, replaced_by_sense_id, archive_reason, archived_run_id)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (*row, replaced_by, reason[:300], run_id),
    )
    conn.execute("DELETE FROM sense_evidence WHERE sense_id=?", (sense_id,))
    conn.execute("DELETE FROM unit_links WHERE sense_id=?", (sense_id,))
    conn.execute("DELETE FROM lewn_senses WHERE id=?", (sense_id,))


def _insert_verified_sense(
    conn: sqlite3.Connection,
    *,
    synset_id: str,
    pos: str,
    lang: str,
    raw_headword: str,
    source_slug: str,
    entry_id: str,
    evidence: dict,
    citation: str,
    reason: str,
    meta: dict,
    run_id: str,
    unit_id: str,
    confidence: float = 0.85,
) -> list[int]:
    """Insert verified canonical lemma(s) (expanding short stem/inflection parens) + evidence + unit_links."""
    lemmas = canonical_lemmas(raw_headword, lang=lang)
    if not lemmas:
        return []
    full_ev = {**evidence, "citation": citation}
    sense_ids: list[int] = []
    for lem in lemmas:
        prior = conn.execute(
            "SELECT id, entry_id FROM lewn_senses WHERE synset_id=? AND lang=? AND lemma=? AND layer='dict_core'",
            (synset_id, lang, lem),
        ).fetchone()
        if prior:
            sense_id = prior[0]
            conn.execute(
                "UPDATE lewn_senses SET confirmed_harness=? WHERE id=?",
                (meta["version"], sense_id),
            )
            record_link_event(conn, sense_id, "confirmed", meta, run_id, reason[:240])
            role = "also_attested" if prior[1] != entry_id else "primary"
        else:
            cur = conn.execute(
                """INSERT INTO lewn_senses
                   (synset_id, lang, lemma, raw_headword, pos, layer, source_slug, entry_id,
                    match_type, confidence, evidence_note, dictionary_evidence, verified_by,
                    harness_version, model, prompt_hash, run_id, confirmed_harness, link_status)
                   VALUES (?, ?, ?, ?, ?, 'dict_core', ?, ?, 'eq_synonym', ?, ?, ?, 'llm_judge',
                           ?, ?, ?, ?, ?, 'active')""",
                (
                    synset_id, lang, lem, raw_headword, pos, source_slug, entry_id,
                    confidence, reason[:300], json.dumps(full_ev, ensure_ascii=False),
                    meta["version"], meta.get("model"), meta.get("prompt_hash"), run_id, meta["version"],
                ),
            )
            sense_id = cur.lastrowid
            record_link_event(conn, sense_id, "created", meta, run_id, reason[:240])
            role = "primary"
        conn.execute(
            """INSERT OR IGNORE INTO sense_evidence
               (sense_id, entry_id, source_slug, role, matched_gloss, harness_version, run_id)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (sense_id, entry_id, source_slug, role, evidence.get("dictionary_gloss"), meta["version"], run_id),
        )
        conn.execute(
            """INSERT OR IGNORE INTO unit_links (unit_id, sense_id, synset_id, citation, reason, harness_version, run_id)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (unit_id, sense_id, synset_id, citation[:240], reason[:300], meta["version"], run_id),
        )
        # Attach derived-dictionary duplicates as also_attested evidence
        for (dup_entry, dup_src) in conn.execute(
            "SELECT entry_id, source_slug FROM dict_sense_ledger WHERE note=?", (f"dup_of:{unit_id}",)
        ).fetchall():
            conn.execute(
                """INSERT OR IGNORE INTO sense_evidence
                   (sense_id, entry_id, source_slug, role, matched_gloss, harness_version, run_id)
                   VALUES (?, ?, ?, 'also_attested', ?, ?, ?)""",
                (sense_id, dup_entry, dup_src, evidence.get("dictionary_gloss"), meta["version"], run_id),
            )
        sense_ids.append(sense_id)
    return sense_ids


def _citation_is_valid(citation: str, unit_meta: dict, corpus_obj: dict | None) -> bool:
    cit = normalized(citation)
    if len(cit) < 2:
        return False
    cit_low = cit.lower()
    cit_plain = strip_phonetic_marks(cit).lower()
    texts = [
        normalized(unit_meta["evidence"].get("dictionary_gloss", "")),
        normalized(unit_meta["evidence"].get("dictionary_example", "")),
        *(normalized(g) for g in unit_meta["glosses"]),
        *(normalized(ex.get("text", "")) for ex in unit_meta.get("examples", [])),
        *(normalized(ex.get("et", "")) for ex in unit_meta.get("examples", [])),
    ]
    if corpus_obj:
        texts.append(normalized(corpus_obj.get("quote", "")))
        texts.extend(normalized(t) for t in corpus_obj.get("human_translations_et", []))
    return any(
        cit_low in t.lower() or (len(cit_plain) >= 2 and cit_plain in strip_phonetic_marks(t).lower())
        for t in texts
        if t
    )


def apply_dossier_reply(
    conn: sqlite3.Connection,
    se_idx: SouthEstonianIndex,
    dossier: dict,
    reply: dict,
    meta: dict,
    run_id: str,
    usage_json: str | None = None,
) -> dict:
    """Verify and atomically apply one judged Word Dossier reply to `lewn.db`."""
    stats = {
        "links_applied": 0,
        "links_rejected": 0,
        "unmatched_queued": 0,
        "ambiguous": 0,
        "not_lexical": 0,
        "no_match": 0,
        "legacy_confirmed": 0,
        "legacy_superseded": 0,
    }
    linked_units: dict[str, tuple[str, int]] = {}
    decided_units: set[str] = set()

    # 1. Apply positive links (supports MANY-TO-MANY: multiple synsets per unit_id!)
    for link in reply.get("links") or []:
        uid = link.get("unit_id", "")
        sid = link.get("synset_id", "")
        cit = (link.get("citation") or "").strip()
        reason = (link.get("reason") or "").strip()
        if uid not in dossier["units"] or sid not in dossier["valid_synsets"] or not reason:
            stats["links_rejected"] += 1
            continue
        um = dossier["units"][uid]
        wanted_pos = estwn_pos_set(um.get("pos"))
        syn_row = conn.execute("SELECT pos FROM estwn_synsets WHERE synset_id=?", (sid,)).fetchone()
        if not syn_row or (wanted_pos and syn_row[0] not in wanted_pos):
            stats["links_rejected"] += 1
            continue

        # Ground-truth dictionary + optional corpus verification
        ev = dict(um["evidence"])
        corpus_uid = link.get("corpus_unit_id")
        corpus_obj = dossier["corpus_by_id"].get(corpus_uid) if corpus_uid else None
        if corpus_uid and corpus_obj is None:
            stats["links_rejected"] += 1
            continue
        if corpus_obj:
            v_corp = verified_corpus_usage(
                se_idx.conn, um["lang"], um["headword"], corpus_obj["unit_id"], corpus_obj["quote"],
                allowed_forms=dossier["all_forms"],
            )
            if not v_corp:
                stats["links_rejected"] += 1
                continue
            ev["corpus_evidence"] = v_corp

        if not _citation_is_valid(cit, um, corpus_obj):
            stats["links_rejected"] += 1
            continue

        verify_payload = {
            "entry_id": um["entry_id"],
            "lang": um["lang"],
            "source_slug": um["source_slug"],
            "dictionary_gloss": ev["dictionary_gloss"],
            "dictionary_example": ev.get("dictionary_example", ""),
            "subentry_source_text": ev.get("subentry_source_text", ""),
        }
        verified = verified_evidence(se_idx.conn, verify_payload, lewn_conn=conn, dictionary_rowid=um.get("rowid"))
        if verified is None:
            stats["links_rejected"] += 1
            continue

        pos = _ensure_estwn_synset(conn, sid)
        if not pos:
            stats["links_rejected"] += 1
            continue
        raw_hw = um["headword"] if um.get("unit_kind") == "mwe" else verified[0]
        sids = _insert_verified_sense(
            conn,
            synset_id=sid,
            pos=pos,
            lang=um["lang"],
            raw_headword=raw_hw,
            source_slug=um["source_slug"],
            entry_id=um["entry_id"],
            evidence=ev,
            citation=cit,
            reason=reason,
            meta=meta,
            run_id=run_id,
            unit_id=uid,
        )
        if sids:
            linked_units.setdefault(uid, (sid, sids[0]))
            decided_units.add(uid)
            stats["links_applied"] += 1
            conn.execute(
                """INSERT INTO review_decisions
                   (run_id, dossier_key, unit_id, action, synset_id, model, harness_version, citation, note, usage_json)
                   VALUES (?, ?, ?, 'link', ?, ?, ?, ?, ?, ?)""",
                (run_id, dossier["dossier_key"], uid, sid, meta.get("model"), meta["version"], cit[:240], reason[:300], usage_json),
            )

    for uid, (first_sid, first_sense_id) in linked_units.items():
        conn.execute(
            """UPDATE dict_sense_ledger SET status='mapped_pass2', synset_id=?, sense_id=?,
               harness_version=?, run_id=?, updated_at=datetime('now') WHERE unit_id=?""",
            (first_sid, first_sense_id, meta["version"], run_id, uid),
        )

    # 2. Queue genuine unmatched concepts for deferred global clustering & minting
    for item in reply.get("unmatched") or []:
        uid = item.get("unit_id", "")
        if uid not in dossier["units"] or uid in linked_units:
            continue
        um = dossier["units"][uid]
        def_et = (item.get("definition_et") or "").strip()
        cit = (item.get("citation") or "").strip()
        reason = (item.get("reason") or "").strip()
        pos = item.get("pos", "n")
        if not def_et or not _citation_is_valid(cit, um, None):
            continue
        conn.execute(
            """INSERT OR REPLACE INTO unmatched_concepts
               (unit_id, entry_id, lang, lemma, raw_headword, source_slug, pos, glosses_json,
                definition_et, citation, evidence_json, status, model, run_id)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)""",
            (
                uid, um["entry_id"], um["lang"], dossier["lemma"], um["headword"], um["source_slug"],
                pos, json.dumps(um["glosses"], ensure_ascii=False), def_et, cit[:240],
                json.dumps(um["evidence"], ensure_ascii=False), meta.get("model"), run_id,
            ),
        )
        conn.execute(
            """UPDATE dict_sense_ledger SET status='no_match', harness_version=?, run_id=?, note=?,
               updated_at=datetime('now') WHERE unit_id=?""",
            (meta["version"], run_id, reason[:300], uid),
        )
        conn.execute(
            """INSERT INTO review_decisions
               (run_id, dossier_key, unit_id, action, model, harness_version, citation, note, usage_json)
               VALUES (?, ?, ?, 'unmatched', ?, ?, ?, ?, ?)""",
            (run_id, dossier["dossier_key"], uid, meta.get("model"), meta["version"], cit[:240], reason[:300], usage_json),
        )
        decided_units.add(uid)
        stats["unmatched_queued"] += 1

    # 3. Record explicit skips (ambiguous / not_lexical / no_match)
    for sk in reply.get("skips") or []:
        uid = sk.get("unit_id", "")
        dec = sk.get("decision", "ambiguous")
        reason = (sk.get("reason") or "").strip()
        if uid not in dossier["units"] or uid in decided_units:
            continue
        if dec not in {"ambiguous", "not_lexical", "no_match"}:
            dec = "ambiguous"
        ledger_status = "candidates_exhausted" if dec == "no_match" else dec
        conn.execute(
            """UPDATE dict_sense_ledger SET status=?, harness_version=?, run_id=?, note=?,
               updated_at=datetime('now') WHERE unit_id=? AND status='unmapped'""",
            (ledger_status, meta["version"], run_id, reason[:300], uid),
        )
        conn.execute(
            """INSERT INTO review_decisions
               (run_id, dossier_key, unit_id, action, model, harness_version, note, usage_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (run_id, dossier["dossier_key"], uid, dec, meta.get("model"), meta["version"], reason[:300], usage_json),
        )
        decided_units.add(uid)
        stats[dec] += 1

    # 4. Handle h1-legacy audit verdicts (confirm or lossless auto-supersede!)
    for lv in reply.get("legacy_verdicts") or []:
        s_id = lv.get("sense_id")
        action = lv.get("action")
        reason = (lv.get("reason") or "").strip()
        if s_id not in dossier["legacy_ids"]:
            continue
        old_row = conn.execute("SELECT synset_id, entry_id FROM lewn_senses WHERE id=?", (s_id,)).fetchone()
        if not old_row:
            continue
        old_sid = old_row[0]
        if action == "confirm":
            conn.execute("UPDATE lewn_senses SET confirmed_harness=? WHERE id=?", (meta["version"], s_id))
            record_link_event(conn, s_id, "confirmed", meta, run_id, reason[:240])
            conn.execute(
                """INSERT INTO review_decisions
                   (run_id, dossier_key, action, synset_id, old_synset_id, model, harness_version, note, usage_json)
                   VALUES (?, ?, 'legacy_confirm', ?, ?, ?, ?, ?, ?)""",
                (run_id, dossier["dossier_key"], old_sid, old_sid, meta.get("model"), meta["version"], reason[:300], usage_json),
            )
            stats["legacy_confirmed"] += 1
        elif action == "supersede":
            repl_sid = lv.get("replacement_synset_id")
            repl_sense_id = None
            if repl_sid and repl_sid in dossier["valid_synsets"]:
                r_row = conn.execute(
                    "SELECT id FROM lewn_senses WHERE synset_id=? AND lang=? AND lemma=? AND layer='dict_core'",
                    (repl_sid, dossier["lang"], dossier["lemma"]),
                ).fetchone()
                if r_row:
                    repl_sense_id = r_row[0]
            _archive_sense(conn, s_id, f"superseded by {meta['version']}: {reason}", run_id, replaced_by=repl_sense_id)
            conn.execute(
                """INSERT INTO review_decisions
                   (run_id, dossier_key, action, synset_id, old_synset_id, model, harness_version, note, usage_json)
                   VALUES (?, ?, 'legacy_supersede', ?, ?, ?, ?, ?, ?)""",
                (run_id, dossier["dossier_key"], repl_sid, old_sid, meta.get("model"), meta["version"], reason[:300], usage_json),
            )
            stats["legacy_superseded"] += 1

    return stats


def _pack_dossier_batches(
    dossiers: list[dict],
    *,
    max_dossiers: int = 15,
    max_units: int = 40,
    max_chars: int = 45_000,
) -> list[list[dict]]:
    """Pack dossiers into prompt-budgeted batches so polysemous legacy words stay fast."""
    batches: list[list[dict]] = []
    cur: list[dict] = []
    cur_units = 0
    cur_chars = 0
    for d in dossiers:
        d_units = len(d["units"])
        d_chars = len(json.dumps(d["prompt_view"], ensure_ascii=False))
        if cur and (
            len(cur) >= max_dossiers
            or cur_units + d_units > max_units
            or cur_chars + d_chars > max_chars
        ):
            batches.append(cur)
            cur = []
            cur_units = 0
            cur_chars = 0
        cur.append(d)
        cur_units += d_units
        cur_chars += d_chars
    if cur:
        batches.append(cur)
    return batches


def run_dossier_pass(
    db_path: Path,
    se_db_path: Path = DEFAULT_SE_DB,
    *,
    embed_dir: Path | None = Path("embeddings"),
    lang: str | None = None,
    source: str | None = None,
    unit_kind: str = "sense",
    review_legacy: bool = False,
    limit: int = 100,
    batch_size: int = 15,
    model: str | None = None,
    backend: str = "agy",
    judge_fn: JudgeFn | None = None,
    ekilex_lookup: Callable[[str], list[dict]] | None = None,
    dossier_keys: list[str] | None = None,
) -> dict:
    """Run the batched Word-Dossier pass with local 3-layer retrieval."""
    conn = sqlite3.connect(db_path)
    ensure_v2_schema(conn)
    se_idx = SouthEstonianIndex(se_db_path)
    retriever = HybridWordNetRetriever(conn, embed_dir=embed_dir if embed_dir and embed_dir.exists() else None)
    run_id = ("legacy_" if review_legacy else "dossier_") + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")

    model_name = model or BACKEND_MODELS[backend]
    judge = judge_fn or make_dossier_judge(backend)

    keys = _select_dossier_keys(
        conn,
        lang=lang,
        source=source,
        unit_kind=unit_kind,
        review_legacy=review_legacy,
        limit=limit,
        dossier_keys=dossier_keys,
    )
    dossiers: list[dict] = []
    for d_lang, d_lem in keys:
        d = build_dossier(
            conn, se_idx, retriever, d_lang, d_lem,
            unit_kind=unit_kind, review_legacy=review_legacy, ekilex_lookup=ekilex_lookup,
        )
        if d:
            dossiers.append(d)

    totals = {
        "run_id": run_id,
        "model": model_name,
        "dossiers_selected": len(keys),
        "dossiers_built": len(dossiers),
        "llm_calls": 0,
        "tokens": {"input": 0, "output": 0, "thinking": 0, "cache_read": 0, "total": 0},
        "elapsed_s": 0.0,
        "links_applied": 0,
        "links_rejected": 0,
        "unmatched_queued": 0,
        "ambiguous": 0,
        "not_lexical": 0,
        "no_match": 0,
        "legacy_confirmed": 0,
        "legacy_superseded": 0,
    }

    if dossiers:
        model_tag = f"{backend}:{model_name}" if backend != "agy" else agy_model_tag(model_name)
        meta = harness_metadata(model_tag, DOSSIER_SCHEMA, build_dossier_prompt, version=HARNESS_VERSION)
        for chunk in _pack_dossier_batches(dossiers, max_dossiers=batch_size):
            payload, call_meta = judge([d["prompt_view"] for d in chunk], model_name)
            totals["llm_calls"] += 1
            totals["elapsed_s"] = round(totals["elapsed_s"] + float(call_meta.get("elapsed_s") or 0.0), 2)
            usage = call_meta.get("usage") or {}
            for k_src, k_dst in (
                ("input_tokens", "input"),
                ("output_tokens", "output"),
                ("thinking_tokens", "thinking"),
                ("cache_read_tokens", "cache_read"),
                ("total_tokens", "total"),
            ):
                totals["tokens"][k_dst] += int(usage.get(k_src) or 0)
            usage_str = json.dumps(usage, ensure_ascii=False) if usage else None

            replies_by_key = {
                r.get("dossier_key"): r for r in (payload.get("dossiers") or []) if isinstance(r, dict)
            }
            for idx_in_chunk, d in enumerate(chunk):
                rep = replies_by_key.get(d["dossier_key"])
                if not rep:
                    continue
                d_stats = apply_dossier_reply(
                    conn, se_idx, d, rep, meta, run_id, usage_json=usage_str if idx_in_chunk == 0 else None
                )
                for k, v in d_stats.items():
                    totals[k] += v
            conn.commit()

    se_idx.close()
    conn.close()
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--se-db", type=Path, default=DEFAULT_SE_DB)
    parser.add_argument("--embed-dir", type=Path, default=Path("embeddings"))
    parser.add_argument("--lang")
    parser.add_argument("--source")
    parser.add_argument("--kind", choices=["sense", "mwe"], default="sense")
    parser.add_argument("--review-legacy", action="store_true")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=15)
    parser.add_argument("--backend", choices=BACKEND_MODELS, default="agy")
    parser.add_argument("--model", default=None)
    parser.add_argument("--ekilex-cache", type=Path, default=Path("output/ekilex_context.sqlite"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    args = parser.parse_args()

    ekilex_lookup = None
    from ekilex_context import cached_lookup
    from embed_estwn import load_env_key

    key = load_env_key(args.env_file, "EKILEX_API_KEY")
    if key:
        ekilex_lookup = cached_lookup(args.ekilex_cache, key)

    print(
        json.dumps(
            run_dossier_pass(
                args.db,
                args.se_db,
                embed_dir=args.embed_dir,
                lang=args.lang,
                source=args.source,
                unit_kind=args.kind,
                review_legacy=args.review_legacy,
                limit=args.limit,
                batch_size=args.batch_size,
                model=args.model,
                backend=args.backend,
                ekilex_lookup=ekilex_lookup,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
