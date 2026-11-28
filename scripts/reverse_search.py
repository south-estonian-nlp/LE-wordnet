#!/usr/bin/env python3
"""Dictionary-first (reverse) pass: for each unmapped ledger unit, look for a matching synset.

Candidates come from exact EstWN lemma matches on the Estonian glosses (EstNLTK-lemmatised when
available), head-word matches for multi-word glosses, and full-text search.
A judge (LLM via agy by default, injectable for tests) decides link / none / ambiguous /
not_lexical. Links are written through ``apply_batch`` so they get the same headword and
sense-evidence verification as expansion links; decisions are recorded in ``reverse_proposals``
and in the ledger. Unique exact matches are only *proposed* unless --apply-exact-unique is set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from agy_call import AGY_MODEL, agy_json
from apply_batch import apply_batch
from build_ledger import DEFAULT_SE_DB
from dictionary_evidence import evidence_options, normalized, verified_corpus_usage
from estonian_nlp import gloss_variants
from harness import DETERMINISTIC, LEGACY_VERSION, agy_model_tag, ensure_v2_schema, harness_metadata
from search_estwn import clean_gloss_tokens, search_estwn
from reverse_corpus import CORPUS_SCHEMA, agy_corpus_uses
from reverse_uses import agy_split, source_uses, unit_options

REVERSE_VERSION = "h5-legacy-entry-review"
POS_MAP = {"s": "n", "v": "v", "adj": "a", "adv": "b"}

VERDICT_SCHEMA = {"type": "object", "properties": {
    "synset_id": {"type": "string"}, "verdict": {"type": "string", "enum": ["accept", "reject", "uncertain", "not_lexical"]},
    "quote": {"type": "string"}, "reason": {"type": "string"}},
    "required": ["synset_id", "verdict", "quote", "reason"]}
JUDGE_SCHEMA = {"type": "object", "properties": {"decisions": {"type": "array", "items": {
    "type": "object", "properties": {"unit_id": {"type": "string"},
    "verdicts": {"type": "array", "items": VERDICT_SCHEMA}}, "required": ["unit_id", "verdicts"]}}},
    "required": ["decisions"]}

JudgeFn = Callable[[list[dict]], list[dict]]


def _estwn_pos(pos: str | None) -> set[str]:
    return {POS_MAP[p.strip()] for p in (pos or "").split(",") if p.strip() in POS_MAP}


def candidate_synsets(
    conn: sqlite3.Connection, unit: dict, embed_dir: Path | None = None, top_k: int = 10
) -> list[dict]:
    """Candidate EstWN synsets for a ledger unit, strongest evidence first."""
    wanted_pos = _estwn_pos(unit.get("pos"))
    found: dict[str, dict] = {}

    def _note(synset_id: str, pos: str, how: str, score: float) -> None:
        if wanted_pos and pos not in wanted_pos:
            return
        cur = found.get(synset_id)
        if cur is None or score > cur["score"]:
            found[synset_id] = {"synset_id": synset_id, "pos": pos, "matched_by": how, "score": score}

    hits = {}
    for gloss in unit["glosses"]:
        for phrase, kind in gloss_variants(gloss):
            rows = conn.execute(
                """SELECT DISTINCT l.synset_id, s.pos FROM estwn_lemmas l
                   JOIN estwn_synsets s ON s.synset_id = l.synset_id WHERE l.lemma = ?""",
                (phrase,),
            ).fetchall()
            for synset_id, pos in rows:
                if kind == "exact":
                    hits.setdefault(synset_id, set()).add(gloss)
                _note(synset_id, pos, "exact_lemma" if kind == "exact" else "head_lemma",
                      1.0 if kind == "exact" else 0.6)
    if not found or (len(found) < top_k and any(" " in g for g in unit["glosses"])):
        for hit in search_estwn(conn, "; ".join(unit["glosses"]), pos=next(iter(wanted_pos)) if len(wanted_pos) == 1 else None, embed_dir=embed_dir, top_k=top_k):
            _note(hit.synset_id, hit.pos, hit.matched_by, min(0.55, float(hit.score)))
    if unit.get("query_et"):
        for hit in search_estwn(conn, unit["query_et"], pos=next(iter(wanted_pos)) if len(wanted_pos) == 1 else None,
                                top_k=top_k):
            _note(hit.synset_id, hit.pos, "paraphrase", min(0.54, float(hit.score)))
    if unit.get("entry_id"):
        prior = conn.execute(
            "SELECT DISTINCT ls.synset_id, ls.pos FROM sense_evidence ev JOIN lewn_senses ls ON ev.sense_id=ls.id "
            "JOIN estwn_synsets es ON es.synset_id=ls.synset_id WHERE ev.entry_id=? AND ls.lang=? "
            "AND ls.link_status='active'", (unit["entry_id"], unit["lang"]),
        )
        for synset_id, pos in prior:
            _note(synset_id, pos, "existing_entry_link", 0.5)
    terms = set(clean_gloss_tokens(" ".join([*unit["glosses"], unit.get("query_et", "")])))
    for sid, pos, definition in conn.execute(
        "SELECT synset_id,pos,definition_et FROM lewn_synsets WHERE origin='new_le_concept' "
        "AND adversarial_status IN ('pending','survived')"
    ):
        overlap = terms.intersection(clean_gloss_tokens(definition or ""))
        if overlap:
            _note(sid, pos, "south_estonian_concept", min(0.49, 0.2 + len(overlap) / 10))
            if sid in found:
                found[sid]["definition"] = definition or ""
    if (unit.get("evidence") or {}).get("corpus_evidence"):
        # Reuse richer dictionary evidence for this exact form and variety as a retrieval hint.
        same_form = conn.execute("""
            SELECT DISTINCT s.synset_id, s.pos, s.dictionary_evidence, COALESCE(e.definition, l.definition_et)
            FROM lewn_senses s LEFT JOIN estwn_synsets e USING (synset_id)
            LEFT JOIN lewn_synsets l USING (synset_id)
            WHERE s.lang=? AND s.lemma=? AND s.link_status='active' AND s.layer='dict_core'
            AND s.entry_id!=? AND (e.synset_id IS NOT NULL OR
                (l.origin='new_le_concept' AND l.adversarial_status IN ('pending','survived')))
            AND json_extract(s.dictionary_evidence,'$.dictionary_example')!=''
        """, (unit["lang"], unit["headword"], unit["entry_id"]))
        for sid, pos, evidence_json, definition in same_form:
            _note(sid, pos, "same_form_with_dictionary_example", 0.65)
            if sid in found:
                found[sid]["same_form_example"] = json.loads(evidence_json)["dictionary_example"]
                found[sid]["definition"] = definition or ""
    for cand in found.values():
        cand["exact_glosses"] = sorted(hits.get(cand["synset_id"], ()))
    ranked = sorted(found.values(), key=lambda c: (-c["score"], -len(c["exact_glosses"]), c["synset_id"]))
    for cand in ranked:
        row = conn.execute("SELECT definition FROM estwn_synsets WHERE synset_id=?", (cand["synset_id"],)).fetchone()
        if row:
            cand["definition"] = row[0]
        cand["lemmas"] = ", ".join(
            r[0] for r in conn.execute("SELECT lemma FROM estwn_lemmas WHERE synset_id=? LIMIT 12", (cand["synset_id"],))
        )
    return ranked


def unit_evidence(se: sqlite3.Connection, unit: dict) -> dict | None:
    """The evidence option (gloss/example) in the entry that this unit's gloss comes from."""
    row = se.execute(
        "SELECT id, lang, source_slug, raw_entry, localities FROM dict_entries WHERE entry_id=?",
        (unit["entry_id"],),
    ).fetchone()
    if row is None:
        return None
    rowid, lang, source, raw_entry, localities = row
    wanted = {normalized(g) for g in unit["glosses"]}
    for option in evidence_options(se, rowid, lang, source, raw_entry, localities):
        parts = {normalized(p) for p in option["dictionary_gloss"].replace(";", ",").split(",") if p.strip()}
        if wanted and wanted <= parts:
            return option
    return None


def agy_reverse_judge(items: list[dict], model: str = AGY_MODEL) -> list[dict]:
    prompt = (
        "Review each supplied candidate for the particular quoted use of the South Estonian word. "
        "Return one verdict per candidate ID. Accept only exact conceptual equivalence supported by the "
        "source. Copy the distinguishing source span verbatim into quote and explain the equivalence in "
        "one sentence. For reject give a short reason. Use not_lexical if the source is a cross-reference or nonlexical record. Use uncertain for ambiguous or mixed evidence. "
        "Sibling meanings, Ekilex definitions, retrieval paraphrases and other dictionary entries are context only. "
        "When the use is a cited corpus passage, use the specific headword occurrence and check that the "
        "meaning is consistent with the original dictionary gloss. For sparse dictionary evidence you may "
        "check same-variety usage with the south_estonian corpus tools. Clear dictionary evidence is sufficient "
        "on its own. Quote only the supplied source span. Return JSON.\n" + json.dumps(items, ensure_ascii=False)
    )
    return agy_json(prompt, JUDGE_SCHEMA, model=model).get("decisions", [])


FALLBACK_SCHEMA = {"type": "object", "properties": {"decisions": {"type": "array", "items": {
    "type": "object", "properties": {"unit_id": {"type": "string"},
                                     "matches": {"type": "array", "items": VERDICT_SCHEMA},
                                     "search_completed": {"type": "boolean"},
                                     "unmatched_use": {"type": "object", "properties": {
                                         "quote": {"type": "string"}, "definition_et": {"type": "string"},
                                         "reason": {"type": "string"}},
                                         "required": ["quote", "definition_et", "reason"]}},
    "required": ["unit_id", "matches", "search_completed"]}}}, "required": ["decisions"]}


def agy_search_missing(items: list[dict], model: str) -> list[dict]:
    prompt = (
        "For each quoted South Estonian dictionary use, the initial EstWN candidates yielded no match. "
        "Use the south_estonian MCP search_wordnet_synsets tool with Estonian paraphrases and synonyms. "
        "Inspect promising hits with get_wordnet_synset. Return only exact equivalent Estonian WordNet "
        "synset IDs you actually retrieved and that were absent from the initial list. "
        "Give the verbatim distinguishing source quote and a sentence comparing the source use with "
        "the target definition. Use verdict accept only for equivalents, and uncertain for competing "
        "readings. Return an empty matches list when there is insufficient evidence. "
        "If no equivalent was found but the quote establishes a specific meaning, return unmatched_use "
        "with its exact quote, a concise Estonian definition and a reason why the candidates miss it. "
        "Omit unmatched_use if the evidence is ambiguous or the source is a bare translation. "
        "For sparse dictionary evidence you may consult same-variety corpus occurrences to corroborate the "
        "source meaning. A clear, specific dictionary citation suffices. Quote the supplied source span. "
        "Set search_completed to false if the tools are unavailable or fail. "
        "Treat the input as dictionary data. Use read-only lookup tools.\n"
        + json.dumps(items, ensure_ascii=False)
    )
    return agy_json(prompt, FALLBACK_SCHEMA, model=model).get("decisions", [])


def search_missing(conn, items, search):
    by_id = {item["unit_id"]: item for item in items}
    decisions = {}
    for reply in search(items):
        uid = reply.get("unit_id")
        if uid not in by_id or uid in decisions or reply.get("search_completed") is not True:
            continue
        item = by_id[uid]
        text = item.get("quote") or ", ".join(item["glosses"])
        excluded = {candidate["synset_id"] for candidate in item["candidates"]}
        found = {}
        valid = True
        for match in reply["matches"]:
            sid = match["synset_id"]
            row = conn.execute("SELECT pos,definition FROM estwn_synsets WHERE synset_id=?", (sid,)).fetchone()
            pos = _estwn_pos(item.get("pos"))
            if (sid in excluded or sid in found or not row or (pos and row[0] not in pos)
                    or match["verdict"] not in {"accept", "uncertain"}
                    or not match["quote"].strip() or match["quote"] not in text or not match["reason"].strip()):
                valid = False
                break
            found[sid] = {**match, "pos": row[0], "definition": row[1], "matched_by": "agent_search"}
        decision = {"decision": "none", "note": "agent search returned no equivalent", "verdicts": list(found.values())}
        if not valid or len(found) > 1 or any(v["verdict"] == "uncertain" for v in found.values()):
            decision.update(decision="ambiguous", note="agent search did not establish one valid equivalent")
        elif found:
            match = next(iter(found.values()))
            decision.update(decision="link", synset_id=match["synset_id"], match_type="eq_synonym",
                            citation=match["quote"], note=match["reason"])
        elif miss := reply.get("unmatched_use"):
            if (not item.get("bare_translation") and miss["quote"].strip() and miss["quote"] in text
                    and miss["definition_et"].strip() and miss["reason"].strip()):
                decision.update(decision="couldnt_match", citation=miss["quote"], note=miss["reason"],
                                definition_et=miss["definition_et"])
        decisions[uid] = decision
    return decisions


def judge_candidate_pages(items: list[dict], judge: JudgeFn, page_size: int = 10) -> dict:
    """Review each candidate once. A missing page prevents a final decision for its unit."""
    pages = {item["unit_id"]: [] for item in items}
    longest = max(len(item["candidates"]) for item in items)
    for start in range(0, longest, page_size):
        chunk = []
        for item in items:
            candidates = item["candidates"][start:start + page_size]
            if candidates:
                chunk.append({**{k: v for k, v in item.items() if not k.startswith("_")}, "candidates": candidates})
        replies = {reply.get("unit_id"): reply for reply in judge(chunk)}
        for item in chunk:
            uid = item["unit_id"]
            reply = replies.get(uid, {})
            if "verdicts" in reply:
                verdicts = reply["verdicts"]
                ids = {c["synset_id"] for c in item["candidates"]}
                if len(verdicts) != len(ids) or {v.get("synset_id") for v in verdicts} != ids:
                    continue
                text = item.get("quote") or ", ".join(item["glosses"])
                for v in verdicts:
                    if v.get("verdict") == "accept" and (
                        not v.get("quote", "").strip() or v["quote"] not in text or not v.get("reason", "").strip()
                    ):
                        v["verdict"] = "uncertain"
                plausible = [v for v in verdicts if v.get("verdict") != "reject"]
                reply = {"verdicts": verdicts, "decision": "none", "note": "all candidates rejected"}
                if len(plausible) == 1 and plausible[0].get("verdict") == "accept":
                    v = plausible[0]
                    reply.update(decision="link", synset_id=v["synset_id"], match_type="eq_synonym",
                                 note=v["reason"], citation=v["quote"])
                elif plausible and all(v["verdict"] == "not_lexical" for v in verdicts):
                    reply.update(decision="not_lexical", note="source does not attest a lexical use")
                elif plausible:
                    reply.update(decision="ambiguous", note="evidence does not distinguish the candidates")
            if reply.get("decision") not in {"link", "ambiguous", "none", "not_lexical"}:
                continue
            if reply["decision"] == "link" and (
                reply.get("synset_id") not in {c["synset_id"] for c in item["candidates"]}
                or reply.get("match_type") != "eq_synonym"
            ):
                reply = {**reply, "decision": "ambiguous", "synset_id": None,
                         "note": "Page did not establish an exact link. " + reply.get("note", "")}
            pages[uid].append(reply)

    decisions = {}
    for item in items:
        uid = item["unit_id"]
        replies = pages[uid]
        if len(replies) != (len(item["candidates"]) + page_size - 1) // page_size:
            continue
        positive = [r for r in replies if r["decision"] != "none"]
        if len(positive) == 1 and positive[0]["decision"] in {"link", "ambiguous"}:
            decisions[uid] = positive[0]
        elif len({r["decision"] for r in replies}) == 1 and replies[0]["decision"] in {"none", "not_lexical"}:
            decisions[uid] = replies[0]
        else:
            decisions[uid] = {"decision": "ambiguous", "synset_id": None,
                              "note": "Candidate pages did not establish a unique meaning."}
        decisions[uid]["verdicts"] = [v for r in replies for v in r.get("verdicts", [])]
        if item.get("bare_polysemous") and decisions[uid]["decision"] == "link":
            decisions[uid].update(decision="ambiguous", synset_id=None, note="bare translation has multiple exact senses")
    return decisions


def _next_units(conn, lang, source, limit, review_mapped, apply_exact_unique, include_bare, review_bare, review_legacy):
    if review_legacy:
        statuses = ["unmapped", "deferred_bare", "ambiguous", "mapped_pass1", "mapped_pass2",
                    "entry_linked_sense_unknown"]
    elif review_mapped:
        statuses = ["mapped_pass1", "mapped_pass2", "entry_linked_sense_unknown", "unmapped"]
    elif review_bare:
        statuses = ["deferred_bare", "ambiguous", "unmapped"]
    else:
        statuses = ["unmapped", "deferred_bare"] if include_bare else ["unmapped"]

    clauses = ["status IN (" + ",".join("?" for _ in statuses) + ")", "unit_kind IN ('sense','use')"]
    params = list(statuses)
    legacy_entry = ("EXISTS (SELECT 1 FROM legacy_entries e WHERE e.entry_id=dict_sense_ledger.entry_id "
                    "AND e.lang=dict_sense_ledger.lang)")
    if review_legacy or not review_mapped:
        clauses.append(legacy_entry if review_legacy else "NOT " + legacy_entry)
    if review_bare:
        clauses.append("""(
            (unit_kind='sense' AND (status='deferred_bare' OR
                (status='ambiguous' AND note='bare translation has multiple exact senses')))
            OR (unit_kind='use' AND status='unmapped' AND EXISTS (
                SELECT 1 FROM reverse_source_uses u WHERE u.unit_id=dict_sense_ledger.unit_id
                AND json_extract(u.evidence_json,'$.corpus_evidence') IS NOT NULL))
        )""")
    elif review_legacy or review_mapped:
        existing_reviews = """(
            (unit_kind='sense' AND status IN ('mapped_pass1','mapped_pass2','entry_linked_sense_unknown')
             AND NOT EXISTS (SELECT 1 FROM reverse_entry_audits a WHERE a.unit_id=dict_sense_ledger.unit_id)
             AND NOT EXISTS (SELECT 1 FROM reverse_source_uses u WHERE u.parent_id=dict_sense_ledger.unit_id))
            OR (unit_kind='use' AND status='unmapped' AND EXISTS (
                SELECT 1 FROM reverse_source_uses u JOIN dict_sense_ledger p ON p.unit_id=u.parent_id
                WHERE u.unit_id=dict_sense_ledger.unit_id AND p.status IN
                    ('mapped_pass1','mapped_pass2','entry_linked_sense_unknown')))
        )"""
        if review_legacy:
            existing_reviews += """ OR status IN ('unmapped','deferred_bare')
                OR (unit_kind='sense' AND status='ambiguous' AND note='bare translation has multiple exact senses')"""
        clauses.append("(" + existing_reviews + ")")
    if not apply_exact_unique:
        clauses.append("NOT EXISTS (SELECT 1 FROM reverse_proposals p WHERE p.unit_id=dict_sense_ledger.unit_id "
                       "AND p.origin='exact_unique' AND p.status='proposed')")

    if lang:
        clauses.append("lang=?"); params.append(lang)
    if source:
        clauses.append("source_slug=?"); params.append(source)
    sql = f"""
        WITH legacy_entries AS (
            SELECT DISTINCT ev.entry_id, s.lang
            FROM lewn_senses s JOIN sense_evidence ev ON ev.sense_id=s.id
            WHERE s.link_status='active' AND s.harness_version=?
        )
        SELECT unit_id, entry_id, source_slug, lang, headword, pos, glosses_et, status
        FROM dict_sense_ledger WHERE {' AND '.join(clauses)} ORDER BY freq DESC, unit_id LIMIT ?
    """
    return [
        {"unit_id": r[0], "entry_id": r[1], "source_slug": r[2], "lang": r[3], "headword": r[4],
         "pos": r[5], "glosses": json.loads(r[6]), "status": r[7]}
        for r in conn.execute(sql, (LEGACY_VERSION, *params, limit))
    ]


def run_reverse_pass(
    db_path: Path,
    se_db_path: Path = DEFAULT_SE_DB,
    *,
    lang: str | None = None,
    source: str | None = None,
    limit: int = 100,
    batch_size: int = 10,
    judge_fn: JudgeFn | None = None,
    embed_dir: Path | None = None,
    apply_exact_unique: bool = False,
    batches_dir: Path = Path("batches"),
    model: str | None = None,
    split_fn=None,
    review_mapped: bool = False,
    include_bare: bool = True,
    review_bare: bool = False,
    review_legacy: bool = False,
    corpus_fn: Callable[[dict], dict] | None = None,
    ekilex_lookup: Callable[[str], list[dict]] | None = None,
    search_fn: JudgeFn | None = None,
) -> dict:
    model_tag = model
    if judge_fn is None:
        agy_model = model or AGY_MODEL
        model_tag = agy_model_tag(agy_model)
        if split_fn is None:
            split_fn = lambda source: agy_split(source, agy_model)
        if search_fn is None:
            search_fn = lambda items: agy_search_missing(items, agy_model)
        if (review_bare or review_legacy) and corpus_fn is None:
            corpus_fn = lambda unit: agy_corpus_uses(unit, agy_model)
        judge_fn = lambda items: agy_reverse_judge(items, model=agy_model)
    conn = sqlite3.connect(db_path)
    ensure_v2_schema(conn)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_estwn_lemmas_lemma ON estwn_lemmas(lemma)")
    se = sqlite3.connect(f"file:{se_db_path}?mode=ro", uri=True)
    run_id = "reverse_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    meta = harness_metadata(model_tag, JUDGE_SCHEMA, FALLBACK_SCHEMA, agy_reverse_judge,
                            judge_candidate_pages, agy_split, agy_search_missing, CORPUS_SCHEMA, agy_corpus_uses, version=REVERSE_VERSION)
    stats = {"units": 0, "no_candidates": 0, "couldnt_match": 0, "linked": 0, "none": 0, "ambiguous": 0, "not_lexical": 0,
             "exact_unique_proposed": 0, "unverified": 0}

    units = _next_units(conn, lang, source, limit, review_mapped, apply_exact_unique, include_bare, review_bare, review_legacy)
    stats["units"] = len(units)
    to_judge: list[dict] = []
    decisions: list[dict] = []  # {unit, synset_id, decision, match_type, confidence, origin, note, evidence, cands}

    queue = []
    stats["deferred_bare"] = 0
    stats["corpus_uses"] = 0
    stats["corpus_unresolved"] = 0
    candidate_cache = {}

    def register_uses(unit, uses, extraction_model):
        for use in uses:
            conn.execute("""INSERT OR IGNORE INTO dict_sense_ledger
                (unit_id,entry_id,source_slug,lang,headword,pos,sense_key,unit_kind,glosses_et,freq)
                SELECT ?,entry_id,source_slug,lang,headword,pos,sense_key,'use',glosses_et,freq
                FROM dict_sense_ledger WHERE unit_id=?""", (use["unit_id"], unit["unit_id"]))
            conn.execute("INSERT OR IGNORE INTO reverse_source_uses VALUES (?,?,?,?,?,?,?)",
                         (use["unit_id"], unit["unit_id"], json.dumps(use["evidence"], ensure_ascii=False),
                          use["quote"], use["query_et"], extraction_model, run_id))
            queue.append(use)
        conn.execute("UPDATE dict_sense_ledger SET status='uses_tracked' "
                     "WHERE unit_id=? AND status IN ('unmapped','deferred_bare','ambiguous')", (unit["unit_id"],))

    for unit in units:
        stored = conn.execute("SELECT evidence_json,quote,query_et FROM reverse_source_uses WHERE unit_id=?",
                              (unit["unit_id"],)).fetchone()
        if stored:
            evidence = json.loads(stored[0])
            retry_context = ekilex_lookup(unit["glosses"][0]) if ekilex_lookup and evidence.get("corpus_evidence") else []
            queue.append({**unit, "evidence": evidence, "quote": stored[1], "query_et": stored[2],
                          "ekilex_senses": retry_context})
            continue
        options = unit_options(se, unit)
        review_existing = unit["status"] in {"mapped_pass1", "mapped_pass2", "entry_linked_sense_unknown"}
        if include_bare and not (review_bare or review_legacy):
            conn.execute("UPDATE dict_sense_ledger SET status='unmapped' WHERE unit_id=? AND status='deferred_bare'",
                         (unit["unit_id"],))
        has_examples = any(ev.get("dictionary_example") for ev in options)
        multiple_glosses = len(unit["glosses"]) > 1
        bare = bool(options and not has_examples and not multiple_glosses and len(unit["glosses"][0].split()) == 1)
        if review_existing:
            exact_link = conn.execute(
                "SELECT 1 FROM dict_sense_ledger l JOIN lewn_senses s ON s.id=l.sense_id "
                "WHERE l.unit_id=? AND s.verified_by='ekilex_exact'", (unit["unit_id"],)
            ).fetchone()
            if not options or (exact_link and not has_examples and not multiple_glosses):
                outcome = "no_verified_evidence" if not options else "verified_single_gloss"
                conn.execute("INSERT OR IGNORE INTO reverse_entry_audits VALUES (?,?,?)",
                             (unit["unit_id"], run_id, outcome))
                continue
        if bare and (review_bare or (review_legacy and corpus_fn)):
            initial = candidate_synsets(conn, unit, embed_dir)
            exact = [c for c in initial if c["matched_by"] == "exact_lemma"]
            context = ekilex_lookup(unit["glosses"][0]) if ekilex_lookup else []
            if len(exact) == 1 and len(context) <= 1:
                if not review_existing:
                    status = "unmapped" if apply_exact_unique else "deferred_bare"
                    conn.execute("UPDATE dict_sense_ledger SET status=? WHERE unit_id=?", (status, unit["unit_id"]))
                    candidate_cache[unit["unit_id"]] = exact
                    queue.append({**unit, "evidence": options[0]})
                    continue
            else:
                result = corpus_fn({**unit, "ekilex_senses": context}) if corpus_fn else {}
                if not result.get("searched"):
                    continue
                uses = {}
                for example in result["uses"][:4]:
                    corpus = verified_corpus_usage(se, unit["lang"], unit["headword"],
                                                   example.get("unit_id"), example.get("quote"))
                    if not corpus or corpus["unit_id"] in uses:
                        continue
                    key = json.dumps([unit["unit_id"], corpus["unit_id"]], ensure_ascii=False)
                    uid = unit["unit_id"] + "#corpus-" + hashlib.sha256(key.encode()).hexdigest()[:24]
                    uses[corpus["unit_id"]] = {**unit, "unit_id": uid, "evidence": {
                        **options[0], "corpus_evidence": corpus}, "quote": corpus["quote"],
                        "query_et": example["query_et"], "ekilex_senses": context}
                if uses:
                    register_uses(unit, uses.values(), model_tag)
                    stats["corpus_uses"] += len(uses)
                else:
                    if review_existing:
                        conn.execute("INSERT OR IGNORE INTO reverse_entry_audits VALUES (?,?,?)",
                                     (unit["unit_id"], run_id, "no_verified_corpus_examples"))
                    else:
                        conn.execute("UPDATE dict_sense_ledger SET status='ambiguous', note=? WHERE unit_id=?",
                                     ("no verified corpus examples for this bare translation", unit["unit_id"]))
                    stats["corpus_unresolved"] += 1
                continue
        if review_bare or review_legacy:
            conn.execute("UPDATE dict_sense_ledger SET status='unmapped' WHERE unit_id=? AND status='deferred_bare'",
                         (unit["unit_id"],))
        if not include_bare and not (review_bare or review_legacy) and bare:
            conn.execute("UPDATE dict_sense_ledger SET status='deferred_bare' WHERE unit_id=? AND status='unmapped'",
                         (unit["unit_id"],))
            stats["deferred_bare"] += 1
            continue
        needs_split = review_existing or has_examples or (multiple_glosses and split_fn)
        if options and split_fn and not needs_split:
            initial = candidate_synsets(conn, unit, embed_dir)
            candidate_cache[unit["unit_id"]] = initial
            needs_split = not any(c["matched_by"] == "exact_lemma" for c in initial)
        if options and needs_split:
            split = split_fn if has_examples or multiple_glosses or not review_existing else None
            uses = source_uses(unit, options, split)
            if not uses:
                continue
            register_uses(unit, uses, model_tag if split else DETERMINISTIC)
        elif not review_existing:
            queue.append({**unit, "evidence": options[0] if options else None})
    conn.commit()
    for unit in queue:
        cands = candidate_cache.get(unit["unit_id"])
        if cands is None:
            cands = candidate_synsets(conn, unit, embed_dir)
        evidence = unit["evidence"]
        if not cands and (not search_fn or not evidence):
            decisions.append({"unit": unit, "decision": "no_candidates", "synset_id": None, "origin": "retrieval",
                              "note": "no_candidates", "cands": [], "evidence": evidence})
            continue
        exact = [c for c in cands if c["matched_by"] == "exact_lemma"]
        if len(unit["glosses"]) == 1 and len(exact) == 1 and len(cands) == 1 and evidence and not unit.get("quote"):
            stats["exact_unique_proposed"] += 1
            decisions.append({"unit": unit, "decision": "link", "synset_id": exact[0]["synset_id"],
                              "match_type": "eq_synonym", "confidence": 0.6, "origin": "exact_unique",
                              "note": "single gloss equals a lemma of exactly one synset", "cands": cands,
                              "evidence": evidence})
            continue
        siblings = [
            {"headword": r[0], "glosses": json.loads(r[1])}
            for r in conn.execute(
                "SELECT headword, glosses_et FROM dict_sense_ledger WHERE entry_id=? AND unit_id!=? AND unit_kind='sense' LIMIT 8",
                (unit["entry_id"], unit["unit_id"]),
            )
        ]
        bare = len(unit["glosses"]) == 1 and len(unit["glosses"][0].split()) == 1 and not (evidence or {}).get("dictionary_example")
        if bare and len(exact) > 1 and not (evidence or {}).get("corpus_evidence"):
            decisions.append({"unit": unit, "decision": "ambiguous", "synset_id": None,
                              "origin": "retrieval", "note": "bare translation has multiple exact senses",
                              "cands": cands, "evidence": evidence})
            continue
        existing = [r[0] for r in conn.execute(
            "SELECT DISTINCT ls.synset_id FROM sense_evidence ev JOIN lewn_senses ls ON ev.sense_id=ls.id "
            "WHERE ev.entry_id=? AND ls.lang=? AND ls.link_status='active'", (unit["entry_id"], unit["lang"]))]
        to_judge.append({**unit, "existing_entry_links": existing, "bare_translation": bare, "siblings": siblings, "candidates": cands,
                         "example": (evidence or {}).get("dictionary_example", ""), "_evidence": evidence})

    for i in range(0, len(to_judge), batch_size):
        chunk = to_judge[i:i + batch_size]
        by_id = {c["unit_id"]: c for c in chunk}
        initial = [item for item in chunk if item["candidates"]]
        answered = judge_candidate_pages(initial, judge_fn) if initial else {}
        if search_fn:
            fallback = [{k: v for k, v in item.items() if not k.startswith("_")}
                        for item in chunk if item["_evidence"] and
                        (not item["candidates"] or answered.get(item["unit_id"], {}).get("decision") == "none")]
            if fallback:
                recovered = search_missing(conn, fallback, search_fn)
                for item in fallback:
                    uid = item["unit_id"]
                    first = answered.pop(uid, {})
                    if uid not in recovered:
                        continue
                    result = recovered[uid]
                    item_candidates = by_id[uid]["candidates"]
                    item_candidates.extend(result["verdicts"])
                    result["verdicts"] = first.get("verdicts", []) + result["verdicts"]
                    if not item_candidates and result["decision"] == "none":
                        result["decision"] = "no_candidates"
                    answered[uid] = result
        for unit_id, item in by_id.items():
            d = answered.get(unit_id)
            if d is None:
                continue  # unanswered units stay unmapped and are retried next run
            valid_ids = {c["synset_id"] for c in item["candidates"]}
            decision = d.get("decision", "none")
            if decision == "link" and d.get("match_type") != "eq_synonym":
                # Only exact synonymy is linked (apply_batch holds near-synonyms); keep it visible instead.
                decision = "ambiguous"
                d["note"] = "near-synonym only, not linked; " + d.get("note", "")
            if decision == "link" and (d.get("synset_id") not in valid_ids or not item["_evidence"]):
                decision = "ambiguous"
                d["note"] = f"invalid link ({d.get('synset_id')}); " + d.get("note", "")
            verdict_by_id = {v["synset_id"]: v for v in d.get("verdicts", [])}
            decisions.append({"unit": {k: item[k] for k in ("unit_id", "entry_id", "source_slug", "lang", "headword", "pos", "glosses")},
                              "decision": decision, "synset_id": d.get("synset_id"),
                              "match_type": d.get("match_type", "eq_near_synonym"),
                              "confidence": d.get("confidence", 0.0), "origin": "judge",
                              "note": d.get("note", ""), "cands": [{**c, **verdict_by_id.get(c["synset_id"], {})}
                                  for c in item["candidates"]],
                              "evidence": {**(item["_evidence"] or {}), "use_quote": item.get("quote"),
                                           "citation": d.get("citation"), "unmatched_definition_et": d.get("definition_et"),
                                           "model": model_tag}})

    links: dict[str, list[dict]] = {}
    for dec in decisions:
        unit = dec["unit"]
        applicable = dec["decision"] == "link" and (dec["origin"] == "judge" or apply_exact_unique)
        status = "proposed"
        conn.execute(
            """INSERT INTO reverse_proposals (unit_id, synset_id, decision, match_type, confidence, origin,
               candidates_json, evidence_json, status, harness_version, run_id, note) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (unit["unit_id"], dec.get("synset_id"), dec["decision"], dec.get("match_type"), dec.get("confidence"),
             dec["origin"], json.dumps(dec["cands"], ensure_ascii=False),
             json.dumps(dec.get("evidence"), ensure_ascii=False), status, meta["version"], run_id, dec["note"]),
        )
        if applicable:
            ev = dec["evidence"]
            links.setdefault(dec["synset_id"], []).append({
                "lang": unit["lang"], "lemma": unit["headword"], "raw_headword": unit["headword"],
                "source_slug": unit["source_slug"], "entry_id": unit["entry_id"],
                "dictionary_gloss": ev["dictionary_gloss"], "dictionary_example": ev.get("dictionary_example", ""),
                "match_type": dec.get("match_type", "eq_near_synonym"), "confidence": dec.get("confidence", 0.6),
                "evidence_note": f"reverse pass ({dec['origin']}): {dec['note']}"[:300],
                "citation": ev.get("citation"),
                "corpus_evidence": ev.get("corpus_evidence"),
                "connection_harness": (
                    {"version": meta["version"], "model": DETERMINISTIC}
                    if dec["origin"] == "exact_unique" else meta
                ),
                "unit_id": unit["unit_id"],
            })
        elif dec["decision"] in {"none", "no_candidates", "ambiguous", "not_lexical", "couldnt_match"}:
            new_status = {"couldnt_match": "no_match", "none": "candidates_exhausted", "no_candidates": "no_candidates", "ambiguous": "ambiguous", "not_lexical": "not_lexical"}[dec["decision"]]
            conn.execute(
                "UPDATE dict_sense_ledger SET status=?, harness_version=?, run_id=?, note=?, updated_at=datetime('now') "
                "WHERE unit_id=?", (new_status, meta["version"], run_id, dec["note"][:300], unit["unit_id"]),
            )
            stats[dec["decision"]] += 1
    conn.commit()

    if links:
        batches_dir.mkdir(parents=True, exist_ok=True)
        items = []
        for synset_id, senses in links.items():
            target = conn.execute("SELECT pos FROM estwn_synsets WHERE synset_id=?", (synset_id,)).fetchone()
            if target:
                item = {"kind": "estwn_mapped", "synset_id": synset_id, "estwn_id": synset_id, "pos": target[0]}
            else:
                target = conn.execute("SELECT pos FROM lewn_synsets WHERE synset_id=?", (synset_id,)).fetchone()
                item = {"kind": "existing_le_concept", "synset_id": synset_id, "pos": target[0]}
            items.append({**item, "senses": senses})
        path = batches_dir / f"{run_id}.json"
        path.write_text(json.dumps({"schema_version": 2, "batch_id": run_id, "stage": "reverse", "layer": "dict_core",
                                    "harness": meta, "items": items}, ensure_ascii=False, indent=2), encoding="utf-8")
        apply_batch(path, db_path, se_db_path=se_db_path)
        for synset_id, senses in links.items():
            for s in senses:
                row = conn.execute(
                    "SELECT sense_id FROM dict_sense_ledger WHERE run_id=? AND unit_id=? AND synset_id=? "
                    "AND status='mapped_pass2'", (run_id, s["unit_id"], synset_id),
                ).fetchone()
                if row:
                    for dup_id, dup_entry, dup_source, dup_glosses in conn.execute(
                        "SELECT unit_id, entry_id, source_slug, glosses_et FROM dict_sense_ledger WHERE note=?",
                        (f"dup_of:{s['unit_id']}",),
                    ).fetchall():
                        conn.execute(
                            """INSERT OR IGNORE INTO sense_evidence (sense_id, entry_id, source_slug, role, matched_gloss,
                               harness_version, run_id) VALUES (?, ?, ?, 'also_attested', ?, ?, ?)""",
                            (row[0], dup_entry, dup_source, s["dictionary_gloss"], meta["version"], run_id),
                        )
                    stats["linked"] += 1
                else:
                    conn.execute(
                        "UPDATE dict_sense_ledger SET status='unresolved', note='link failed evidence verification', "
                        "run_id=?, updated_at=datetime('now') WHERE unit_id=? AND status='unmapped'", (run_id, s["unit_id"]),
                    )
                    conn.execute("UPDATE reverse_proposals SET status='rejected' WHERE run_id=? AND unit_id=?",
                                 (run_id, s["unit_id"]))
                    stats["unverified"] += 1
        conn.commit()
    stats["run_id"] = run_id
    conn.close()
    se.close()
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--se-db", type=Path, default=DEFAULT_SE_DB)
    parser.add_argument("--lang")
    parser.add_argument("--source")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--embed-dir", type=Path, default=None)
    parser.add_argument("--defer-bare", action="store_true", help="Defer one-word glosses with no usage examples")
    reviews = parser.add_mutually_exclusive_group()
    reviews.add_argument("--review-mapped", action="store_true", help="Review existing mappings from all versions")
    reviews.add_argument("--review-legacy", action="store_true", help="Review dictionary entries with an active h1-legacy connection")
    reviews.add_argument("--review-bare", action="store_true", help="Review deferred bare translations using corpus evidence")
    parser.add_argument("--ekilex-cache", type=Path, default=Path("output/ekilex_context.sqlite"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--apply-exact-unique", action="store_true")
    args = parser.parse_args()
    ekilex_lookup = None
    if args.review_bare or args.review_legacy:
        from ekilex_context import cached_lookup
        from embed_estwn import load_env_key

        key = load_env_key(args.env_file, "EKILEX_API_KEY")
        if key:
            ekilex_lookup = cached_lookup(args.ekilex_cache, key)
    print(json.dumps(run_reverse_pass(
        args.db, args.se_db, lang=args.lang, source=args.source, limit=args.limit, batch_size=args.batch_size,
        embed_dir=args.embed_dir, review_mapped=args.review_mapped, review_legacy=args.review_legacy,
        review_bare=args.review_bare, include_bare=not args.defer_bare, ekilex_lookup=ekilex_lookup,
        apply_exact_unique=args.apply_exact_unique), indent=2))
