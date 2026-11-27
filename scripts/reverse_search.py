#!/usr/bin/env python3
"""Dictionary-first (reverse) pass: for each unmapped ledger unit, look for a matching synset.

Candidates come from exact EstWN lemma matches on the Estonian glosses (EstNLTK-lemmatised when
available), head-word matches for multi-word glosses, and the existing FTS / vector search.
A judge (LLM via agy by default, injectable for tests) decides link / none / ambiguous /
not_lexical. Links are written through ``apply_batch`` so they get the same headword and
sense-evidence verification as expansion links; decisions are recorded in ``reverse_proposals``
and in the ledger. Unique exact matches are only *proposed* unless --apply-exact-unique is set.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from agy_call import AGY_MODEL, agy_json
from apply_batch import apply_batch
from dictionary_evidence import evidence_options, normalized
from estonian_nlp import gloss_variants
from harness import HARNESS_VERSION, ensure_v2_schema, harness_metadata
from search_estwn import search_estwn

DEFAULT_SE_DB = Path("/Users/leokas/developer/voro-mcp-private/data/south_estonian.db")
POS_MAP = {"s": "n", "v": "v", "adj": "a", "adv": "b"}

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"decisions": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "unit_id": {"type": "string"},
            "decision": {"type": "string", "enum": ["link", "none", "ambiguous", "not_lexical"]},
            "synset_id": {"type": ["string", "null"]},
            "match_type": {"type": "string", "enum": ["eq_synonym", "eq_near_synonym"]},
            "confidence": {"type": "number"},
            "note": {"type": "string"},
        },
        "required": ["unit_id", "decision", "synset_id", "match_type", "confidence", "note"],
    }}},
    "required": ["decisions"],
}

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

    for gloss in unit["glosses"]:
        for phrase, kind in gloss_variants(gloss):
            rows = conn.execute(
                """SELECT DISTINCT l.synset_id, s.pos FROM estwn_lemmas l
                   JOIN estwn_synsets s ON s.synset_id = l.synset_id WHERE l.lemma = ?""",
                (phrase,),
            ).fetchall()
            for synset_id, pos in rows:
                _note(synset_id, pos, "exact_lemma" if kind == "exact" else "head_lemma",
                      1.0 if kind == "exact" else 0.6)
    if len(found) < top_k and any(" " in g for g in unit["glosses"]):
        for hit in search_estwn(conn, "; ".join(unit["glosses"]), pos=None, embed_dir=embed_dir, top_k=top_k):
            _note(hit.synset_id, hit.pos, hit.matched_by, min(0.55, float(hit.score)))
    ranked = sorted(found.values(), key=lambda c: (-c["score"], c["synset_id"]))[:top_k]
    for cand in ranked:
        row = conn.execute("SELECT definition FROM estwn_synsets WHERE synset_id=?", (cand["synset_id"],)).fetchone()
        cand["definition"] = row[0] if row else ""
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


def agy_reverse_judge(items: list[dict]) -> list[dict]:
    lines = []
    for it in items:
        cands = "\n".join(
            f"    - {c['synset_id']} ({c['pos']}) [{c['matched_by']}] lemmas=({c['lemmas']}) def=\"{c['definition']}\""
            for c in it["candidates"]
        )
        others = "; ".join("/".join(sib["glosses"]) for sib in it.get("siblings", []))
        lines.append(
            f"UNIT {it['unit_id']}: {it['lang']} \"{it['headword']}\" glosses={json.dumps(it['glosses'], ensure_ascii=False)}"
            + (f" example=\"{it['example']}\"" if it.get("example") else "")
            + (f" (other meanings of this entry, for context only: {others})" if others else "")
            + f"\n{cands}"
        )
    prompt = (
        "You are a WordNet linguist doing a dictionary-first pass. Each UNIT is one South Estonian dictionary sense "
        "with its Estonian glosses and candidate Estonian WordNet synsets. For each unit decide: link (the headword "
        "in this sense is a true or near synonym of exactly one candidate synset; give synset_id), none (no candidate "
        "fits; the concept may be new), ambiguous (several candidates fit or the sense is unclear), or not_lexical "
        "(cross-reference, inflected form, variant spelling, proper name or example sentence, not a word sense). "
        "Link only when the gloss is the same concept, not merely a related one. A phrase qualifier such as "
        "'kuiv välk' is a kind of the head word; that is not a link to the broader synset (use none). "
        "Use the `south_estonian` MCP tools if you need more context. Return one decision per unit.\n\n"
        + "\n\n".join(lines)
    )
    return agy_json(prompt, JUDGE_SCHEMA).get("decisions", [])


def _next_units(conn, lang, source, limit, offset_ids):
    clauses, params = ["status='unmapped'", "unit_kind='sense'"], []
    if lang:
        clauses.append("lang=?"); params.append(lang)
    if source:
        clauses.append("source_slug=?"); params.append(source)
    sql = (f"SELECT unit_id, entry_id, source_slug, lang, headword, pos, glosses_et FROM dict_sense_ledger "
           f"WHERE {' AND '.join(clauses)} ORDER BY freq DESC, unit_id LIMIT ?")
    rows = conn.execute(sql, (*params, limit)).fetchall()
    return [
        {"unit_id": r[0], "entry_id": r[1], "source_slug": r[2], "lang": r[3], "headword": r[4],
         "pos": r[5], "glosses": json.loads(r[6])}
        for r in rows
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
    model: str = AGY_MODEL,
) -> dict:
    judge_fn = judge_fn or agy_reverse_judge
    conn = sqlite3.connect(db_path)
    ensure_v2_schema(conn)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_estwn_lemmas_lemma ON estwn_lemmas(lemma)")
    se = sqlite3.connect(f"file:{se_db_path}?mode=ro", uri=True)
    run_id = "reverse_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    meta = harness_metadata(model, JUDGE_SCHEMA, agy_reverse_judge)
    stats = {"units": 0, "no_candidates": 0, "linked": 0, "none": 0, "ambiguous": 0, "not_lexical": 0,
             "exact_unique_proposed": 0, "unverified": 0}

    units = _next_units(conn, lang, source, limit, None)
    stats["units"] = len(units)
    to_judge: list[dict] = []
    decisions: list[dict] = []  # {unit, synset_id, decision, match_type, confidence, origin, note, evidence, cands}

    for unit in units:
        cands = candidate_synsets(conn, unit, embed_dir)
        evidence = unit_evidence(se, unit)
        if not cands:
            stats["no_candidates"] += 1
            decisions.append({"unit": unit, "decision": "none", "synset_id": None, "origin": "judge",
                              "note": "no_candidates", "cands": [], "evidence": evidence})
            continue
        exact = [c for c in cands if c["matched_by"] == "exact_lemma"]
        if len(unit["glosses"]) == 1 and len(exact) == 1 and len(cands) == 1 and evidence:
            stats["exact_unique_proposed"] += 1
            decisions.append({"unit": unit, "decision": "link", "synset_id": exact[0]["synset_id"],
                              "match_type": "eq_synonym", "confidence": 0.6, "origin": "exact_unique",
                              "note": "single gloss equals a lemma of exactly one synset", "cands": cands,
                              "evidence": evidence})
            continue
        siblings = [
            {"headword": r[0], "glosses": json.loads(r[1])}
            for r in conn.execute(
                "SELECT headword, glosses_et FROM dict_sense_ledger WHERE entry_id=? AND unit_id!=? LIMIT 8",
                (unit["entry_id"], unit["unit_id"]),
            )
        ]
        to_judge.append({**unit, "siblings": siblings, "candidates": cands, "example": (evidence or {}).get("dictionary_example", ""),
                         "_evidence": evidence})

    for i in range(0, len(to_judge), batch_size):
        chunk = to_judge[i:i + batch_size]
        by_id = {c["unit_id"]: c for c in chunk}
        answered = {}
        for d in judge_fn([{k: v for k, v in c.items() if not k.startswith("_")} for c in chunk]):
            if d.get("unit_id") in by_id and d["unit_id"] not in answered:
                answered[d["unit_id"]] = d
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
            decisions.append({"unit": {k: item[k] for k in ("unit_id", "entry_id", "source_slug", "lang", "headword", "pos", "glosses")},
                              "decision": decision, "synset_id": d.get("synset_id"),
                              "match_type": d.get("match_type", "eq_near_synonym"),
                              "confidence": d.get("confidence", 0.0), "origin": "judge",
                              "note": d.get("note", ""), "cands": item["candidates"], "evidence": item["_evidence"]})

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
                "_unit_id": unit["unit_id"],
            })
        elif dec["decision"] in {"none", "ambiguous", "not_lexical"}:
            new_status = {"none": "no_match", "ambiguous": "ambiguous", "not_lexical": "not_lexical"}[dec["decision"]]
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
            pos = conn.execute("SELECT pos FROM estwn_synsets WHERE synset_id=?", (synset_id,)).fetchone()[0]
            items.append({"kind": "estwn_mapped", "synset_id": synset_id, "estwn_id": synset_id, "pos": pos,
                          "senses": [{k: v for k, v in s.items() if not k.startswith("_")} for s in senses]})
        path = batches_dir / f"{run_id}.json"
        path.write_text(json.dumps({"schema_version": 2, "batch_id": run_id, "stage": "reverse", "layer": "dict_core",
                                    "harness": meta, "items": items}, ensure_ascii=False, indent=2), encoding="utf-8")
        apply_batch(path, db_path, se_db_path=se_db_path)
        for synset_id, senses in links.items():
            for s in senses:
                row = conn.execute(
                    "SELECT ls.id FROM lewn_senses ls JOIN sense_evidence ev ON ev.sense_id=ls.id "
                    "WHERE ls.synset_id=? AND ev.entry_id=?", (synset_id, s["entry_id"]),
                ).fetchone()
                if row:
                    conn.execute(
                        "UPDATE dict_sense_ledger SET status='mapped_pass2', synset_id=?, sense_id=?, harness_version=?, "
                        "run_id=?, updated_at=datetime('now') WHERE unit_id=?",
                        (synset_id, row[0], meta["version"], run_id, s["_unit_id"]),
                    )
                    conn.execute("UPDATE reverse_proposals SET status='applied' WHERE run_id=? AND unit_id=?",
                                 (run_id, s["_unit_id"]))
                    for dup_id, dup_entry, dup_source, dup_glosses in conn.execute(
                        "SELECT unit_id, entry_id, source_slug, glosses_et FROM dict_sense_ledger WHERE note=?",
                        (f"dup_of:{s['_unit_id']}",),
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
                        "run_id=?, updated_at=datetime('now') WHERE unit_id=?", (run_id, s["_unit_id"]),
                    )
                    conn.execute("UPDATE reverse_proposals SET status='rejected' WHERE run_id=? AND unit_id=?",
                                 (run_id, s["_unit_id"]))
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
    parser.add_argument("--apply-exact-unique", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_reverse_pass(
        args.db, args.se_db, lang=args.lang, source=args.source, limit=args.limit, batch_size=args.batch_size,
        embed_dir=args.embed_dir, apply_exact_unique=args.apply_exact_unique), indent=2))
