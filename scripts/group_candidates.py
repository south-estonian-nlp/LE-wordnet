#!/usr/bin/env python3
"""Group unmatched dictionary senses into candidate concepts before minting new synsets.

Stage 1 ``build_groups``: every ledger unit with status ``no_match`` joins exactly one candidate
group. Units are linked by specific signals only: identical rare Estonian gloss sets, a shared
rare ``dict_cognates`` concept key, or a cross-reference to another unmatched headword of the
same variety. Components above MAX_GROUP are not formed (their units stay singletons) because
broad glosses are mostly polysemy, not one concept.
Stage 2 ``confirm_groups``: a judge confirms, splits or rejects each group and supplies the
part of speech and definitions.
Stage 3 ``mint_groups``: confirmed groups become ``new_le_concept`` synsets (through apply_batch,
so evidence is verified), queued for the adversarial critic. Each sense keeps its variety.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from agy_call import AGY_MODEL, agy_json
from apply_batch import apply_batch
from harness import HARNESS_VERSION, agy_model_tag, ensure_v2_schema, harness_metadata
from reverse_search import DEFAULT_SE_DB, unit_evidence

MAX_GROUP = 10
RARE_GLOSS_MAX = 6      # a gloss set shared by more units than this is too generic to group on
RARE_CONCEPT_MAX = 12   # likewise for a cognate concept key

CONFIRM_SCHEMA = {
    "type": "object",
    "properties": {"groups": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "group_id": {"type": "string"},
            "decision": {"type": "string", "enum": ["confirm", "split", "reject"]},
            "pos": {"type": "string", "enum": ["n", "v", "a", "b"]},
            "definition_et": {"type": "string"},
            "definition_en": {"type": "string"},
            "subgroups": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
            "note": {"type": "string"},
        },
        "required": ["group_id", "decision", "note"],
    }}},
    "required": ["groups"],
}
ConfirmFn = Callable[[list[dict]], list[dict]]


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        self.parent[self.find(a)] = self.find(b)


def _headword_key(text: str) -> str:
    return re.sub(r"[´'`|.\d]", "", (text or "").lower())


def build_groups(db_path: Path, se_db_path: Path = DEFAULT_SE_DB) -> dict:
    conn = sqlite3.connect(db_path)
    ensure_v2_schema(conn)
    se = sqlite3.connect(f"file:{se_db_path}?mode=ro", uri=True)
    run_id = "group_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    rows = conn.execute(
        "SELECT unit_id, entry_id, lang, headword, glosses_et FROM dict_sense_ledger "
        "WHERE status='no_match' AND unit_kind IN ('sense','use')"
    ).fetchall()
    units = {r[0]: {"entry_id": r[1], "lang": r[2], "headword": r[3], "glosses": json.loads(r[4])} for r in rows}
    uf = _UnionFind()
    signals: dict[tuple[str, str], list[str]] = defaultdict(list)

    # 1. identical rare gloss sets
    by_gloss: dict[str, list[str]] = defaultdict(list)
    for uid, u in units.items():
        by_gloss[json.dumps(sorted(u["glosses"]), ensure_ascii=False)].append(uid)
    for key, members in by_gloss.items():
        if 1 < len(members) <= RARE_GLOSS_MAX:
            for other in members[1:]:
                uf.union(members[0], other)
                signals[(members[0], other)].append("same_gloss_set")

    # 2. shared rare cognate concept key (Estonian concept word listed for several entries)
    by_entry: dict[str, list[str]] = defaultdict(list)
    for uid, u in units.items():
        by_entry[u["entry_id"]].append(uid)
    concept_members: dict[tuple[str, str], set[str]] = defaultdict(set)
    for concept_key, concept_lang, entry_id in se.execute(
        "SELECT c.concept_key, c.concept_lang, e.entry_id FROM dict_cognates c JOIN dict_entries e ON e.id=c.entry_rowid"
    ):
        if entry_id in by_entry:
            concept_members[(concept_key, concept_lang)].add(entry_id)
    for (concept_key, _), entry_ids in concept_members.items():
        if 1 < len(entry_ids) <= RARE_CONCEPT_MAX:
            first = None
            for entry_id in sorted(entry_ids):
                for uid in by_entry[entry_id]:
                    if first is None:
                        first = uid
                    else:
                        uf.union(first, uid)
                        signals[(first, uid)].append(f"cognate:{concept_key}")

    # 3. cross-references to another unmatched headword of the same variety
    by_headword: dict[tuple[str, str], list[str]] = defaultdict(list)
    for uid, u in units.items():
        by_headword[(u["lang"], _headword_key(u["headword"]))].append(uid)
    for uid, u in units.items():
        raw = se.execute("SELECT cross_references FROM dict_entries WHERE entry_id=?", (u["entry_id"],)).fetchone()
        try:
            refs = json.loads(raw[0]) if raw and raw[0] else []
        except (ValueError, TypeError):
            refs = []
        for ref in refs:
            for other in by_headword.get((u["lang"], _headword_key(ref.get("query", ""))), []):
                if other != uid and units[other]["entry_id"] != u["entry_id"]:
                    uf.union(uid, other)
                    signals[(uid, other)].append(f"xref:{ref.get('query')}")

    components: dict[str, list[str]] = defaultdict(list)
    for uid in units:
        components[uf.find(uid)].append(uid)
    created = oversized = 0
    for members in components.values():
        if len(members) > MAX_GROUP:
            oversized += 1
            batches = [[m] for m in members]  # fall back to singletons
        else:
            batches = [members]
        for batch in batches:
            gid = "grp-" + hashlib.sha256(json.dumps(sorted(batch)).encode()).hexdigest()[:24]
            sig = sorted({s for pair, tags in signals.items() if pair[0] in batch and pair[1] in batch for s in tags})
            conn.execute(
                """INSERT OR IGNORE INTO candidate_groups (group_id, status, signals_json, harness_version, run_id)
                   VALUES (?, 'proposed', ?, ?, ?)""",
                (gid, json.dumps(sig, ensure_ascii=False), HARNESS_VERSION, run_id),
            )
            for uid in batch:
                conn.execute("INSERT OR IGNORE INTO candidate_group_members (group_id, unit_id) VALUES (?, ?)", (gid, uid))
                conn.execute(
                    "UPDATE dict_sense_ledger SET status='grouped', run_id=?, updated_at=datetime('now') WHERE unit_id=?",
                    (run_id, uid),
                )
            created += 1
    conn.commit()
    stats = {"units": len(units), "groups": created, "oversized_components_split": oversized, "run_id": run_id}
    conn.close()
    se.close()
    return stats


def _group_payload(conn: sqlite3.Connection, group_id: str) -> dict:
    members = conn.execute(
        """SELECT l.unit_id, l.lang, l.headword, l.source_slug, l.glosses_et, u.quote,
                  (SELECT json_extract(p.evidence_json, '$.unmatched_definition_et') FROM reverse_proposals p
                    WHERE p.unit_id=l.unit_id AND p.decision='couldnt_match' ORDER BY p.id DESC LIMIT 1)
           FROM candidate_group_members m
           JOIN dict_sense_ledger l ON l.unit_id = m.unit_id
           LEFT JOIN reverse_source_uses u ON u.unit_id=l.unit_id WHERE m.group_id=?""",
        (group_id,),
    ).fetchall()
    return {"group_id": group_id, "members": [
        {"unit_id": m[0], "lang": m[1], "headword": m[2], "source_slug": m[3], "glosses": json.loads(m[4]), "quote": m[5], "proposed_meaning": m[6]}
        for m in members]}


def agy_confirm_groups(groups: list[dict]) -> list[dict]:
    prompt = (
        "You are a WordNet linguist. Each GROUP is a proposed set of South Estonian dictionary senses (with varieties) "
        "that might express one concept missing from Estonian WordNet. For each group decide: confirm (all members are "
        "the same concept; give pos n/v/a/b, Estonian + English definitions, and a brief evidence-based rationale in note), split (members are different "
        "concepts; return subgroups as lists of unit_ids, each unit exactly once), or reject (not a lexical concept). "
        "Groupings come from weak signals (shared rare gloss, cross-reference), so be sceptical. Use the quoted source passages to distinguish uses. Check for an existing equivalent with the provided WordNet search tools before confirming.\n\n"
        + json.dumps(groups, ensure_ascii=False, indent=1)
    )
    return agy_json(prompt, CONFIRM_SCHEMA).get("groups", [])


def confirm_groups(db_path: Path, judge_fn: ConfirmFn | None = None, limit: int = 50, batch_size: int = 8,
                   *, model: str | None = None) -> dict:
    if judge_fn is None:
        judge_fn = agy_confirm_groups
        model = agy_model_tag(AGY_MODEL)
    conn = sqlite3.connect(db_path)
    ensure_v2_schema(conn)
    run_id = "confirm_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    gids = [r[0] for r in conn.execute(
        "SELECT group_id FROM candidate_groups WHERE status='proposed' ORDER BY group_id LIMIT ?", (limit,))]
    stats = {"confirmed": 0, "split": 0, "rejected": 0}
    for i in range(0, len(gids), batch_size):
        payloads = [_group_payload(conn, g) for g in gids[i:i + batch_size]]
        answers = {a["group_id"]: a for a in judge_fn(payloads) if a.get("group_id")}
        for payload in payloads:
            gid, ans = payload["group_id"], answers.get(payload["group_id"])
            if ans is None:
                continue
            unit_ids = {m["unit_id"] for m in payload["members"]}
            if ans["decision"] == "confirm" and ans.get("pos") and ans.get("definition_et"):
                conn.execute(
                    "UPDATE candidate_groups SET status='confirmed', pos=?, definition_et=?, run_id=?, confirmed_model=?, confirmation_note=? WHERE group_id=?",
                    (ans["pos"], ans["definition_et"] + (f" | {ans['definition_en']}" if ans.get("definition_en") else ""),
                     run_id, model, ans.get("note", ""), gid),
                )
                stats["confirmed"] += 1
            elif ans["decision"] == "split" and sorted(u for sub in ans.get("subgroups", []) for u in sub) == sorted(unit_ids):
                conn.execute("UPDATE candidate_groups SET status='split', run_id=? WHERE group_id=?", (run_id, gid))
                for n, sub in enumerate(ans["subgroups"]):
                    sub_id = f"{gid}-s{n}"
                    conn.execute(
                        "INSERT OR IGNORE INTO candidate_groups (group_id, status, harness_version, run_id) VALUES (?, 'proposed', ?, ?)",
                        (sub_id, HARNESS_VERSION, run_id),
                    )
                    for uid in sub:
                        conn.execute("INSERT OR IGNORE INTO candidate_group_members (group_id, unit_id) VALUES (?, ?)", (sub_id, uid))
                stats["split"] += 1
            elif ans["decision"] == "reject":
                conn.execute("UPDATE candidate_groups SET status='rejected', run_id=? WHERE group_id=?", (run_id, gid))
                conn.execute(
                    "UPDATE dict_sense_ledger SET status='unresolved', note=? WHERE unit_id IN "
                    "(SELECT unit_id FROM candidate_group_members WHERE group_id=?)", (ans.get("note", "")[:300], gid))
                stats["rejected"] += 1
    conn.commit()
    conn.close()
    return stats


def mint_groups(db_path: Path, se_db_path: Path = DEFAULT_SE_DB, batches_dir: Path = Path("batches"),
                model: str | None = None) -> dict:
    """Create one ``new_le_concept`` synset per confirmed group (pending adversarial critic)."""
    conn = sqlite3.connect(db_path)
    ensure_v2_schema(conn)
    se = sqlite3.connect(f"file:{se_db_path}?mode=ro", uri=True)
    run_id = "mint_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    last = conn.execute(
        "SELECT MAX(CAST(substr(synset_id, 6, 6) AS INTEGER)) FROM lewn_synsets WHERE synset_id LIKE 'lewn-%'"
    ).fetchone()[0] or 0
    items, minted = [], []
    for gid, pos, definition, confirmed_model, note in conn.execute(
        "SELECT group_id, pos, definition_et, confirmed_model, confirmation_note FROM candidate_groups "
        "WHERE status='confirmed' AND synset_id IS NULL ORDER BY group_id"
    ).fetchall():
        provenance = harness_metadata(confirmed_model or model, CONFIRM_SCHEMA, agy_confirm_groups)
        senses = []
        for uid, entry_id, source, lang, headword, glosses, evidence_json, quote in conn.execute(
            """SELECT l.unit_id, l.entry_id, l.source_slug, l.lang, l.headword, l.glosses_et, u.evidence_json, u.quote
               FROM candidate_group_members m JOIN dict_sense_ledger l ON l.unit_id=m.unit_id
               LEFT JOIN reverse_source_uses u ON u.unit_id=l.unit_id WHERE m.group_id=?""", (gid,)
        ).fetchall():
            ev = json.loads(evidence_json) if evidence_json else unit_evidence(se, {"entry_id": entry_id, "glosses": json.loads(glosses)})
            if not ev:
                continue
            senses.append({"unit_id": uid, "lang": lang, "lemma": headword, "raw_headword": headword, "source_slug": source,
                           "entry_id": entry_id, "dictionary_gloss": ev["dictionary_gloss"],
                           "dictionary_example": ev.get("dictionary_example", ""),
                           "match_type": "eq_synonym", "confidence": 0.7,
                           "connection_harness": provenance,
                           "citation": quote if note else None,
                           "evidence_note": note or f"minted from group {gid}"})
        if not senses:
            continue
        last += 1
        synset_id = f"lewn-{last:06d}-{pos}"
        de, _, en = (definition or "").partition(" | ")
        items.append({"kind": "new_le_concept", "synset_id": synset_id, "pos": pos,
                      "definition_et": de, "definition_en": en, "senses": senses})
        minted.append((gid, synset_id))
    conn.commit()
    if items:
        batches_dir.mkdir(parents=True, exist_ok=True)
        path = batches_dir / f"{run_id}.json"
        path.write_text(json.dumps({
            "schema_version": 2, "batch_id": run_id, "stage": "mint", "layer": "dict_core",
            "harness": {"version": HARNESS_VERSION}, "items": items,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        apply_batch(path, db_path, se_db_path=se_db_path)
        for gid, synset_id in minted:
            if conn.execute("SELECT 1 FROM lewn_synsets WHERE synset_id=?", (synset_id,)).fetchone():
                conn.execute("UPDATE candidate_groups SET status='minted', synset_id=? WHERE group_id=?", (synset_id, gid))
        conn.commit()
    conn.close()
    se.close()
    return {"groups_minted": len(minted), "run_id": run_id}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["build", "confirm", "mint"])
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--se-db", type=Path, default=DEFAULT_SE_DB)
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()
    if args.stage == "build":
        print(json.dumps(build_groups(args.db, args.se_db), indent=2))
    elif args.stage == "confirm":
        print(json.dumps(confirm_groups(args.db, limit=args.limit), indent=2))
    else:
        print(json.dumps(mint_groups(args.db, args.se_db), indent=2))
