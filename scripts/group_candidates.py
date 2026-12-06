#!/usr/bin/env python3
"""Deferred global clustering, batched confirmation, and direct minting for unmatched concepts.

Designed to run AFTER major Word-Dossier passes complete so all unmatched concepts across all
7 South Estonian varieties are clustered globally (avoiding cross-batch fragmentation):

1. `build`: clusters all pending `unmatched_concepts` via 4 signals:
   - Voyage 512-d vector cosine similarity >= 0.84 (catches cross-variety synonyms!)
   - Identical rare Estonian gloss sets
   - Shared rare `dict_cognates` concept key
   - Same-variety cross-references
2. `confirm`: batches 15-20 candidate groups per `agy` call with top-5 EstWN candidates attached;
   supports `confirm`, `link_to_estwn` (rescuing missed EstWN equivalents instead of dropping them!),
   `split`, and `reject`.
3. `mint`: writes confirmed `new_le_concept` synsets directly to `lewn.db` (zero intermediate
   JSON files), preserving `corpus_evidence` and practical-orthography `lemma` + `raw_headword`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from agy_call import AGY_MODEL, agy_json_with_meta
from build_ledger import DEFAULT_SE_DB
from dictionary_evidence import verified_corpus_usage, verified_evidence
from dossier_pass import _ensure_estwn_synset, _insert_verified_sense
from harness import HARNESS_VERSION, agy_model_tag, ensure_v2_schema, harness_metadata, record_link_event
from ortho import canonical_lemmas, dedup_key
from retrieval import HAVE_NUMPY, HybridWordNetRetriever, SouthEstonianIndex

if HAVE_NUMPY:
    import numpy as np  # type: ignore

MAX_GROUP = 12
RARE_GLOSS_MAX = 6
RARE_CONCEPT_MAX = 12
VECTOR_CLUSTER_THRESHOLD = 0.84

CONFIRM_SCHEMA = {
    "type": "object",
    "properties": {
        "groups": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "group_id": {"type": "string"},
                    "decision": {"type": "string", "enum": ["confirm", "link_to_estwn", "split", "reject"]},
                    "target_estwn_id": {"type": ["string", "null"]},
                    "pos": {"type": "string", "enum": ["n", "v", "a", "b"]},
                    "definition_et": {"type": "string"},
                    "definition_en": {"type": "string"},
                    "subgroups": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
                    "note": {"type": "string"},
                },
                "required": ["group_id", "decision", "note"],
            },
        }
    },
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


def build_groups(db_path: Path, se_db_path: Path = DEFAULT_SE_DB) -> dict:
    """Cluster all pending `unmatched_concepts` globally using vectors, glosses, cognates, and xrefs."""
    conn = sqlite3.connect(db_path)
    ensure_v2_schema(conn)
    se_idx = SouthEstonianIndex(se_db_path)
    se = se_idx.conn
    run_id = "group_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")

    rows = conn.execute(
        """SELECT unit_id, entry_id, lang, lemma, raw_headword, source_slug, pos, glosses_json, definition_et
           FROM unmatched_concepts WHERE status='pending'"""
    ).fetchall()
    units = {
        r[0]: {
            "entry_id": r[1], "lang": r[2], "lemma": r[3], "raw_headword": r[4],
            "source_slug": r[5], "pos": r[6], "glosses": json.loads(r[7]), "definition_et": r[8],
        }
        for r in rows
    }
    if not units:
        se_idx.close()
        conn.close()
        return {"units": 0, "groups": 0, "oversized_components_split": 0, "run_id": run_id}

    uf = _UnionFind()
    signals: dict[tuple[str, str], list[str]] = defaultdict(list)

    # 1. Identical rare gloss sets
    by_gloss: dict[str, list[str]] = defaultdict(list)
    for uid, u in units.items():
        by_gloss[json.dumps(sorted(g.lower() for g in u["glosses"]), ensure_ascii=False)].append(uid)
    for _, members in by_gloss.items():
        if 1 < len(members) <= RARE_GLOSS_MAX:
            for other in members[1:]:
                uf.union(members[0], other)
                signals[(members[0], other)].append("same_gloss_set")

    # 2. Shared rare cognate concept key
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

    # 3. Same-variety cross-references
    by_hw: dict[tuple[str, str], list[str]] = defaultdict(list)
    for uid, u in units.items():
        by_hw[(u["lang"], dedup_key(u["lemma"], u["lang"]))].append(uid)
    for uid, u in units.items():
        rowid = se_idx.rowid_for(u["entry_id"], u["lang"], u["source_slug"])
        if rowid is None:
            continue
        raw = se.execute("SELECT cross_references FROM dict_entries WHERE id=?", (rowid,)).fetchone()
        try:
            refs = json.loads(raw[0]) if raw and raw[0] else []
        except (ValueError, TypeError):
            refs = []
        for ref in refs:
            q = ref.get("query", "") if isinstance(ref, dict) else ""
            for other in by_hw.get((u["lang"], dedup_key(q, u["lang"])), []):
                if other != uid and units[other]["entry_id"] != u["entry_id"]:
                    uf.union(uid, other)
                    signals[(uid, other)].append(f"xref:{q}")

    # 4. Global Voyage 512-d vector cosine similarity clustering (cross-variety synonym discovery!)
    if HAVE_NUMPY and len(units) > 1:
        vec_uids: list[str] = []
        vec_list: list[list[float]] = []
        for uid, u in units.items():
            rowid = se_idx.rowid_for(u["entry_id"], u["lang"], u["source_slug"])
            if rowid is not None:
                v = se_idx.entry_def_vectors(rowid, "et", u["glosses"])
                if v is not None:
                    vec_uids.append(uid)
                    vec_list.append(v)
        if len(vec_list) > 1:
            mat = np.array(vec_list, dtype=np.float32)
            # Chunked dot product so even 10k unmatched concepts stay low-memory
            chunk = 512
            for start in range(0, len(vec_uids), chunk):
                sims = mat[start : start + chunk] @ mat.T
                rows_idx, cols_idx = np.where(sims >= VECTOR_CLUSTER_THRESHOLD)
                for r_i, c_i in zip(rows_idx.tolist(), cols_idx.tolist()):
                    a_i = start + r_i
                    if c_i <= a_i:
                        continue
                    ua, ub = vec_uids[a_i], vec_uids[c_i]
                    if units[ua]["pos"] and units[ub]["pos"] and units[ua]["pos"] != units[ub]["pos"]:
                        continue
                    uf.union(ua, ub)
                    signals[(ua, ub)].append(f"vec:{sims[r_i, c_i]:.2f}")

    components: dict[str, list[str]] = defaultdict(list)
    for uid in units:
        components[uf.find(uid)].append(uid)

    created = oversized = 0
    for members in components.values():
        if len(members) > MAX_GROUP:
            oversized += 1
            batches = [[m] for m in members]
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
                conn.execute("UPDATE unmatched_concepts SET status='grouped', group_id=? WHERE unit_id=?", (gid, uid))
                conn.execute(
                    "UPDATE dict_sense_ledger SET status='grouped', run_id=?, updated_at=datetime('now') WHERE unit_id=?",
                    (run_id, uid),
                )
            created += 1

    conn.commit()
    se_idx.close()
    conn.close()
    return {"units": len(units), "groups": created, "oversized_components_split": oversized, "run_id": run_id}


def _group_payload(conn: sqlite3.Connection, retriever: HybridWordNetRetriever, group_id: str) -> dict:
    members = conn.execute(
        """SELECT u.unit_id, u.lang, u.lemma, u.source_slug, u.pos, u.glosses_json, u.definition_et, u.citation
           FROM candidate_group_members m
           JOIN unmatched_concepts u ON u.unit_id = m.unit_id
           WHERE m.group_id=?""",
        (group_id,),
    ).fetchall()
    cand_pool: dict[str, dict] = {}
    out_members = []
    for uid, lang, lem, src, pos, gj, def_et, cit in members:
        glosses = json.loads(gj)
        out_members.append({
            "unit_id": uid, "lang": lang, "lemma": lem, "src": src, "pos": pos,
            "glosses": glosses, "proposed_def_et": def_et, "citation": cit,
        })
        for c in retriever.candidates_for_unit({"glosses": glosses + [def_et], "pos": pos, "target_lang": "et"}, top_k=5):
            prev = cand_pool.get(c["synset_id"])
            if prev is None or c["score"] > prev["score"]:
                cand_pool[c["synset_id"]] = c
    estwn_cands = sorted(cand_pool.values(), key=lambda c: (-c["score"], c["synset_id"]))[:6]
    return {"group_id": group_id, "members": out_members, "estwn_candidates": estwn_cands}


def agy_confirm_groups(groups: list[dict], model: str = AGY_MODEL) -> list[dict]:
    prompt = (
        "You are a WordNet linguist. Each GROUP proposes South Estonian dictionary senses (across varieties) "
        "for one concept possibly missing from Estonian WordNet, alongside top pre-fetched `estwn_candidates`.\n"
        "For each group decide:\n"
        "- `link_to_estwn`: An exact conceptual equivalent ALREADY exists in `estwn_candidates` (set `target_estwn_id`).\n"
        "- `confirm`: All members express one genuine lexical concept missing from EstWN (give `pos` n/v/a/b, "
        "clean `definition_et`, `definition_en`, and brief evidence-based `note`).\n"
        "- `split`: Members express multiple distinct concepts (return `subgroups` partitioning every `unit_id` once).\n"
        "- `reject`: Not a valid lexical concept / too ambiguous / non-lexical.\n"
        "Do NOT call any tools; decide from the supplied data. Return strict JSON.\n\n"
        + json.dumps(groups, ensure_ascii=False, separators=(",", ":"))
    )
    payload, _ = agy_json_with_meta(prompt, CONFIRM_SCHEMA, model=model)
    return payload.get("groups", [])


def confirm_groups(
    db_path: Path,
    se_db_path: Path = DEFAULT_SE_DB,
    judge_fn: ConfirmFn | None = None,
    limit: int = 100,
    batch_size: int = 15,
    *,
    model: str | None = None,
    embed_dir: Path | None = Path("embeddings"),
) -> dict:
    chosen_model = model or AGY_MODEL
    model_tag = agy_model_tag(chosen_model) if judge_fn is None else chosen_model
    judge = judge_fn or (lambda gs: agy_confirm_groups(gs, model=chosen_model))

    conn = sqlite3.connect(db_path)
    ensure_v2_schema(conn)
    se_idx = SouthEstonianIndex(se_db_path) if se_db_path.exists() else None
    retriever = HybridWordNetRetriever(conn, embed_dir=embed_dir if embed_dir and embed_dir.exists() else None)
    run_id = "confirm_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    meta = harness_metadata(model_tag, CONFIRM_SCHEMA, agy_confirm_groups, version=HARNESS_VERSION)

    gids = [
        r[0]
        for r in conn.execute(
            "SELECT group_id FROM candidate_groups WHERE status='proposed' ORDER BY group_id LIMIT ?", (limit,)
        )
    ]
    stats = {"confirmed": 0, "linked_to_estwn": 0, "split": 0, "rejected": 0}
    for i in range(0, len(gids), batch_size):
        payloads = [_group_payload(conn, retriever, g) for g in gids[i : i + batch_size]]
        answers = {a["group_id"]: a for a in judge(payloads) if a.get("group_id")}
        for payload in payloads:
            gid = payload["group_id"]
            ans = answers.get(gid)
            if ans is None:
                continue
            unit_ids = {m["unit_id"] for m in payload["members"]}
            dec = ans["decision"]
            note = (ans.get("note") or "").strip()

            if dec == "link_to_estwn" and ans.get("target_estwn_id") and se_idx is not None:
                target_sid = ans["target_estwn_id"]
                pos = _ensure_estwn_synset(conn, target_sid)
                if pos:
                    linked_any = False
                    for uid, entry_id, lang, raw_hw, src, ev_json, cit in conn.execute(
                        """SELECT u.unit_id, u.entry_id, u.lang, u.raw_headword, u.source_slug, u.evidence_json, u.citation
                           FROM candidate_group_members m JOIN unmatched_concepts u ON u.unit_id = m.unit_id
                           WHERE m.group_id=?""",
                        (gid,),
                    ).fetchall():
                        ev = json.loads(ev_json) if ev_json else {}
                        sids = _insert_verified_sense(
                            conn,
                            synset_id=target_sid, pos=pos, lang=lang, raw_headword=raw_hw,
                            source_slug=src, entry_id=entry_id, evidence=ev, citation=cit or "",
                            reason=note or "linked during concept confirmation", meta=meta,
                            run_id=run_id, unit_id=uid,
                        )
                        if sids:
                            linked_any = True
                            conn.execute(
                                "UPDATE unmatched_concepts SET status='linked_estwn', resolved_synset_id=? WHERE unit_id=?",
                                (target_sid, uid),
                            )
                            conn.execute(
                                """UPDATE dict_sense_ledger SET status='mapped_pass2', synset_id=?, sense_id=?,
                                   harness_version=?, run_id=?, updated_at=datetime('now') WHERE unit_id=?""",
                                (target_sid, sids[0], HARNESS_VERSION, run_id, uid),
                            )
                    if linked_any:
                        conn.execute(
                            "UPDATE candidate_groups SET status='linked_estwn', synset_id=?, run_id=?, confirmed_model=?, confirmation_note=? WHERE group_id=?",
                            (target_sid, run_id, model_tag, note, gid),
                        )
                        stats["linked_to_estwn"] += 1
                        continue

            if dec == "confirm" and ans.get("pos") and ans.get("definition_et"):
                conn.execute(
                    """UPDATE candidate_groups SET status='confirmed', pos=?, definition_et=?, definition_en=?,
                       run_id=?, confirmed_model=?, confirmation_note=? WHERE group_id=?""",
                    (ans["pos"], ans["definition_et"], ans.get("definition_en", ""), run_id, model_tag, note, gid),
                )
                stats["confirmed"] += 1
            elif dec == "split" and sorted(u for sub in ans.get("subgroups", []) for u in sub) == sorted(unit_ids):
                conn.execute("UPDATE candidate_groups SET status='split', run_id=? WHERE group_id=?", (run_id, gid))
                for n, sub in enumerate(ans["subgroups"]):
                    sub_id = f"{gid}-s{n}"
                    conn.execute(
                        "INSERT OR IGNORE INTO candidate_groups (group_id, status, harness_version, run_id) VALUES (?, 'proposed', ?, ?)",
                        (sub_id, HARNESS_VERSION, run_id),
                    )
                    for uid in sub:
                        conn.execute("INSERT OR IGNORE INTO candidate_group_members (group_id, unit_id) VALUES (?, ?)", (sub_id, uid))
                        conn.execute("UPDATE unmatched_concepts SET group_id=? WHERE unit_id=?", (sub_id, uid))
                stats["split"] += 1
            elif dec == "reject":
                conn.execute("UPDATE candidate_groups SET status='rejected', run_id=?, confirmation_note=? WHERE group_id=?", (run_id, note, gid))
                conn.execute(
                    "UPDATE unmatched_concepts SET status='rejected' WHERE group_id=?", (gid,)
                )
                conn.execute(
                    "UPDATE dict_sense_ledger SET status='unresolved', note=? WHERE unit_id IN "
                    "(SELECT unit_id FROM candidate_group_members WHERE group_id=?)",
                    (note[:300], gid),
                )
                stats["rejected"] += 1
        conn.commit()

    if se_idx:
        se_idx.close()
    conn.close()
    return stats


def mint_groups(db_path: Path, se_db_path: Path = DEFAULT_SE_DB) -> dict:
    """Directly mint confirmed groups into `new_le_concept` synsets (preserving `corpus_evidence`)."""
    conn = sqlite3.connect(db_path)
    ensure_v2_schema(conn)
    se_idx = SouthEstonianIndex(se_db_path)
    run_id = "mint_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")

    last = conn.execute(
        "SELECT MAX(CAST(substr(synset_id, 6, 6) AS INTEGER)) FROM lewn_synsets WHERE synset_id LIKE 'lewn-%'"
    ).fetchone()[0] or 0

    minted = 0
    for gid, pos, def_et, def_en, confirmed_model, note in conn.execute(
        """SELECT group_id, pos, definition_et, definition_en, confirmed_model, confirmation_note
           FROM candidate_groups WHERE status='confirmed' AND synset_id IS NULL ORDER BY group_id"""
    ).fetchall():
        provenance = harness_metadata(confirmed_model, CONFIRM_SCHEMA, agy_confirm_groups, version=HARNESS_VERSION)
        member_rows = conn.execute(
            """SELECT u.unit_id, u.entry_id, u.source_slug, u.lang, u.raw_headword, u.evidence_json, u.citation
               FROM candidate_group_members m JOIN unmatched_concepts u ON u.unit_id = m.unit_id
               WHERE m.group_id=?""",
            (gid,),
        ).fetchall()

        verified_members = []
        for uid, entry_id, src, lang, raw_hw, ev_json, cit in member_rows:
            ev = json.loads(ev_json) if ev_json else {}
            if not ev.get("dictionary_gloss"):
                continue
            rowid = se_idx.rowid_for(entry_id, lang, src)
            verify_payload = {
                "entry_id": entry_id, "lang": lang, "source_slug": src,
                "dictionary_gloss": ev["dictionary_gloss"],
                "dictionary_example": ev.get("dictionary_example", ""),
                "subentry_source_text": ev.get("subentry_source_text", ""),
            }
            v = verified_evidence(se_idx.conn, verify_payload, lewn_conn=conn, dictionary_rowid=rowid)
            if v is None:
                continue
            # Preserve & re-verify corpus_evidence cleanly when present!
            if ev.get("corpus_evidence"):
                ce = ev["corpus_evidence"]
                forms = se_idx.inflected_forms(rowid, raw_hw, lang) if rowid else None
                vc = verified_corpus_usage(se_idx.conn, lang, raw_hw, ce.get("unit_id", ""), ce.get("quote", ""), allowed_forms=forms)
                if not vc:
                    continue
                ev["corpus_evidence"] = vc
            verified_members.append((uid, entry_id, src, lang, raw_hw, ev, cit or ""))

        if not verified_members:
            continue

        last += 1
        synset_id = f"lewn-{last:06d}-{pos}"
        conn.execute(
            """INSERT INTO lewn_synsets
               (synset_id, origin, layer, estwn_id, ili, pos, definition_et, definition_en,
                ili_status, ili_note, status, adversarial_status)
               VALUES (?, 'new_le_concept', 'dict_core', NULL, '', ?, ?, ?, 'needs_check', 'new_concept', 'draft', 'pending')""",
            (synset_id, pos, def_et or "", def_en or ""),
        )
        for uid, entry_id, src, lang, raw_hw, ev, cit in verified_members:
            sids = _insert_verified_sense(
                conn,
                synset_id=synset_id, pos=pos, lang=lang, raw_headword=raw_hw,
                source_slug=src, entry_id=entry_id, evidence=ev, citation=cit,
                reason=note or f"minted from {gid}", meta=provenance,
                run_id=run_id, unit_id=uid, confidence=0.75,
            )
            if sids:
                conn.execute(
                    "UPDATE unmatched_concepts SET status='minted', resolved_synset_id=? WHERE unit_id=?",
                    (synset_id, uid),
                )
                conn.execute(
                    """UPDATE dict_sense_ledger SET status='candidate_new', synset_id=?, sense_id=?,
                       run_id=?, updated_at=datetime('now') WHERE unit_id=?""",
                    (synset_id, sids[0], run_id, uid),
                )
        conn.execute("UPDATE candidate_groups SET status='minted', synset_id=? WHERE group_id=?", (synset_id, gid))
        minted += 1

    conn.commit()
    se_idx.close()
    conn.close()
    return {"groups_minted": minted, "run_id": run_id}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["build", "confirm", "mint"])
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--se-db", type=Path, default=DEFAULT_SE_DB)
    parser.add_argument("--embed-dir", type=Path, default=Path("embeddings"))
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=15)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    if args.stage == "build":
        print(json.dumps(build_groups(args.db, args.se_db), indent=2, ensure_ascii=False))
    elif args.stage == "confirm":
        print(json.dumps(confirm_groups(args.db, args.se_db, limit=args.limit, batch_size=args.batch_size, model=args.model, embed_dir=args.embed_dir), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(mint_groups(args.db, args.se_db), indent=2, ensure_ascii=False))
