#!/usr/bin/env python3
"""Batched Adversarial Critic for newly minted `new_le_concept` synsets.

Upgrades over v2:
- Batches 15-20 pending `new_le_concept` synsets per `agy` call via shared `agy_call.py` (15-20x fewer tokens).
- Challenges against BOTH EstWN (via HybridWordNetRetriever L1+L2+L3) AND other existing `lewn-*` synsets
  (detecting cross-group duplicate concepts!).
- Supplies original dictionary glosses, quotes, and corpus evidence to the critic.
- Losslessly archives superseded duplicate senses into `archived_senses` instead of deleting silently.
- Updates `dict_sense_ledger.status='survived'` when a synset survives and wires `--accept-hypernyms`.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from agy_call import AGY_MODEL, agy_json_with_meta
from dossier_pass import _archive_sense, _ensure_estwn_synset
from harness import HARNESS_VERSION, agy_model_tag, ensure_v2_schema, harness_metadata, record_link_event
from ortho import canonical_lemma
from retrieval import HybridWordNetRetriever

CRITIC_BATCH_SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "synset_id": {"type": "string"},
                    "decision": {"type": "string", "enum": ["merge_all", "move_some", "keep_new"]},
                    "target_synset_id": {"type": ["string", "null"]},
                    "moves": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "lang": {"type": "string"},
                                "lemma": {"type": "string"},
                                "target_synset_id": {"type": "string"},
                            },
                            "required": ["lang", "lemma", "target_synset_id"],
                        },
                    },
                    "hypernym_estwn_id": {"type": ["string", "null"]},
                    "reason": {"type": "string"},
                },
                "required": ["synset_id", "decision", "target_synset_id", "reason"],
            },
        }
    },
    "required": ["verdicts"],
}

BatchJudgeFn = Callable[[list[dict]], list[dict]]


def _move_sense(
    conn: sqlite3.Connection, sense: tuple, target_id: str, meta: dict, run_id: str, reason: str
) -> None:
    """Move one sense to `target_id`. On clash, merge evidence and archive the duplicate losslessly."""
    s_id, s_lang, s_lemma, s_layer = sense
    dup = conn.execute(
        "SELECT id FROM lewn_senses WHERE synset_id=? AND lang=? AND lemma=? AND layer=?",
        (target_id, s_lang, s_lemma, s_layer),
    ).fetchone()
    target_is_lewn = target_id.startswith("lewn-")
    new_ledger_status = "candidate_new" if target_is_lewn else "mapped_pass2"
    final_sense_id = dup[0] if dup else s_id
    conn.execute(
        """UPDATE dict_sense_ledger SET synset_id=?, sense_id=?, status=?,
           run_id=?, harness_version=?, updated_at=datetime('now')
           WHERE sense_id=?""",
        (target_id, final_sense_id, new_ledger_status, run_id, meta.get("version"), s_id),
    )
    if dup:
        conn.execute("UPDATE OR IGNORE sense_evidence SET sense_id=? WHERE sense_id=?", (dup[0], s_id))
        conn.execute("UPDATE OR IGNORE unit_links SET sense_id=?, synset_id=? WHERE sense_id=?", (dup[0], target_id, s_id))
        _archive_sense(conn, s_id, f"critic merged duplicate into {target_id}: {reason}", run_id, replaced_by=dup[0])
        record_link_event(conn, dup[0], "confirmed", meta, run_id, f"critic merged sense {s_id}: {reason}")
    else:
        conn.execute(
            """UPDATE lewn_senses SET synset_id=?, model=?, harness_version=?, prompt_hash=?, run_id=?,
               confirmed_harness=? WHERE id=?""",
            (target_id, meta.get("model"), meta.get("version"), meta.get("prompt_hash"), run_id, meta.get("version"), s_id),
        )
        conn.execute("UPDATE unit_links SET synset_id=? WHERE sense_id=?", (target_id, s_id))
        record_link_event(conn, s_id, "moved", meta, run_id, f"critic moved sense to {target_id}: {reason}")


def _other_lewn_candidates(conn: sqlite3.Connection, synset_id: str, pos: str, def_et: str, limit: int = 4) -> list[dict]:
    """Find other active/pending `lewn-*` concepts with overlapping content tokens to catch cross-group duplicates."""
    tokens = {w.lower() for w in (def_et or "").split() if len(w) >= 4}
    if not tokens:
        return []
    scored = []
    for sid, s_pos, s_def in conn.execute(
        """SELECT synset_id, pos, definition_et FROM lewn_synsets
           WHERE origin='new_le_concept' AND adversarial_status IN ('pending','survived')
             AND synset_id != ? AND pos = ?""",
        (synset_id, pos),
    ):
        other_toks = {w.lower() for w in (s_def or "").split() if len(w) >= 4}
        overlap = len(tokens & other_toks)
        if overlap:
            scored.append((overlap / max(1, len(tokens | other_toks)), sid, s_def))
    scored.sort(reverse=True)
    out = []
    for sim, sid, s_def in scored[:limit]:
        lems = ", ".join(r[0] for r in conn.execute("SELECT lemma FROM lewn_senses WHERE synset_id=? LIMIT 8", (sid,)))
        out.append({"synset_id": sid, "pos": pos, "lemmas": lems, "def_et": s_def, "matched_by": f"lewn_dup:{sim:.2f}"})
    return out


def agy_critic_batch(items: list[dict], model: str = AGY_MODEL) -> list[dict]:
    prompt = (
        "You are an adversarial WordNet linguist. For EACH proposed new South Estonian synset, try to DISPROVE "
        "that it is genuinely new by checking `estwn_candidates` (existing Estonian WordNet synsets) and "
        "`lewn_candidates` (other South Estonian concepts already minted).\n"
        "Decide per synset:\n"
        "- `merge_all`: Every sense belongs to ONE existing synset in `estwn_candidates` or `lewn_candidates` "
        "(set `target_synset_id`).\n"
        "- `move_some`: Only the listed words belong to existing synsets (list them in `moves`); the rest stay new.\n"
        "- `keep_new`: Genuinely missing from EstWN (optionally set `hypernym_estwn_id` to a broader EstWN synset "
        "from `estwn_candidates` so this concept attaches cleanly to the WordNet hierarchy).\n"
        "Do NOT call any tools; decide from the supplied definitions, dictionary glosses, quotes, and candidates. "
        "Return strict JSON with one verdict per `synset_id`.\n\n"
        + json.dumps(items, ensure_ascii=False, separators=(",", ":"))
    )
    payload, _ = agy_json_with_meta(prompt, CRITIC_BATCH_SCHEMA, model=model)
    return payload.get("verdicts", [])


def accept_hypernym_proposals(db_path: Path, proposal_ids: list[int] | None = None) -> int:
    conn = sqlite3.connect(db_path)
    ensure_v2_schema(conn)
    rows = conn.execute(
        "SELECT id, synset_id, target_synset FROM hypernym_proposals WHERE status='proposed'"
    ).fetchall()
    accepted = 0
    for pid, synset_id, target in rows:
        if proposal_ids is not None and pid not in proposal_ids:
            continue
        conn.execute(
            "INSERT OR IGNORE INTO lewn_relations (src_synset, rel_type, target_synset, origin) "
            "VALUES (?, 'hypernym', ?, 'new_hypernym')",
            (synset_id, target),
        )
        conn.execute("UPDATE hypernym_proposals SET status='accepted' WHERE id=?", (pid,))
        accepted += 1
    conn.commit()
    conn.close()
    return accepted


def run_adversarial_critic(
    db_path: Path,
    judge_fn: BatchJudgeFn | None = None,
    embed_dir: Path | None = Path("embeddings"),
    top_k: int = 10,
    limit: int | None = None,
    batch_size: int = 15,
    *,
    model: str | None = None,
    accept_hypernyms: bool = False,
) -> dict:
    chosen_model = model or AGY_MODEL
    model_tag = agy_model_tag(chosen_model) if judge_fn is None else chosen_model
    judge = judge_fn or (lambda chunk: agy_critic_batch(chunk, model=chosen_model))

    conn = sqlite3.connect(db_path)
    ensure_v2_schema(conn)
    retriever = HybridWordNetRetriever(conn, embed_dir=embed_dir if embed_dir and embed_dir.exists() else None)
    rows = conn.execute(
        """SELECT synset_id, pos, definition_et, definition_en, layer
           FROM lewn_synsets
           WHERE origin = 'new_le_concept' AND adversarial_status = 'pending'
           ORDER BY synset_id"""
    ).fetchall()
    if limit is not None:
        rows = rows[:limit]

    run_id = "critic_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    meta = harness_metadata(model_tag, CRITIC_BATCH_SCHEMA, agy_critic_batch, version=HARNESS_VERSION)
    stats = {"checked": 0, "merged": 0, "survived": 0, "moved": 0, "hypernym_proposed": 0, "hypernym_accepted": 0}

    payloads = []
    for synset_id, pos, def_et, def_en, layer in rows:
        sense_details = []
        glosses_for_search: list[str] = [def_et] if def_et else []
        for s_lang, s_lem, dev_json in conn.execute(
            "SELECT lang, lemma, dictionary_evidence FROM lewn_senses WHERE synset_id=? AND link_status='active'",
            (synset_id,),
        ).fetchall():
            dev = json.loads(dev_json) if dev_json else {}
            dg = dev.get("dictionary_gloss", "")
            if dg and dg not in glosses_for_search:
                glosses_for_search.append(dg)
            sense_details.append({
                "lang": s_lang, "lemma": s_lem, "gloss": dg,
                "citation": dev.get("citation", ""),
                "example": dev.get("dictionary_example") or (dev.get("corpus_evidence") or {}).get("quote", ""),
            })
        estwn_cands = retriever.candidates_for_unit(
            {"glosses": glosses_for_search, "pos": None, "target_lang": "et"}, top_k=top_k
        )
        lewn_cands = _other_lewn_candidates(conn, synset_id, pos, def_et or "")
        payloads.append({
            "synset_id": synset_id, "pos": pos, "definition_et": def_et or "",
            "definition_en": def_en or "", "senses": sense_details,
            "estwn_candidates": estwn_cands, "lewn_candidates": lewn_cands,
        })

    for i in range(0, len(payloads), batch_size):
        chunk = payloads[i : i + batch_size]
        verdicts_by_id = {v.get("synset_id"): v for v in judge(chunk) if isinstance(v, dict)}
        for item in chunk:
            synset_id = item["synset_id"]
            verdict = verdicts_by_id.get(synset_id)
            if verdict is None:
                continue
            stats["checked"] += 1
            decision = verdict.get("decision")
            reason = (verdict.get("reason") or "").strip()
            sense_rows = conn.execute(
                "SELECT id, lang, lemma, layer FROM lewn_senses WHERE synset_id=? AND link_status='active'",
                (synset_id,),
            ).fetchall()

            def _target_ok(tid: str | None) -> bool:
                if not tid or tid == synset_id:
                    return False
                if tid.startswith("lewn-"):
                    return bool(conn.execute(
                        "SELECT 1 FROM lewn_synsets WHERE synset_id=? AND adversarial_status IN ('pending','survived')",
                        (tid,),
                    ).fetchone())
                return _ensure_estwn_synset(conn, tid) is not None

            target_id = verdict.get("target_synset_id")
            if decision == "merge_all" and _target_ok(target_id):
                for sense in sense_rows:
                    _move_sense(conn, sense, target_id, meta, run_id, reason)
                conn.execute(
                    "UPDATE lewn_synsets SET adversarial_status='merged_to_estwn', adversarial_note=? WHERE synset_id=?",
                    (f"Merged into {target_id}: {reason}", synset_id),
                )
                stats["merged"] += 1
                continue

            if decision == "move_some" and verdict.get("moves"):
                by_key = {(r[1], canonical_lemma(r[2], r[1]).lower()): r for r in sense_rows}
                moved = []
                for mv in verdict["moves"]:
                    mk = (mv["lang"], canonical_lemma(mv["lemma"], mv["lang"]).lower())
                    sense = by_key.get(mk)
                    tid = mv.get("target_synset_id")
                    if sense and sense[0] not in {m[0] for m in moved} and _target_ok(tid):
                        _move_sense(conn, sense, tid, meta, run_id, reason)
                        moved.append(sense)
                stats["moved"] += len(moved)
                remaining = conn.execute(
                    "SELECT COUNT(*) FROM lewn_senses WHERE synset_id=? AND link_status='active'", (synset_id,)
                ).fetchone()[0]
                if moved and remaining == 0:
                    conn.execute(
                        "UPDATE lewn_synsets SET adversarial_status='merged_to_estwn', adversarial_note=? WHERE synset_id=?",
                        (f"All senses moved: {reason}", synset_id),
                    )
                    stats["merged"] += 1
                    continue
                reason = f"{len(moved)} word(s) moved; remainder kept. {reason}"

            hypernym = verdict.get("hypernym_estwn_id")
            if hypernym and conn.execute("SELECT 1 FROM estwn_synsets WHERE synset_id=?", (hypernym,)).fetchone():
                conn.execute(
                    """INSERT OR IGNORE INTO hypernym_proposals (synset_id, target_synset, reason, harness_version, run_id)
                       VALUES (?, ?, ?, ?, ?)""",
                    (synset_id, hypernym, reason[:300], meta["version"], run_id),
                )
                stats["hypernym_proposed"] += 1
            conn.execute(
                """UPDATE lewn_synsets SET adversarial_status='survived', status='verified', adversarial_note=?
                   WHERE synset_id=?""",
                (reason or "No matching EstWN synset found", synset_id),
            )
            conn.execute(
                "UPDATE dict_sense_ledger SET status='survived', updated_at=datetime('now') WHERE synset_id=? AND status='candidate_new'",
                (synset_id,),
            )
            stats["survived"] += 1
        conn.commit()

    conn.close()
    if accept_hypernyms:
        stats["hypernym_accepted"] = accept_hypernym_proposals(db_path)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--embed-dir", type=Path, default=Path("embeddings"))
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=15)
    parser.add_argument("--model", default=None)
    parser.add_argument("--accept-hypernyms", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run_adversarial_critic(
                args.db, embed_dir=args.embed_dir, top_k=args.top_k, limit=args.limit,
                batch_size=args.batch_size, model=args.model, accept_hypernyms=args.accept_hypernyms,
            ),
            indent=2,
            ensure_ascii=False,
        )
    )
