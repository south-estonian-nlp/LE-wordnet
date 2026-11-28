#!/usr/bin/env python3
"""Adversarial LLM Critic for Phase 2b (Merge Verification).

Challenges every newly minted `new_le_concept` synset by searching EstWN
(L1 Lemma + L2 FTS5 + L3 Matryoshka Vectors) and asking a critic judge
whether the concept actually fits an existing EstWN synset.

- merge_all: every sense moves into one existing EstWN synset; the `lewn-*` synset is marked `merged_to_estwn`.
- move_some: only the listed words move to existing EstWN synsets; the rest stay as a new concept.
- keep_new: nothing fits; marks `adversarial_status='survived'` and `status='verified'`, optionally with a proposed hypernym.
"""

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from harness import agy_model_tag, ensure_v2_schema, harness_metadata, record_link_event

from search_estwn import EstWNCandidate, search_estwn

JudgeFn = Callable[[dict, list[EstWNCandidate]], dict]

AGY_BIN = os.environ.get("AGY_BIN") or shutil.which("agy") or str(Path.home() / ".local/bin/agy")
AGY_MODEL = os.environ.get("LEWN_AGY_MODEL", "gemini-4-neon-medium")

CRITIC_SCHEMA = json.dumps({
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["merge_all", "move_some", "keep_new"]},
        "target_estwn_id": {"type": ["string", "null"]},  # merge_all: the EstWN synset all senses belong to
        "moves": {  # move_some: only these words belong elsewhere; the rest stay in the new synset
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "lang": {"type": "string"},
                    "lemma": {"type": "string"},
                    "target_estwn_id": {"type": "string"},
                },
                "required": ["lang", "lemma", "target_estwn_id"],
            },
        },
        "hypernym_estwn_id": {"type": ["string", "null"]},  # keep_new: broader EstWN synset it sits under
        "reason": {"type": "string"},
    },
    "required": ["decision", "target_estwn_id", "reason"],
})

def normalize_verdict(verdict: dict) -> dict:
    out = dict(verdict)
    out.setdefault("moves", [])
    return out


def _ensure_target_synset(conn: sqlite3.Connection, target_id: str, layer: str) -> bool:
    estwn_row = conn.execute(
        "SELECT pos, ili, definition FROM estwn_synsets WHERE synset_id = ?", (target_id,)
    ).fetchone()
    if not estwn_row:
        return False
    t_pos, t_ili, t_def = estwn_row
    t_def_en = ""
    has_ili_en = (
        conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ili_en'").fetchone() is not None
    )
    if has_ili_en and t_ili:
        en_row = conn.execute("SELECT en_definition FROM ili_en WHERE ili = ?", (t_ili,)).fetchone()
        if en_row and en_row[0]:
            t_def_en = en_row[0]
    conn.execute(
        """
        INSERT OR IGNORE INTO lewn_synsets (
            synset_id, origin, layer, estwn_id, ili, pos, definition_et, definition_en, status, adversarial_status
        ) VALUES (?, 'estwn_mapped', ?, ?, ?, ?, ?, ?, 'verified', 'n/a')
        """,
        (target_id, layer, target_id, t_ili, t_pos, t_def, t_def_en),
    )
    for rel_type, rel_tgt in conn.execute(
        "SELECT rel_type, target_synset FROM estwn_relations WHERE src_synset = ?", (target_id,)
    ).fetchall():
        conn.execute(
            "INSERT OR IGNORE INTO lewn_relations (src_synset, rel_type, target_synset, origin) "
            "VALUES (?, ?, ?, 'estwn_inherited')",
            (target_id, rel_type, rel_tgt),
        )
    conn.execute(
        "UPDATE estwn_synsets SET status='mapped', updated_at=datetime('now') WHERE synset_id=?", (target_id,)
    )
    return True


def _move_sense(
    conn: sqlite3.Connection, sense: tuple, target_id: str, meta: dict, run_id: str, reason: str
) -> None:
    """Move one sense to ``target_id``. On a unique-key clash the evidence is merged into the
    existing sense instead of being deleted, and the event is logged."""
    s_id, s_lang, s_lemma, s_layer = sense
    dup = conn.execute(
        "SELECT id FROM lewn_senses WHERE synset_id=? AND lang=? AND lemma=? AND layer=?",
        (target_id, s_lang, s_lemma, s_layer),
    ).fetchone()
    # Older minted units have a synset pointer but no sense pointer.
    conn.execute(
        """UPDATE dict_sense_ledger SET synset_id=?, sense_id=?, status='mapped_pass2',
           run_id=?, harness_version=?, updated_at=datetime('now')
           WHERE sense_id=? OR (sense_id IS NULL AND status='candidate_new' AND lang=? AND headword=?
             AND ?='dict_core' AND synset_id=(SELECT synset_id FROM lewn_senses WHERE id=?))""",
        (target_id, dup[0] if dup else s_id, run_id, meta.get("version"), s_id, s_lang, s_lemma, s_layer, s_id),
    )
    if dup:
        conn.execute("UPDATE OR IGNORE sense_evidence SET sense_id=? WHERE sense_id=?", (dup[0], s_id))
        conn.execute("DELETE FROM sense_evidence WHERE sense_id=?", (s_id,))
        conn.execute(
            "UPDATE lewn_senses SET link_status='superseded', superseded_by=? WHERE id=?", (dup[0], s_id)
        )
        conn.execute("DELETE FROM lewn_senses WHERE id=?", (s_id,))
        record_link_event(conn, dup[0], "confirmed", meta, run_id, f"critic merged duplicate sense {s_id}: {reason}")
    else:
        conn.execute(
            "UPDATE lewn_senses SET synset_id=?, model=?, harness_version=?, prompt_hash=?, run_id=?, "
            "confirmed_harness=? WHERE id=?",
            (target_id, meta.get("model"), meta.get("version"), meta.get("prompt_hash"), run_id, meta.get("version"), s_id),
        )
        record_link_event(conn, s_id, "moved", meta, run_id, f"critic moved sense to {target_id}: {reason}")


def accept_hypernym_proposals(db_path: Path, proposal_ids: list[int] | None = None) -> int:
    """Turn proposed hypernyms into relations (explicit step; the critic only proposes)."""
    conn = sqlite3.connect(db_path)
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


def agy_adversarial_judge(synset: dict, candidates: list[EstWNCandidate]) -> dict:
    cand_text = "\n".join(
        f"- {c.synset_id} ({c.pos}) [{c.matched_by}, score={c.score:.2f}] lemmas=({c.lemmas}) def=\"{c.definition}\""
        for c in candidates
    )
    prompt = (
        "You are an adversarial WordNet linguist. Your job is to DISPROVE that the following "
        "South Estonian concept is truly new, by checking if it matches ANY existing Estonian WordNet (EstWN) synset. "
        "Decide per word, not just per synset: merge_all (every word belongs to one EstWN synset; give "
        "target_estwn_id), move_some (only the listed words belong to other EstWN synsets, list them in moves; the "
        "rest remain a genuinely new concept), or keep_new (nothing fits; if a broader EstWN synset exists give it as "
        "hypernym_estwn_id). "
        "Use the `south_estonian` MCP tools (`lookup_words`, `search_parallel_examples`, `get_word_usage_examples`, "
        "`search_corpus`, `analyze_word`, `word_exists_in_bag`) to inspect the word's full dictionary senses and corpus context.\n\n"
        f"Proposed New Synset: {synset['synset_id']} (pos={synset['pos']})\n"
        f"Lemmas: {', '.join(synset['lemmas'])}\n"
        f"Definition (et): {synset['definition_et']}\n"
        f"Definition (en): {synset['definition_en']}\n\n"
        f"Top EstWN Candidates:\n{cand_text}\n\n"
        "Respond strictly with JSON matching the schema."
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
            CRITIC_SCHEMA,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    outer = json.loads(proc.stdout)
    if isinstance(outer, dict) and outer.get("status") == "ERROR":
        raise RuntimeError(f"agy error: {outer.get('error')}")
    for key in ("structured_output", "response", "result"):
        if isinstance(outer, dict) and outer.get(key):
            val = outer[key]
            return json.loads(val) if isinstance(val, str) else val
    return outer


def run_adversarial_critic(
    db_path: Path,
    judge_fn: JudgeFn | None = None,
    embed_dir: Path | None = None,
    top_k: int = 15,
    limit: int | None = None,
    *,
    model: str | None = None,
) -> dict:
    if judge_fn is None:
        judge_fn = agy_adversarial_judge
        model = agy_model_tag(AGY_MODEL)

    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        """
        SELECT synset_id, pos, definition_et, definition_en, layer
        FROM lewn_synsets
        WHERE origin = 'new_le_concept' AND adversarial_status = 'pending'
        ORDER BY synset_id
        """
    ).fetchall()
    if limit is not None:
        rows = rows[:limit]

    ensure_v2_schema(conn)
    run_id = "critic_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    harness = harness_metadata(model, CRITIC_SCHEMA, agy_adversarial_judge)
    stats = {"checked": 0, "merged": 0, "survived": 0, "moved": 0, "hypernym_proposed": 0}

    for synset_id, pos, def_et, def_en, layer in rows:
        lemmas = [
            f"{r[0]} ({r[1]})"
            for r in conn.execute("SELECT lemma, lang FROM lewn_senses WHERE synset_id = ?", (synset_id,)).fetchall()
        ]
        query_text = def_et or " ".join(lemmas)
        candidates = search_estwn(conn, query_text, pos=pos, embed_dir=embed_dir, top_k=top_k)

        verdict = judge_fn(
            {
                "synset_id": synset_id,
                "pos": pos,
                "definition_et": def_et,
                "definition_en": def_en,
                "lemmas": lemmas,
            },
            candidates,
        )
        stats["checked"] += 1

        verdict = normalize_verdict(verdict)
        decision = verdict.get("decision")
        reason = verdict.get("reason", "")
        sense_rows = conn.execute(
            "SELECT id, lang, lemma, layer FROM lewn_senses WHERE synset_id = ?", (synset_id,)
        ).fetchall()

        if decision == "merge_all" and verdict.get("target_estwn_id") and _ensure_target_synset(
            conn, verdict["target_estwn_id"], layer
        ):
            target_id = verdict["target_estwn_id"]
            for sense in sense_rows:
                _move_sense(conn, sense, target_id, harness, run_id, reason)
            conn.execute(
                "UPDATE lewn_synsets SET adversarial_status='merged_to_estwn', adversarial_note=? WHERE synset_id=?",
                (f"Merged into {target_id}: {reason}", synset_id),
            )
            stats["merged"] += 1
            continue

        if decision == "move_some" and verdict["moves"]:
            by_key = {(r[1], r[2].lower()): r for r in sense_rows}
            moved = []
            for move in verdict["moves"]:
                sense = by_key.get((move["lang"], move["lemma"].lower()))
                if sense and sense[0] not in {m[0] for m in moved} and _ensure_target_synset(
                    conn, move["target_estwn_id"], layer
                ):
                    _move_sense(conn, sense, move["target_estwn_id"], harness, run_id, reason)
                    moved.append(sense)
            stats["moved"] += len(moved)
            remaining = conn.execute("SELECT COUNT(*) FROM lewn_senses WHERE synset_id=?", (synset_id,)).fetchone()[0]
            if moved and remaining == 0:
                conn.execute(
                    "UPDATE lewn_synsets SET adversarial_status='merged_to_estwn', adversarial_note=? WHERE synset_id=?",
                    (f"All senses moved: {reason}", synset_id),
                )
                stats["merged"] += 1
                continue
            reason = f"{len(moved)} word(s) moved to existing synsets; remainder kept. {reason}"

        hypernym = verdict.get("hypernym_estwn_id")
        if hypernym and conn.execute("SELECT 1 FROM estwn_synsets WHERE synset_id=?", (hypernym,)).fetchone():
            conn.execute(
                """INSERT OR IGNORE INTO hypernym_proposals (synset_id, target_synset, reason, harness_version, run_id)
                   VALUES (?, ?, ?, ?, ?)""",
                (synset_id, hypernym, reason[:300], harness.get("version"), run_id),
            )
            stats["hypernym_proposed"] += 1
        conn.execute(
            """
            UPDATE lewn_synsets
            SET adversarial_status='survived', status='verified', adversarial_note=?
            WHERE synset_id=?
            """,
            (reason or "No matching EstWN synset found", synset_id),
        )
        stats["survived"] += 1

    conn.commit()
    conn.close()
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--embed-dir", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    res = run_adversarial_critic(args.db, embed_dir=args.embed_dir, top_k=args.top_k, limit=args.limit)
    print(f"Adversarial critic complete: {res}")
