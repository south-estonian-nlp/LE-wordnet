#!/usr/bin/env python3
"""Audit and repair ILI links on mapped `lewn_synsets` against Open English WordNet 2025.

Decisions per flagged synset (`ili_status = 'needs_check'`):
- `keep`: current ILI is conceptually exact -> marks `ili_status = 'verified'`.
- `replace`: current ILI is wrong or missing, and a verified OEWN 2025 ILI is an exact match -> updates `ili`, `definition_en`, marks `ili_status = 'verified'`.
- `clear`: current ILI is wrong (or missing) and no exact OEWN equivalent exists -> clears `ili = ''`, `definition_en = ''`, marks `ili_status = 'cleared'`.

Also provides:
- `IliSimilarityScorer`: zero-dependency cosine similarity lookup over precomputed Voyage 4 Large embeddings.
- `--search <query> --pos <pos>`: fast local OEWN 2025 lookup CLI that `agy` can call during ILI repair.
"""

import argparse
import json
import os
import re
import shutil
import sqlite3
import subprocess
from array import array
from pathlib import Path

AGY_BIN = os.environ.get("AGY_BIN") or shutil.which("agy") or str(Path.home() / ".local/bin/agy")
AGY_MODEL = os.environ.get("LEWN_AGY_MODEL", "gemini-4-neon-medium")
MAX_FIX_ILI_JSON_CHARS = 90_000

POS_MAP: dict[str, set[str]] = {
    "n": {"n"},
    "v": {"v"},
    "a": {"a", "s"},
    "s": {"a", "s"},
    "b": {"r"},
    "r": {"r"},
}

FIX_ILI_SCHEMA = json.dumps({
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "synset_id": {"type": "string"},
                    "action": {"type": "string", "enum": ["keep", "replace", "clear"]},
                    "new_ili": {"type": "string"},
                    "note": {"type": "string"},
                },
                "required": ["synset_id", "action", "note"],
            },
        }
    },
    "required": ["items"],
})


def ensure_ili_columns(conn: sqlite3.Connection) -> None:
    cols = {row[1] for row in conn.execute("PRAGMA table_info(lewn_synsets)")}
    if "ili_status" not in cols:
        conn.execute("ALTER TABLE lewn_synsets ADD COLUMN ili_status TEXT NOT NULL DEFAULT 'ok'")
    if "ili_note" not in cols:
        conn.execute("ALTER TABLE lewn_synsets ADD COLUMN ili_note TEXT DEFAULT ''")


class IliSimilarityScorer:
    """Zero-dependency cosine similarity lookup over precomputed EstWN and PWN Voyage embeddings."""

    def __init__(self, embed_dir: Path | None):
        self.available = False
        self.dim = 0
        self.est_idx: dict[str, int] = {}
        self.pwn_idx: dict[str, int] = {}
        self._est_f = None
        self._pwn_f = None
        if not embed_dir or not embed_dir.exists():
            return
        est_meta_p = embed_dir / "meta.json"
        pwn_meta_p = embed_dir / "pwn_meta.json"
        est_ids_p = embed_dir / "estwn_ids.jsonl"
        pwn_ids_p = embed_dir / "pwn_ids.jsonl"
        est_bin_p = embed_dir / "estwn_voyage4large.f32"
        pwn_bin_p = embed_dir / "pwn_voyage4large.f32"
        if not all(p.is_file() for p in (est_meta_p, pwn_meta_p, est_ids_p, pwn_ids_p, est_bin_p, pwn_bin_p)):
            return
        est_meta = json.loads(est_meta_p.read_text(encoding="utf-8"))
        pwn_meta = json.loads(pwn_meta_p.read_text(encoding="utf-8"))
        if est_meta.get("dim") != pwn_meta.get("dim"):
            return
        self.dim = int(est_meta["dim"])
        for i, line in enumerate(est_ids_p.read_text(encoding="utf-8").splitlines()):
            if line.strip():
                self.est_idx[json.loads(line)["synset_id"]] = i
        for i, line in enumerate(pwn_ids_p.read_text(encoding="utf-8").splitlines()):
            if line.strip():
                self.pwn_idx[json.loads(line)["ili"]] = i
        self._est_f = open(est_bin_p, "rb")
        self._pwn_f = open(pwn_bin_p, "rb")
        self.available = True

    def _read_vec(self, f, idx: int) -> array:
        f.seek(idx * self.dim * 4)
        a = array("f")
        a.frombytes(f.read(self.dim * 4))
        return a

    def similarity(self, estwn_id: str | None, ili: str | None) -> float | None:
        if not self.available or not estwn_id or not ili:
            return None
        ei = self.est_idx.get(estwn_id)
        pi = self.pwn_idx.get(ili)
        if ei is None or pi is None:
            return None
        a = self._read_vec(self._est_f, ei)
        b = self._read_vec(self._pwn_f, pi)
        return float(sum(x * y for x, y in zip(a, b)))

    def close(self) -> None:
        if self._est_f:
            self._est_f.close()
            self._est_f = None
        if self._pwn_f:
            self._pwn_f.close()
            self._pwn_f = None


def _allowed_oewn_pos(pos: str | None) -> set[str]:
    if not pos:
        return set()
    return POS_MAP.get(pos.strip().lower(), {pos.strip().lower()})


def search_oewn(conn: sqlite3.Connection, query: str, pos: str | None = None, limit: int = 12) -> list[dict]:
    """Search all 105k OEWN 2025 synsets in `ili_en` by exact lemma first, then FTS5."""
    q = (query or "").strip()
    if not q:
        return []
    allowed = _allowed_oewn_pos(pos)
    results: list[dict] = []
    seen: set[str] = set()

    has_lemmas = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ili_en_lemmas'"
    ).fetchone() is not None
    has_fts = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ili_en_fts'"
    ).fetchone() is not None

    if has_lemmas:
        if allowed:
            placeholders = ",".join("?" for _ in allowed)
            rows = conn.execute(
                f"""
                SELECT e.ili, e.pos, e.en_lemmas, e.en_definition
                FROM ili_en_lemmas l
                JOIN ili_en e ON e.ili = l.ili
                WHERE l.lemma_lower = ? AND l.pos IN ({placeholders})
                LIMIT ?
                """,
                (q.lower(), *sorted(allowed), limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT e.ili, e.pos, e.en_lemmas, e.en_definition
                FROM ili_en_lemmas l
                JOIN ili_en e ON e.ili = l.ili
                WHERE l.lemma_lower = ?
                LIMIT ?
                """,
                (q.lower(), limit),
            ).fetchall()
        for ili, e_pos, en_lemmas, en_def in rows:
            if ili not in seen:
                seen.add(ili)
                results.append({"ili": ili, "pos": e_pos, "en_lemmas": en_lemmas, "en_definition": en_def})

    if len(results) < limit and has_fts:
        tokens = re.findall(r"[a-zA-Z0-9]+", q.lower())
        if tokens:
            fts_q = " AND ".join(f'"{t}"' for t in tokens[:6])
            if allowed:
                placeholders = ",".join("?" for _ in allowed)
                rows = conn.execute(
                    f"""
                    SELECT ili, pos, en_lemmas, en_definition
                    FROM ili_en_fts
                    WHERE ili_en_fts MATCH ? AND pos IN ({placeholders})
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (fts_q, *sorted(allowed), limit * 2),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT ili, pos, en_lemmas, en_definition
                    FROM ili_en_fts
                    WHERE ili_en_fts MATCH ?
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (fts_q, limit * 2),
                ).fetchall()
            for ili, e_pos, en_lemmas, en_def in rows:
                if ili not in seen:
                    seen.add(ili)
                    results.append({"ili": ili, "pos": e_pos, "en_lemmas": en_lemmas, "en_definition": en_def})
                    if len(results) >= limit:
                        break
    return results


def gather_oewn_candidates(
    conn: sqlite3.Connection, pos: str, current_ili: str, limit: int = 12
) -> list[dict]:
    """Pre-fetch same-POS OEWN sibling senses sharing lemmas with `current_ili`."""
    if not current_ili:
        return []
    row = conn.execute("SELECT en_lemmas FROM ili_en WHERE ili = ?", (current_ili,)).fetchone()
    if not row or not row[0]:
        return []
    raw_lemmas = [w.strip() for w in row[0].split(",") if w.strip()]
    # Include base last-word surname/headword tokens (e.g. "Stephen Crane" -> "crane")
    queries: list[str] = []
    for lem in raw_lemmas[:6]:
        queries.append(lem)
        parts = lem.split()
        if len(parts) > 1:
            queries.append(parts[-1])
    candidates: list[dict] = []
    seen = {current_ili}
    for q in dict.fromkeys(w.lower() for w in queries):
        for cand in search_oewn(conn, q, pos=pos, limit=limit):
            if cand["ili"] not in seen:
                seen.add(cand["ili"])
                candidates.append(cand)
                if len(candidates) >= limit:
                    return candidates
    return candidates


def flag_existing_synsets(db_path: Path, embed_dir: Path | None = None, max_sim: float = 0.70) -> int:
    """Flag existing `lewn_synsets` with `ili == ''` or `cosine_sim < max_sim` as `ili_status = 'needs_check'`."""
    conn = sqlite3.connect(db_path)
    ensure_ili_columns(conn)
    scorer = IliSimilarityScorer(embed_dir)
    rows = conn.execute(
        """
        SELECT synset_id, estwn_id, ili
        FROM lewn_synsets
        WHERE ili_status = 'ok' AND adversarial_status != 'merged_to_estwn'
        """
    ).fetchall()
    flagged = 0
    for sid, estwn_id, ili in rows:
        if not ili:
            conn.execute(
                "UPDATE lewn_synsets SET ili_status='needs_check', ili_note='missing_ili' WHERE synset_id=?",
                (sid,),
            )
            flagged += 1
        else:
            sim = scorer.similarity(estwn_id or sid, ili)
            if sim is not None and sim < max_sim:
                conn.execute(
                    "UPDATE lewn_synsets SET ili_status='needs_check', ili_note=? WHERE synset_id=?",
                    (f"low_sim:{sim:.3f}", sid),
                )
                flagged += 1
    conn.commit()
    total_queue = conn.execute(
        "SELECT COUNT(*) FROM lewn_synsets WHERE ili_status='needs_check' AND adversarial_status != 'merged_to_estwn'"
    ).fetchone()[0]
    scorer.close()
    conn.close()
    print(f"Flagged {flagged} additional synsets (total needs_check queue: {total_queue}).")
    return total_queue


def _serialize_items(items: list[dict]) -> str:
    body = ",\n".join(json.dumps(item, ensure_ascii=False, separators=(",", ":")) for item in items)
    return f"[\n{body}\n]"


def fetch_flagged_batch(
    conn: sqlite3.Connection,
    batch_size: int = 20,
    max_json_chars: int = MAX_FIX_ILI_JSON_CHARS,
    db_path: Path = Path("lewn.db"),
) -> list[dict]:
    rows = conn.execute(
        """
        SELECT s.synset_id, s.origin, s.estwn_id, s.pos, s.ili, s.definition_et, s.ili_note
        FROM lewn_synsets s
        WHERE s.ili_status = 'needs_check' AND s.adversarial_status != 'merged_to_estwn'
        ORDER BY s.synset_id
        LIMIT ?
        """,
        (batch_size,),
    ).fetchall()
    items: list[dict] = []
    running_chars = 4
    for sid, origin, estwn_id, pos, cur_ili, def_et, ili_note in rows:
        et_lemmas = []
        if estwn_id:
            et_lemmas = [r[0] for r in conn.execute("SELECT lemma FROM estwn_lemmas WHERE synset_id=?", (estwn_id,)).fetchall()]
        le_senses = [
            f"{lang}:{lem}"
            for lang, lem in conn.execute(
                "SELECT lang, lemma FROM lewn_senses WHERE synset_id=? ORDER BY lang, lemma LIMIT 8",
                (sid,),
            ).fetchall()
        ]
        cur_en = None
        if cur_ili:
            r = conn.execute("SELECT pos, en_lemmas, en_definition FROM ili_en WHERE ili=?", (cur_ili,)).fetchone()
            if r:
                cur_en = {"ili": cur_ili, "pos": r[0], "en_lemmas": r[1], "en_definition": r[2]}
        item = {
            "synset_id": sid,
            "origin": origin,
            "pos": pos,
            "estwn_lemmas": ", ".join(et_lemmas),
            "south_estonian_senses": le_senses,
            "definition_et": def_et,
            "flag_reason": ili_note,
            "current_ili": cur_en,
            "oewn_candidates": gather_oewn_candidates(conn, pos, cur_ili, limit=12),
        }
        item_chars = len(json.dumps(item, ensure_ascii=False, separators=(",", ":"))) + 2
        if items and max_json_chars > 0 and (running_chars + item_chars) > max_json_chars:
            break
        items.append(item)
        running_chars += item_chars
    return items


def run_agy_fix_ili_batch(items: list[dict], db_path: Path) -> dict:
    prompt = (
        "You are auditing and repairing Open English WordNet 2025 ILI links for Estonian / South Estonian WordNet synsets.\n\n"
        "For EACH item, compare the Estonian synset (`estwn_lemmas`, `definition_et`, `pos`) against `current_ili` and `oewn_candidates`.\n"
        "You MUST choose one of three actions:\n"
        "1. `keep`: `current_ili` is ALREADY an exact conceptual equivalent (same meaning and compatible POS: EstWN a=OEWN a/s, EstWN b=OEWN r). "
        "Note: Do NOT reject a valid match just because the Estonian definition is short or terse (e.g. 'peatäi muna' = 'nit', 'ilma kojata tigu' = 'slug').\n"
        "2. `replace`: `current_ili` is wrong OR missing (`null`), AND you found an EXACT conceptual equivalent in Open English WordNet 2025. "
        "Set `new_ili` to that verified OEWN `ili` (e.g. `i45946`).\n"
        "   - First check `oewn_candidates`.\n"
        "   - If the right English concept is NOT in `oewn_candidates`, you MAY run this fast local lookup command to search all 105,030 OEWN 2025 synsets:\n"
        f"     `python3 scripts/fix_ili.py --db {db_path} --search \"<english lemma or keywords>\" --pos <pos>`\n"
        "   - NEVER invent or guess an `ili` ID — ONLY use an `ili` returned in `oewn_candidates` or by `--search`.\n"
        "   - Be STRICT: only `replace` for an EXACT conceptual equivalent (never a hypernym, hyponym, or loose near-synonym).\n"
        "3. `clear`: `current_ili` is wrong (or missing) AND no exact OEWN 2025 equivalent exists (e.g. regional/cultural concept or untranslatable nuance).\n\n"
        "Return exactly one decision per input item, preserving `synset_id`.\n\n"
        f"Flagged Synsets Batch:\n{_serialize_items(items)}"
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
            FIX_ILI_SCHEMA,
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode:
        raise RuntimeError(f"agy exited with status {proc.returncode}")
    outer = json.loads(proc.stdout)
    if isinstance(outer, dict) and outer.get("status") == "ERROR":
        raise RuntimeError(f"agy error: {outer.get('error')}")
    for key in ("structured_output", "response", "result"):
        if isinstance(outer, dict) and outer.get(key):
            val = outer[key]
            return json.loads(val) if isinstance(val, str) else val
    return outer


def run_fix_ili(
    db_path: Path,
    embed_dir: Path | None = None,
    batch_size: int = 20,
    max_batches: int = 0,
    min_queue: int = 1,
) -> dict:
    conn = sqlite3.connect(db_path)
    ensure_ili_columns(conn)
    stats = {"batches": 0, "kept": 0, "replaced": 0, "cleared": 0, "invalid_rejected": 0}

    while True:
        if max_batches > 0 and stats["batches"] >= max_batches:
            break
        queue_len = conn.execute(
            "SELECT COUNT(*) FROM lewn_synsets WHERE ili_status='needs_check' AND adversarial_status != 'merged_to_estwn'"
        ).fetchone()[0]
        if queue_len < min_queue:
            break

        pending = fetch_flagged_batch(conn, batch_size=batch_size, db_path=db_path)
        if not pending:
            break

        stats["batches"] += 1
        print(f"[fix_ili batch {stats['batches']}] Auditing {len(pending)} flagged synsets ({queue_len} in queue)...")
        judged_items = None
        for attempt in range(1, 4):
            expected_ids = sorted(item["synset_id"] for item in pending)
            try:
                judged = run_agy_fix_ili_batch(pending, db_path)
                candidate_items = judged.get("items", [])
                returned_ids = sorted(item.get("synset_id", "") for item in candidate_items)
                if returned_ids == expected_ids:
                    judged_items = candidate_items
                    break
                missing = sorted(set(expected_ids) - set(returned_ids))
                print(
                    f"[fix_ili batch {stats['batches']} attempt {attempt}] ID mismatch "
                    f"(expected {len(expected_ids)}, got {len(returned_ids)}; missing={missing}); retrying..."
                )
            except Exception as exc:
                print(f"[fix_ili batch {stats['batches']} attempt {attempt}] Error: {exc}; retrying...")
            if len(pending) > 4:
                pending = pending[: len(pending) // 2]
                print(f"[fix_ili batch {stats['batches']}] Splitting batch to {len(pending)} synsets for retry...")

        if judged_items is None:
            conn.close()
            raise ValueError(f"fix_ili batch {stats['batches']} failed after 3 attempts")

        pending_by_id = {item["synset_id"]: item for item in pending}
        for dec in judged_items:
            sid = dec["synset_id"]
            action = dec["action"]
            note = (dec.get("note") or "").strip()
            meta = pending_by_id[sid]
            old_ili = (meta["current_ili"] or {}).get("ili", "")
            allowed_pos = _allowed_oewn_pos(meta["pos"])

            if action == "keep" and old_ili:
                en_row = conn.execute("SELECT en_definition FROM ili_en WHERE ili=?", (old_ili,)).fetchone()
                en_def = en_row[0] if en_row else ""
                conn.execute(
                    """
                    UPDATE lewn_synsets
                    SET ili_status='verified',
                        definition_en=COALESCE(NULLIF(definition_en, ''), ?),
                        ili_note=?
                    WHERE synset_id=?
                    """,
                    (en_def, f"kept:{note}"[:240], sid),
                )
                stats["kept"] += 1
            elif action == "replace":
                new_ili = (dec.get("new_ili") or "").strip()
                en_row = conn.execute(
                    "SELECT pos, en_definition FROM ili_en WHERE ili=?", (new_ili,)
                ).fetchone()
                if en_row and (not allowed_pos or not en_row[0] or en_row[0] in allowed_pos):
                    conn.execute(
                        """
                        UPDATE lewn_synsets
                        SET ili=?, definition_en=?, ili_status='verified', ili_note=?
                        WHERE synset_id=?
                        """,
                        (new_ili, en_row[1], f"replaced:{old_ili or 'none'}->{new_ili} ({note})"[:240], sid),
                    )
                    stats["replaced"] += 1
                else:
                    # Reject hallucinated or POS-incompatible ILI; clear instead of keeping bad ILI
                    conn.execute(
                        """
                        UPDATE lewn_synsets
                        SET ili='', definition_en='', ili_status='cleared', ili_note=?
                        WHERE synset_id=?
                        """,
                        (f"cleared_invalid_replacement:{new_ili} ({note})"[:240], sid),
                    )
                    stats["invalid_rejected"] += 1
                    stats["cleared"] += 1
            else:
                conn.execute(
                    """
                    UPDATE lewn_synsets
                    SET ili='', definition_en='', ili_status='cleared', ili_note=?
                    WHERE synset_id=?
                    """,
                    (f"cleared:{old_ili or 'none'} ({note})"[:240], sid),
                )
                stats["cleared"] += 1
        conn.commit()
        print(
            f"[fix_ili batch {stats['batches']}] Done: "
            f"kept={stats['kept']}, replaced={stats['replaced']}, cleared={stats['cleared']}"
        )

    conn.close()
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--embed-dir", type=Path, default=Path("embeddings"))
    parser.add_argument("--search", default=None, help="Search OEWN 2025 in ili_en and exit")
    parser.add_argument("--pos", default=None, help="POS filter for --search (n, v, a, b)")
    parser.add_argument("--flag-below", type=float, default=None, help="Flag existing lewn_synsets with cosine_sim < threshold")
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--max-batches", type=int, default=0)
    args = parser.parse_args()

    if args.search:
        c = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
        print(json.dumps(search_oewn(c, args.search, pos=args.pos), ensure_ascii=False, indent=2))
        c.close()
    else:
        if args.flag_below is not None:
            flag_existing_synsets(args.db, args.embed_dir, max_sim=args.flag_below)
        res = run_fix_ili(args.db, args.embed_dir, batch_size=args.batch_size, max_batches=args.max_batches)
        print(f"fix_ili summary: {res}")
