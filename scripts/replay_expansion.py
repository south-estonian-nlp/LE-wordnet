#!/usr/bin/env python3
"""Recheck audited expansion batches with MCP evidence and resumable checkpoints."""

import argparse
import fcntl
import json
from pathlib import Path

from run_batches import DEFAULT_SE_DB, IliSimilarityScorer, fetch_pending_batch, judge_expansion


def replay(manifest: Path, db: Path, se_db: Path, embeddings: Path, limit: int) -> None:
    entries = json.loads(manifest.read_text())["batches"]
    scorer = IliSimilarityScorer(embeddings)
    processed = 0
    try:
        with (manifest.parent / "replay.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for entry in entries:
                original = Path(entry["original"])
                batch = json.loads(original.read_text())
                target = manifest.parent / original.name
                checkpoint = (
                    json.loads(target.read_text()) if target.exists() else {
                        "original_batch_id": batch["batch_id"],
                        "items": [],
                        "agy_runs": [],
                    }
                )
                accepted = {item["estwn_id"] for item in checkpoint["items"]}
                remaining = [item["estwn_id"] for item in batch["items"] if item["estwn_id"] not in accepted]
                if not remaining:
                    continue
                if limit and processed >= limit:
                    break
                processed += 1
                while remaining:
                    candidates = fetch_pending_batch(
                        db, len(remaining), se_db_path=se_db, ili_scorer=scorer,
                        replay_ids=tuple(remaining),
                    )
                    if not candidates:
                        raise RuntimeError(f"{original.stem}: cannot reconstruct {remaining}")
                    print(f"{original.stem}: rechecking {len(candidates)} of {len(remaining)} synsets", flush=True)
                    decisions, receipts = judge_expansion(candidates, replay=True)
                    checkpoint["items"].extend(decisions)
                    checkpoint["agy_runs"].extend(receipts)
                    accepted.update(item["estwn_id"] for item in decisions)
                    remaining = [eid for eid in remaining if eid not in accepted]
                    checkpoint["remaining"] = remaining
                    temporary = target.with_suffix(".tmp")
                    temporary.write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2) + "\n")
                    temporary.replace(target)
                    if len(decisions) != len(candidates):
                        raise RuntimeError(
                            f"{original.stem}: saved {len(decisions)} decisions; "
                            f"{len(remaining)} still require a verified lookup and decision"
                        )
                print(f"{original.stem}: recheck complete ({len(accepted)} synsets)", flush=True)
    finally:
        scorer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--se-db", type=Path, default=DEFAULT_SE_DB)
    parser.add_argument("--embed-dir", type=Path, default=Path("embeddings"))
    parser.add_argument("--max-batches", type=int, default=0)
    args = parser.parse_args()
    replay(args.manifest, args.db, args.se_db, args.embed_dir, args.max_batches)
