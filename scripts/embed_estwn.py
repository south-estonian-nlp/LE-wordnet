#!/usr/bin/env python3
"""Resumable EstWN embedding builder using Voyage AI `voyage-4-large` (2048-d Matryoshka).

Stores embeddings in a flat float32 binary file (`embeddings/estwn_voyage4large.f32`)
and synset IDs in `embeddings/estwn_ids.jsonl` so it is 100% resumable and has zero
heavyweight dependencies (works with or without numpy).

Because `voyage-4-large` and `voyage-4-nano` share the same Matryoshka embedding space,
vectors can be sliced to 512 / 1024 / 2048 dimensions and compared directly with
South Estonian `voyage-4-nano` embeddings.
"""

import argparse
import array
import json
import os
import sqlite3
import time
import urllib.error
import urllib.request
from pathlib import Path

VOYAGE_API_URL = "https://api.voyageai.com/v1/embeddings"
DEFAULT_MODEL = "voyage-4-large"
DEFAULT_DIM = 2048


def embed_texts_voyage(texts: list[str], api_key: str, model: str, dim: int, max_retries: int = 8) -> list[list[float]]:
    payload = json.dumps({
        "input": texts,
        "model": model,
        "input_type": "document",
        "output_dimension": dim,
    }).encode("utf-8")
    for attempt in range(max_retries):
        req = urllib.request.Request(
            VOYAGE_API_URL,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            items = sorted(data["data"], key=lambda x: x["index"])
            return [item["embedding"] for item in items]
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                retry_after = e.headers.get("Retry-After")
                wait = float(retry_after) if retry_after else min(60.0, 2.0 ** (attempt + 1))
                print(f"  [HTTP {e.code}] Rate-limited/transient error, sleeping {wait:.1f}s (attempt {attempt + 1}/{max_retries})...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Exceeded max retries for Voyage API")


def load_done_ids(ids_path: Path) -> set[str]:
    if not ids_path.exists():
        return set()
    done = set()
    with ids_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                done.add(json.loads(line)["synset_id"])
    return done


def load_env_key(env_file: Path | None, key: str = "VOYAGE_API_KEY") -> str:
    val = os.environ.get(key, "")
    if val or not env_file or not env_file.exists():
        return val
    for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == key:
            return v.strip().strip('"').strip("'")
    return ""


def run_embed(
    db_path: Path,
    out_dir: Path,
    model: str = DEFAULT_MODEL,
    dim: int = DEFAULT_DIM,
    batch_size: int = 128,
    limit: int | None = None,
    dry_run: bool = False,
    env_file: Path | None = None,
    delay: float = 0.25,
) -> None:
    api_key = load_env_key(env_file, "VOYAGE_API_KEY")
    if not dry_run and not api_key:
        raise RuntimeError("VOYAGE_API_KEY is not set. Export VOYAGE_API_KEY or pass --env-file / --dry-run.")

    out_dir.mkdir(parents=True, exist_ok=True)
    vec_path = out_dir / "estwn_voyage4large.f32"
    ids_path = out_dir / "estwn_ids.jsonl"
    meta_path = out_dir / "meta.json"

    done_ids = load_done_ids(ids_path)
    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        """
        SELECT f.synset_id, f.pos, f.lemmas, f.definition
        FROM estwn_fts f
        ORDER BY f.synset_id
        """
    ).fetchall()
    conn.close()

    pending = [r for r in rows if r[0] not in done_ids]
    if limit is not None:
        pending = pending[:limit]

    print(f"EstWN total: {len(rows):,} | Already embedded: {len(done_ids):,} | Pending: {len(pending):,}")
    if dry_run or not pending:
        return

    meta_path.write_text(json.dumps({"model": model, "dim": dim}, indent=2), encoding="utf-8")

    t0 = time.time()
    embedded = 0
    with vec_path.open("ab") as vf, ids_path.open("a", encoding="utf-8") as idf:
        for i in range(0, len(pending), batch_size):
            chunk = pending[i : i + batch_size]
            texts = [f"{lemmas}: {defn}" if defn else lemmas for _, _, lemmas, defn in chunk]
            vecs = embed_texts_voyage(texts, api_key, model, dim)

            buf = array.array("f")
            for (synset_id, pos, _, _), vec in zip(chunk, vecs):
                buf.extend(vec)
                idf.write(json.dumps({"synset_id": synset_id, "pos": pos}) + "\n")
            vf.write(buf.tobytes())
            vf.flush()
            idf.flush()

            embedded += len(chunk)
            elapsed = time.time() - t0
            if embedded % (batch_size * 10) == 0 or embedded == len(pending):
                print(f"  Embedded {embedded:,}/{len(pending):,} ({elapsed:.1f}s)")
            if delay > 0 and i + batch_size < len(pending):
                time.sleep(delay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--out-dir", type=Path, default=Path("embeddings"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dim", type=int, default=DEFAULT_DIM)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--delay", type=float, default=0.25)
    args = parser.parse_args()
    run_embed(args.db, args.out_dir, args.model, args.dim, args.batch_size, args.limit, args.dry_run, args.env_file, args.delay)
