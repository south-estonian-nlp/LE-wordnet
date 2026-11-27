#!/usr/bin/env python3
"""Resumable PWN/OEWN embedding builder using Voyage AI `voyage-4-large` (2048-d Matryoshka).

Uses `vro-corpora`'s exact rolling-window RateLimiter, 429 RPM/TPM header/body parsing,
and dynamic token/byte-budget batch splitting.
"""

import argparse
import array
import json
import re
import sqlite3
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path

from embed_estwn import DEFAULT_DIM, DEFAULT_MODEL, VOYAGE_API_URL, load_env_key

KEY_NAMES = (
    ("VOYAGE_API_KEY", "voyage_api_key"),
    ("VOYAGE_API_KEY2", "voyage_api_key2", "VOYAGE_API_KEY_2", "voyage_api_key_2"),
    ("VOYAGE_API_KEY3", "voyage_api_key3", "VOYAGE_API_KEY_3", "voyage_api_key_3"),
)


def load_api_keys(env_file: Path | None) -> list[str]:
    keys: list[str] = []
    seen: set[str] = set()
    for aliases in KEY_NAMES:
        for name in aliases:
            val = load_env_key(env_file, name)
            if val and val not in seen:
                seen.add(val)
                keys.append(val)
                break
    return keys


def load_done_ilis(ids_path: Path) -> set[str]:
    if not ids_path.exists():
        return set()
    done = set()
    with ids_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                done.add(json.loads(line)["ili"])
    return done


def reported_limits(body: str) -> dict[str, int]:
    result: dict[str, int] = {}
    for amount, suffix, unit in re.findall(r"\b([\d,.]+)\s*([KM]?)\s*(RPM|TPM)\b", body, re.I):
        value = int(float(amount.replace(",", "")) * {"": 1, "K": 1000, "M": 1000000}[suffix.upper()])
        if value > 0:
            result[unit.upper()] = min(result.get(unit.upper(), value), value)
    return result


class RateLimiter:
    def __init__(self, rpm: int = 60, tpm: int = 3000000, window: float = 60.0) -> None:
        self.rpm = rpm
        self.tpm = tpm
        self.window = window
        self.events: deque[tuple[float, int]] = deque()
        self.blocked_until = 0.0

    def acquire(self, cost: int) -> None:
        while True:
            now = time.monotonic()
            while self.events and self.events[0][0] <= now - self.window:
                self.events.popleft()
            used = sum(n for _, n in self.events)
            if now >= self.blocked_until and len(self.events) < self.rpm and used + cost <= self.tpm:
                self.events.append((now, cost))
                return
            deadline = max(
                self.blocked_until,
                self.events[0][0] + self.window if self.events else now + 0.05,
            )
            time.sleep(max(0.05, min(1.0, deadline - now)))

    def block(self, seconds: float) -> None:
        self.blocked_until = max(self.blocked_until, time.monotonic() + seconds)

    def lower_rpm(self, rpm: int) -> bool:
        prev = self.rpm
        self.rpm = min(self.rpm, rpm)
        return self.rpm < prev

    def lower_tpm(self, tpm: int) -> bool:
        prev = self.tpm
        self.tpm = min(self.tpm, tpm)
        return self.tpm < prev


def estimate_tokens(text: str) -> int:
    # Conservative bound: UTF-8 bytes / 2 + 8 overhead tokens per item
    return max(1, len(text.encode("utf-8")) // 2 + 8)


def make_batches(items: list[tuple], max_items: int, token_limit: int) -> list[tuple[list[tuple], int]]:
    out = []
    batch: list[tuple] = []
    cost = 0
    for item in items:
        est = estimate_tokens(item[4])
        if batch and (len(batch) >= max_items or cost + est > token_limit):
            out.append((batch, cost))
            batch = []
            cost = 0
        batch.append(item)
        cost += est
    if batch:
        out.append((batch, cost))
    return out


def post_voyage(texts: list[str], api_key: str, model: str, dim: int) -> list[list[float]]:
    payload = json.dumps({
        "input": texts,
        "model": model,
        "input_type": "document",
        "output_dimension": dim,
    }).encode("utf-8")
    req = urllib.request.Request(
        VOYAGE_API_URL,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    items = sorted(data["data"], key=lambda x: x["index"])
    return [item["embedding"] for item in items]


def run_embed(
    db_path: Path,
    out_dir: Path,
    model: str = DEFAULT_MODEL,
    dim: int = DEFAULT_DIM,
    batch_size: int = 512,
    rpm: int = 60,
    tpm: int = 3000000,
    limit: int | None = None,
    dry_run: bool = False,
    env_file: Path | None = None,
) -> None:
    keys = load_api_keys(env_file)
    if not dry_run and not keys:
        raise RuntimeError("VOYAGE_API_KEY is not set.")

    out_dir.mkdir(parents=True, exist_ok=True)
    vec_path = out_dir / "pwn_voyage4large.f32"
    ids_path = out_dir / "pwn_ids.jsonl"
    meta_path = out_dir / "pwn_meta.json"

    done_ilis = load_done_ilis(ids_path)
    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT ili, pwn_synset_id, pos, lemmas, definition FROM pwn_synsets ORDER BY ili"
    ).fetchall()
    conn.close()

    pending_raw = [r for r in rows if r[0] not in done_ilis]
    if limit is not None:
        pending_raw = pending_raw[:limit]

    pending = [
        (ili, pwn_id, pos, lemmas, f"{lemmas}: {defn}" if defn else lemmas)
        for ili, pwn_id, pos, lemmas, defn in pending_raw
    ]

    print(
        f"PWN total: {len(rows):,} | Already embedded: {len(done_ilis):,} | "
        f"Pending: {len(pending):,} | Keys: {len(keys)} | Pacing: {rpm} RPM / {tpm:,} TPM"
    )
    if dry_run or not pending:
        return

    meta_path.write_text(json.dumps({"model": model, "dim": dim}, indent=2), encoding="utf-8")

    limiter = RateLimiter(rpm=rpm, tpm=tpm)
    t0 = time.time()
    embedded = 0
    idx = 0
    key_idx = 0

    with vec_path.open("ab") as vf, ids_path.open("a", encoding="utf-8") as idf:
        while idx < len(pending):
            token_budget = min(100000, limiter.tpm)
            chunk_batches = make_batches(pending[idx:], batch_size, token_budget)
            chunk, cost = chunk_batches[0]
            texts = [item[4] for item in chunk]

            limiter.acquire(cost)
            api_key = keys[key_idx % len(keys)]
            key_idx += 1

            try:
                vecs = post_voyage(texts, api_key, model, dim)
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="ignore")
                if e.code == 429:
                    caps = reported_limits(body)
                    if "RPM" in caps and limiter.lower_rpm(caps["RPM"]):
                        print(f"  [cap] Provider reported {caps['RPM']} RPM; pacing adjusted.", flush=True)
                    if "TPM" in caps and limiter.lower_tpm(caps["TPM"]):
                        print(f"  [cap] Provider reported {caps['TPM']:,} TPM; batch budget adjusted.", flush=True)
                    retry_after = e.headers.get("Retry-After")
                    wait = float(retry_after) if retry_after else 20.0
                    print(f"  [HTTP 429] {body.strip()[:200]} (cooling {wait:.0f}s)", flush=True)
                    limiter.block(wait)
                    continue
                elif e.code in (500, 502, 503, 504):
                    limiter.block(5.0)
                    continue
                raise

            buf = array.array("f")
            for (ili, pwn_id, pos, _, _), vec in zip(chunk, vecs):
                buf.extend(vec)
                idf.write(json.dumps({"ili": ili, "pwn_synset_id": pwn_id, "pos": pos}) + "\n")
            vf.write(buf.tobytes())
            vf.flush()
            idf.flush()

            idx += len(chunk)
            embedded += len(chunk)
            elapsed = time.time() - t0
            print(f"  Embedded {embedded:,}/{len(pending):,} (batch={len(chunk)}, ~{cost:,} tok, {elapsed:.1f}s)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--out-dir", type=Path, default=Path("embeddings"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dim", type=int, default=DEFAULT_DIM)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--rpm", type=int, default=60)
    parser.add_argument("--tpm", type=int, default=3000000)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--env-file", type=Path, default=None)
    args = parser.parse_args()
    run_embed(args.db, args.out_dir, args.model, args.dim, args.batch_size, args.rpm, args.tpm, args.limit, args.dry_run, args.env_file)
