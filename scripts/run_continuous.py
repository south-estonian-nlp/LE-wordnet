#!/usr/bin/env python3
"""Continuous, resumable LE-WordNet pipeline runner for agy, Codex, and Claude Code.

Runs frequency-first across Pass 1 (`sense`) -> Pass 2 (`mwe`) -> `legacy` audit,
committing atomically to `lewn.db` after every single batch.

- Press Ctrl+C at any time: all completed batches are already safely committed.
- Automatically stops cleanly when the CLI reports quota / rate-limit exhaustion.
- Re-run `make run-agy`, `make run-codex`, or `make run-claude` anytime to pick up right where you left off.
"""

from __future__ import annotations

import argparse
import json
import signal
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from agy_call import BACKEND_MODELS, QuotaExhaustedError
from build_ledger import DEFAULT_SE_DB
from dossier_pass import (
    DOSSIER_SCHEMA,
    JudgeFn,
    _pack_dossier_batches,
    _select_dossier_keys,
    apply_dossier_reply,
    build_dossier,
    build_dossier_prompt,
    make_dossier_judge,
)
from harness import HARNESS_VERSION, agy_model_tag, ensure_v2_schema, harness_metadata
from retrieval import HybridWordNetRetriever, SouthEstonianIndex


def _fmt_tok(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


def run_continuous(
    db_path: Path,
    se_db_path: Path = DEFAULT_SE_DB,
    *,
    embed_dir: Path | None = Path("embeddings"),
    backend: str = "agy",
    model: str | None = None,
    phase: str = "all",
    lang: str | None = None,
    source: str | None = None,
    batch_size: int = 15,
    max_batches: int | None = None,
    max_consecutive_errors: int = 3,
    judge_fn: JudgeFn | None = None,
    ekilex_lookup: Callable[[str], list[dict]] | None = None,
    quiet: bool = False,
) -> dict:
    """Run the Word-Dossier pipeline continuously until complete, Ctrl+C, or quota stop."""
    conn = sqlite3.connect(db_path)
    ensure_v2_schema(conn)
    se_idx = SouthEstonianIndex(se_db_path)
    retriever = HybridWordNetRetriever(conn, embed_dir=embed_dir if embed_dir and embed_dir.exists() else None)

    model_name = model or BACKEND_MODELS[backend]
    judge = judge_fn or make_dossier_judge(backend)
    model_tag = f"{backend}:{model_name}" if backend != "agy" else agy_model_tag(model_name)
    meta = harness_metadata(model_tag, DOSSIER_SCHEMA, build_dossier_prompt, version=HARNESS_VERSION)
    run_id = f"cont_{backend}_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    stages = ["sense", "mwe", "legacy"] if phase == "all" else [phase]

    # Signal state: interrupt immediately during LLM call, defer during SQLite commit
    stop_requested = False
    in_commit = False

    def _handle_sig(signum, frame):
        nonlocal stop_requested
        stop_requested = True
        if not in_commit:
            try:
                conn.interrupt()
            except Exception:
                pass
            raise KeyboardInterrupt()

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    t_start = time.monotonic()
    summary = {
        "run_id": run_id,
        "backend": backend,
        "model": model_name,
        "stop_reason": "completed",
        "stop_detail": "",
        "batches": 0,
        "dossiers": 0,
        "links_applied": 0,
        "links_rejected": 0,
        "unmatched_queued": 0,
        "ambiguous": 0,
        "not_lexical": 0,
        "no_match": 0,
        "legacy_confirmed": 0,
        "legacy_superseded": 0,
        "tokens": {"input": 0, "output": 0, "thinking": 0, "cache_read": 0, "total": 0},
        "wall_s": 0.0,
    }

    if not quiet:
        print(
            f"═══ LE-WordNet Continuous Runner [{backend} / {model_name}] ═══\n"
            f"Stages: {' -> '.join(stages)}  |  Batch cap: {batch_size} dossiers / 40 units / 45k chars\n"
            f"Press Ctrl+C anytime — progress commits to {db_path} after every batch.\n",
            flush=True,
        )

    attempted_keys: set[tuple[str, str, str]] = set()
    consecutive_errors = 0

    try:
        for stage in stages:
            if stop_requested:
                break
            review_legacy = stage == "legacy"
            unit_kind = "sense" if stage == "legacy" else stage
            if not quiet:
                print(f"── Stage: {stage} ──", flush=True)

            while not stop_requested:
                if max_batches is not None and summary["batches"] >= max_batches:
                    summary["stop_reason"] = "max_batches"
                    stop_requested = True
                    break

                # Pull extra candidates so we can skip any already-attempted dossier in this session
                fetch_n = max(batch_size * 4, 60) + len(attempted_keys)
                raw_keys = _select_dossier_keys(
                    conn,
                    lang=lang,
                    source=source,
                    unit_kind=unit_kind,
                    review_legacy=review_legacy,
                    limit=fetch_n,
                )
                fresh_keys = [(l, lem) for (l, lem) in raw_keys if (stage, l, lem) not in attempted_keys]
                if not fresh_keys:
                    if not quiet:
                        print(f"  Stage '{stage}' has no remaining dossiers.", flush=True)
                    break

                # Build enough dossiers to fill 1-2 clean batches without over-fetching
                target_built = batch_size * 2
                if not quiet:
                    print(f"  [prep] building up to {target_built} dossiers...", flush=True)
                t_prep = time.monotonic()
                built: list[dict] = []
                for d_lang, d_lem in fresh_keys:
                    attempted_keys.add((stage, d_lang, d_lem))
                    d = build_dossier(
                        conn,
                        se_idx,
                        retriever,
                        d_lang,
                        d_lem,
                        unit_kind=unit_kind,
                        review_legacy=review_legacy,
                        ekilex_lookup=ekilex_lookup,
                    )
                    if d:
                        built.append(d)
                    if len(built) >= target_built:
                        break

                if not built:
                    continue

                chunks = _pack_dossier_batches(built, max_dossiers=batch_size)
                if not quiet:
                    prep_s = time.monotonic() - t_prep
                    print(
                        f"  [prep] built {len(built)} dossiers in {prep_s:.1f}s -> {len(chunks)} batch(es)",
                        flush=True,
                    )

                for chunk in chunks:
                    if stop_requested:
                        break
                    if max_batches is not None and summary["batches"] >= max_batches:
                        summary["stop_reason"] = "max_batches"
                        stop_requested = True
                        break

                    if not quiet:
                        next_batch = summary["batches"] + 1
                        chunk_units = sum(len(d["units"]) for d in chunk)
                        chunk_chars = sum(len(json.dumps(d["prompt_view"], ensure_ascii=False)) for d in chunk)
                        print(
                            f"  [batch {next_batch:>3} | {stage:<6} | {len(chunk):>2} dossiers, "
                            f"{chunk_units} units, {chunk_chars / 1000:.1f}k chars] "
                            f"calling {backend} ({model_name})...",
                            flush=True,
                        )

                    try:
                        payload, call_meta = judge([d["prompt_view"] for d in chunk], model_name)
                        consecutive_errors = 0
                    except QuotaExhaustedError as exc:
                        summary["stop_reason"] = "quota_exhausted"
                        summary["stop_detail"] = str(exc)
                        if not quiet:
                            print(
                                f"\n! Quota / rate limit reached ({backend}): {exc}\n"
                                f"  All prior batches are safely saved in {db_path}.",
                                flush=True,
                            )
                        stop_requested = True
                        break
                    except KeyboardInterrupt:
                        summary["stop_reason"] = "interrupted"
                        stop_requested = True
                        break
                    except Exception as exc:
                        consecutive_errors += 1
                        if not quiet:
                            print(
                                f"  [warn] batch error ({consecutive_errors}/{max_consecutive_errors}): {exc}",
                                flush=True,
                            )
                        if consecutive_errors >= max_consecutive_errors:
                            summary["stop_reason"] = "consecutive_errors"
                            summary["stop_detail"] = str(exc)
                            stop_requested = True
                            break
                        time.sleep(3)
                        continue

                    usage = call_meta.get("usage") or {}
                    b_tok = int(usage.get("total_tokens") or 0)
                    b_sec = float(call_meta.get("elapsed_s") or 0.0)
                    usage_str = json.dumps(usage, ensure_ascii=False) if usage else None

                    for k_src, k_dst in (
                        ("input_tokens", "input"),
                        ("output_tokens", "output"),
                        ("thinking_tokens", "thinking"),
                        ("cache_read_tokens", "cache_read"),
                        ("total_tokens", "total"),
                    ):
                        summary["tokens"][k_dst] += int(usage.get(k_src) or 0)

                    # Atomic commit section: defer Ctrl+C until commit completes
                    in_commit = True
                    b_links = b_rej = b_unm = b_skip = b_leg_c = b_leg_s = 0
                    try:
                        replies_by_key = {
                            r.get("dossier_key"): r for r in (payload.get("dossiers") or []) if isinstance(r, dict)
                        }
                        for idx_in_chunk, d in enumerate(chunk):
                            rep = replies_by_key.get(d["dossier_key"])
                            if not rep:
                                continue
                            d_stats = apply_dossier_reply(
                                conn,
                                se_idx,
                                d,
                                rep,
                                meta,
                                run_id,
                                usage_json=usage_str if idx_in_chunk == 0 else None,
                            )
                            b_links += d_stats["links_applied"]
                            b_rej += d_stats["links_rejected"]
                            b_unm += d_stats["unmatched_queued"]
                            b_skip += d_stats["ambiguous"] + d_stats["not_lexical"] + d_stats["no_match"]
                            b_leg_c += d_stats["legacy_confirmed"]
                            b_leg_s += d_stats["legacy_superseded"]
                            for k, v in d_stats.items():
                                summary[k] += v
                        conn.commit()
                    finally:
                        in_commit = False

                    summary["batches"] += 1
                    summary["dossiers"] += len(chunk)

                    if not quiet:
                        extra = f", {b_leg_c} conf/{b_leg_s} sup" if review_legacy else ""
                        rej_str = f", {b_rej} rej" if b_rej else ""
                        print(
                            f"  [batch {summary['batches']:>3} | {stage:<6} | {len(chunk):>2} dossiers | "
                            f"+{b_links} links, {b_unm} unm, {b_skip} skip{extra}{rej_str} | "
                            f"{_fmt_tok(b_tok):>6} tok | {b_sec:5.1f}s | "
                            f"total: {summary['dossiers']} dossiers, +{summary['links_applied']} links]",
                            flush=True,
                        )

                    if stop_requested:
                        summary["stop_reason"] = "interrupted"
                        break
    except KeyboardInterrupt:
        summary["stop_reason"] = "interrupted"
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        summary["wall_s"] = round(time.monotonic() - t_start, 1)
        active_now = conn.execute("SELECT COUNT(*) FROM lewn_senses WHERE link_status='active'").fetchone()[0]
        se_idx.close()
        conn.close()

    if not quiet:
        other = "make run-codex" if backend == "agy" else "make run-agy"
        print(
            f"\n═══ Session Saved ({summary['stop_reason']}) ═══\n"
            f"  Batches: {summary['batches']}  |  Dossiers: {summary['dossiers']}  |  "
            f"Wall: {summary['wall_s']}s  |  Tokens: {_fmt_tok(summary['tokens']['total'])}\n"
            f"  Links: +{summary['links_applied']} (rejected {summary['links_rejected']})  |  "
            f"Unmatched queued: {summary['unmatched_queued']}  |  "
            f"Legacy: {summary['legacy_confirmed']} confirmed, {summary['legacy_superseded']} superseded\n"
            f"  Active senses in {db_path}: {active_now:,}\n"
            f"  Run `make stats` for full progress, or resume with `make run-{backend}` / `{other}`.",
            flush=True,
        )
        if summary["stop_reason"] == "completed" and phase == "all":
            print(
                "  All Pass 1, Pass 2, and Legacy dossiers are done! Run `make concepts-mint` next.",
                flush=True,
            )

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--se-db", type=Path, default=DEFAULT_SE_DB)
    parser.add_argument("--embed-dir", type=Path, default=Path("embeddings"))
    parser.add_argument("--backend", choices=BACKEND_MODELS, default="agy")
    parser.add_argument("--model", default=None)
    parser.add_argument("--phase", choices=["all", "sense", "mwe", "legacy"], default="all")
    parser.add_argument("--lang")
    parser.add_argument("--source")
    parser.add_argument("--batch-size", type=int, default=15)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--ekilex-cache", type=Path, default=Path("output/ekilex_context.sqlite"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    args = parser.parse_args()

    ekilex_lookup = None
    from ekilex_context import cached_lookup
    from embed_estwn import load_env_key

    key = load_env_key(args.env_file, "EKILEX_API_KEY")
    if key:
        ekilex_lookup = cached_lookup(args.ekilex_cache, key)

    run_continuous(
        args.db,
        args.se_db,
        embed_dir=args.embed_dir,
        backend=args.backend,
        model=args.model,
        phase=args.phase,
        lang=args.lang,
        source=args.source,
        batch_size=args.batch_size,
        max_batches=args.max_batches,
        ekilex_lookup=ekilex_lookup,
    )
