"""Shared structured-output clients for Antigravity (`agy`), Claude Code, and OpenAI Codex (`codex`) CLIs.

Features:
- Uniform `(payload, meta)` return with exact token usage & wall-clock timing.
- Distinct `QuotaExhaustedError` raised immediately on rate/quota/usage-limit responses so
  continuous runners can auto-stop cleanly without wasting retries.
- Automatic OpenAI strict JSON Schema normalization (`additionalProperties: false` + full
  `required` lists) for `codex exec --output-schema`.
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

AGY_BIN = os.environ.get("AGY_BIN") or shutil.which("agy") or str(Path.home() / ".local/bin/agy")
CODEX_BIN = os.environ.get("CODEX_BIN") or shutil.which("codex") or "/opt/homebrew/bin/codex"
AGY_MODEL = os.environ.get("LEWN_AGY_MODEL", "gemini-4-neon-medium")
CODEX_MODEL = os.environ.get("LEWN_CODEX_MODEL", "gpt-6.2-sol")
CODEX_REASONING_EFFORT = os.environ.get("LEWN_CODEX_EFFORT", "medium")
CLAUDE_MODEL = os.environ.get("LEWN_CLAUDE_MODEL", "claude-opus-5-5")
CLAUDE_EFFORT = os.environ.get("LEWN_CLAUDE_EFFORT", "medium")
DEFAULT_TIMEOUT = int(os.environ.get("LEWN_LLM_TIMEOUT", os.environ.get("LEWN_AGY_TIMEOUT", "240")))

BACKEND_MODELS = {"agy": AGY_MODEL, "codex": CODEX_MODEL, "claude": CLAUDE_MODEL}

_QUOTA_RE = re.compile(
    r"quota|rate[\s._-]*limit|usage[\s._-]*limit|resource[\s._-]*exhausted|"
    r"insufficient[\s._-]*quota|too many requests|\b429\b|limit reached|"
    r"hit your .*limit|out of .*credits|credits? exhausted|billing|capacity",
    re.IGNORECASE,
)


class QuotaExhaustedError(RuntimeError):
    """Raised when the CLI backend reports a quota, rate-limit, or usage-limit stop."""


def is_quota_error(text: str) -> bool:
    return bool(_QUOTA_RE.search(text or ""))


def strict_openai_schema(schema: dict) -> dict:
    """Return a deep copy of `schema` compatible with OpenAI strict Structured Outputs."""
    node = copy.deepcopy(schema)

    def _walk(obj):
        if not isinstance(obj, dict):
            return
        t = obj.get("type")
        is_obj = t == "object" or (isinstance(t, list) and "object" in t) or "properties" in obj
        if is_obj:
            props = obj.get("properties")
            if isinstance(props, dict):
                obj["additionalProperties"] = False
                obj["required"] = list(props.keys())
                for v in props.values():
                    _walk(v)
        if "items" in obj:
            _walk(obj["items"])
        for comb in ("anyOf", "oneOf", "allOf"):
            if isinstance(obj.get(comb), list):
                for sub in obj[comb]:
                    _walk(sub)

    _walk(node)
    return node


def agy_json_with_meta(
    prompt: str,
    schema: dict,
    model: str | None = None,
    *,
    timeout: int = DEFAULT_TIMEOUT,
    retries: int = 2,
) -> tuple[dict, dict]:
    """Call `agy -p` with structured JSON output and return `(payload, meta)`."""
    chosen_model = model or AGY_MODEL
    cmd = [
        AGY_BIN,
        "-p",
        prompt,
        "--model",
        chosen_model,
        "--dangerously-skip-permissions",
        "--disable-slash-commands",
        "--output-format",
        "json",
        "--json-schema",
        json.dumps(schema),
    ]
    return _run_print_json(cmd, "agy", chosen_model, timeout, retries)


def claude_json_with_meta(
    prompt: str,
    schema: dict,
    model: str | None = None,
    *,
    timeout: int = DEFAULT_TIMEOUT,
    retries: int = 2,
) -> tuple[dict, dict]:
    """Run one independent Claude Code batch with schema-constrained output."""
    chosen_model = model or CLAUDE_MODEL
    cmd = [
        os.environ.get("CLAUDE_BIN") or "claude", "--print",
        "--model", chosen_model, "--effort", CLAUDE_EFFORT,
        "--no-session-persistence", "--tools", "", "--strict-mcp-config",
        "--output-format", "json", "--json-schema", json.dumps(schema),
    ]
    return _run_print_json(cmd, "claude", chosen_model, timeout, retries, prompt=prompt)


def _parse_claude_result(
    proc: subprocess.CompletedProcess[str], chosen_model: str, elapsed: float,
) -> tuple[dict, dict]:
    try:
        outer = json.loads(proc.stdout)
    except json.JSONDecodeError:
        if proc.returncode == 0:
            raise
        outer = {}
    if not isinstance(outer, dict):
        raise RuntimeError("claude returned an invalid result envelope")
    if proc.returncode or outer.get("is_error") or outer.get("subtype") != "success":
        detail = outer.get("result") or outer.get("errors") or proc.stderr or proc.stdout
        if outer.get("api_error_status") == 429:
            raise QuotaExhaustedError(f"claude rate limit: {detail}")
        raise RuntimeError(f"claude batch failed: {str(detail or proc.returncode)[:500]}")
    payload = outer.get("structured_output")
    if not isinstance(payload, dict):
        raise RuntimeError("claude returned no structured output")
    usage = outer.get("usage") or {}
    cached = usage.get("cache_read_input_tokens", 0)
    inputs = usage.get("input_tokens", 0) + cached + usage.get("cache_creation_input_tokens", 0)
    usage = {
        **usage,
        "input_tokens": inputs,
        "cache_read_tokens": cached,
        "thinking_tokens": (usage.get("output_tokens_details") or {}).get("thinking_tokens", 0),
        "total_tokens": inputs + usage.get("output_tokens", 0),
    }
    return payload, {
        "backend": "claude",
        "model": chosen_model,
        "effort": CLAUDE_EFFORT,
        "elapsed_s": elapsed,
        "conversation_id": outer.get("session_id"),
        "usage": usage,
    }


def _run_print_json(
    cmd: list[str], backend: str, chosen_model: str, timeout: int, retries: int,
    *, prompt: str | None = None,
) -> tuple[dict, dict]:
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                stdin=subprocess.DEVNULL if prompt is None else None,
                input=prompt,
            )
            elapsed = round(time.monotonic() - t0, 2)
            if backend == "claude":
                return _parse_claude_result(proc, chosen_model, elapsed)
            if proc.returncode != 0:
                err_msg = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[:400]
                if is_quota_error(err_msg):
                    raise QuotaExhaustedError(f"agy quota/rate limit: {err_msg}")
                raise RuntimeError(f"agy exited {proc.returncode}: {err_msg}")
            outer = json.loads(proc.stdout)
            if isinstance(outer, dict) and outer.get("status") == "ERROR":
                err_msg = str(outer.get("error", "unknown error"))
                if is_quota_error(err_msg):
                    raise QuotaExhaustedError(f"agy quota/rate limit: {err_msg}")
                raise RuntimeError(f"agy error: {err_msg}")
            meta = {
                "backend": "agy",
                "model": chosen_model,
                "elapsed_s": elapsed,
                "conversation_id": outer.get("conversation_id") if isinstance(outer, dict) else None,
                "usage": outer.get("usage") if isinstance(outer, dict) else None,
            }
            for key in ("structured_output", "response", "result"):
                if isinstance(outer, dict) and outer.get(key):
                    val = outer[key]
                    return (json.loads(val) if isinstance(val, str) else val), meta
            return outer, meta
        except QuotaExhaustedError:
            raise
        except subprocess.TimeoutExpired as exc:
            last_err = RuntimeError(f"{backend} timed out after {timeout}s")
            if attempt >= retries:
                raise last_err from exc
            time.sleep(2 * (attempt + 1))
        except (RuntimeError, json.JSONDecodeError) as exc:
            last_err = exc
            if is_quota_error(str(exc)):
                raise QuotaExhaustedError(str(exc)) from exc
            if attempt >= retries:
                raise
            time.sleep(2 * (attempt + 1))
    raise last_err or RuntimeError(f"{backend} call failed")


def _parse_codex_jsonl(stdout: str) -> tuple[dict | None, str | None, str | None]:
    """Parse `codex exec --json` JSONL stream for usage, thread_id, and error messages."""
    usage: dict | None = None
    thread_id: str | None = None
    err_msg: str | None = None
    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        ev_type = ev.get("type", "")
        if ev_type == "thread.started":
            thread_id = ev.get("thread_id")
        elif ev_type == "turn.completed" and isinstance(ev.get("usage"), dict):
            u = ev["usage"]
            inp = int(u.get("input_tokens") or 0)
            cached = int(u.get("cached_input_tokens") or u.get("cache_read_tokens") or 0)
            out = int(u.get("output_tokens") or 0)
            think = int(u.get("reasoning_output_tokens") or u.get("thinking_tokens") or 0)
            usage = {
                "input_tokens": inp,
                "output_tokens": out,
                "thinking_tokens": think,
                "cache_read_tokens": cached,
                "total_tokens": int(u.get("total_tokens") or (inp + out)),
            }
        elif ev_type in ("error", "turn.failed"):
            msg = ev.get("message") or (ev.get("error") or {}).get("message") or json.dumps(ev)
            err_msg = str(msg)
    return usage, thread_id, err_msg


def codex_json_with_meta(
    prompt: str,
    schema: dict,
    model: str | None = None,
    *,
    reasoning_effort: str = CODEX_REASONING_EFFORT,
    timeout: int = DEFAULT_TIMEOUT,
    retries: int = 2,
) -> tuple[dict, dict]:
    """Call `codex exec` with strict JSON schema output and return `(payload, meta)`."""
    chosen_model = model or CODEX_MODEL
    strict_schema = strict_openai_schema(schema)
    last_err: Exception | None = None

    with tempfile.TemporaryDirectory(prefix="lewn_codex_") as tmpdir:
        schema_path = Path(tmpdir) / "schema.json"
        out_path = Path(tmpdir) / "last_message.json"
        schema_path.write_text(json.dumps(strict_schema), encoding="utf-8")

        cmd = [
            CODEX_BIN,
            "exec",
            "--ignore-user-config",
            "--ephemeral",
            "--skip-git-repo-check",
            "-s",
            "read-only",
            "-m",
            chosen_model,
            "-c",
            f'model_reasoning_effort="{reasoning_effort}"',
            "--output-schema",
            str(schema_path),
            "-o",
            str(out_path),
            "--json",
            "-",
        ]

        for attempt in range(retries + 1):
            if out_path.exists():
                out_path.unlink()
            t0 = time.monotonic()
            try:
                proc = subprocess.run(
                    cmd,
                    input=prompt,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                elapsed = round(time.monotonic() - t0, 2)
                usage, thread_id, jsonl_err = _parse_codex_jsonl(proc.stdout)
                combined_err = " | ".join(
                    p for p in (jsonl_err, (proc.stderr or "").strip()) if p
                )[:400]

                if proc.returncode != 0 or jsonl_err:
                    if is_quota_error(combined_err) or is_quota_error(proc.stdout):
                        raise QuotaExhaustedError(f"codex quota/rate limit: {combined_err}")
                    raise RuntimeError(f"codex exited {proc.returncode}: {combined_err or 'unknown error'}")

                if not out_path.exists():
                    raise RuntimeError(f"codex produced no output file: {combined_err}")
                raw_out = out_path.read_text(encoding="utf-8").strip()
                payload = json.loads(raw_out)
                meta = {
                    "backend": "codex",
                    "model": chosen_model,
                    "elapsed_s": elapsed,
                    "conversation_id": thread_id,
                    "usage": usage,
                }
                return payload, meta
            except QuotaExhaustedError:
                raise
            except subprocess.TimeoutExpired as exc:
                last_err = RuntimeError(f"codex timed out after {timeout}s")
                if attempt >= retries:
                    raise last_err from exc
                time.sleep(2 * (attempt + 1))
            except (RuntimeError, json.JSONDecodeError) as exc:
                last_err = exc
                if is_quota_error(str(exc)):
                    raise QuotaExhaustedError(str(exc)) from exc
                if attempt >= retries:
                    raise
                time.sleep(2 * (attempt + 1))
    raise last_err or RuntimeError("codex call failed")


def llm_json_with_meta(
    prompt: str,
    schema: dict,
    model: str | None = None,
    *,
    backend: str = "agy",
    timeout: int = DEFAULT_TIMEOUT,
    retries: int = 2,
) -> tuple[dict, dict]:
    """Dispatch structured JSON generation to the selected CLI."""
    if backend == "claude":
        return claude_json_with_meta(prompt, schema, model=model, timeout=timeout, retries=retries)
    if backend == "codex":
        return codex_json_with_meta(prompt, schema, model=model, timeout=timeout, retries=retries)
    if backend == "agy":
        return agy_json_with_meta(prompt, schema, model=model, timeout=timeout, retries=retries)
    raise ValueError(f"Unknown backend: {backend!r} (expected one of {tuple(BACKEND_MODELS)})")


def agy_json(
    prompt: str,
    schema: dict,
    model: str | None = None,
    *,
    backend: str = "agy",
    timeout: int = DEFAULT_TIMEOUT,
    retries: int = 2,
) -> dict:
    payload, _ = llm_json_with_meta(prompt, schema, model=model, backend=backend, timeout=timeout, retries=retries)
    return payload
