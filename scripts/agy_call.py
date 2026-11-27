"""Shared helper for structured-output calls to the Antigravity CLI (same flags as the critic)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

AGY_BIN = os.environ.get("AGY_BIN") or shutil.which("agy") or str(Path.home() / ".local/bin/agy")
AGY_MODEL = os.environ.get("LEWN_AGY_MODEL", "gemini-4-neon-medium")


def agy_json(prompt: str, schema: dict, model: str | None = None) -> dict:
    proc = subprocess.run(
        [AGY_BIN, "-p", prompt, "--model", model or AGY_MODEL, "--dangerously-skip-permissions",
         "--disable-slash-commands", "--output-format", "json", "--json-schema", json.dumps(schema)],
        capture_output=True, text=True, check=True,
    )
    outer = json.loads(proc.stdout)
    if isinstance(outer, dict) and outer.get("status") == "ERROR":
        raise RuntimeError(f"agy error: {outer.get('error')}")
    for key in ("structured_output", "response", "result"):
        if isinstance(outer, dict) and outer.get(key):
            val = outer[key]
            return json.loads(val) if isinstance(val, str) else val
    return outer
