"""Execution helpers for preserved method wrapper entry points."""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path
from typing import Any

from rs_core5.methods.commands import build_online_command, build_two_phase_command
from rs_core5.methods.results import build_online_unified_row, build_two_phase_unified_row


def read_last_row(path: Path) -> dict[str, str]:
    """Read the last row emitted by a source runner raw CSV."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"No rows written by source runner: {path}")
    return rows[-1]


def execute_and_read_raw(
    *,
    cmd: list[str],
    cwd: Path,
    raw_csv: Path,
    dry_run: bool,
) -> dict[str, str]:
    """Run a source runner command and return the last raw CSV row."""
    print("+", " ".join(cmd), flush=True)
    if dry_run:
        return {}
    subprocess.run(cmd, cwd=str(cwd), check=True)
    return read_last_row(raw_csv)


def run_source_runner(
    *,
    args: Any,
    raw_csv: Path,
    meta: dict[str, str],
    root: Path,
    two_phase_dir: Path,
    online_dir: Path,
) -> dict[str, object]:
    """Run the selected preserved source runner and build a unified row."""
    if meta["runner"] == "two_phase":
        cmd = build_two_phase_command(
            args=args,
            raw_csv=raw_csv,
            meta=meta,
            root=root,
        )
        raw = execute_and_read_raw(
            cmd=cmd,
            cwd=two_phase_dir,
            raw_csv=raw_csv,
            dry_run=args.dry_run,
        )
        if args.dry_run:
            return {}
        return build_two_phase_unified_row(
            args=args,
            raw=raw,
            raw_csv=raw_csv,
            meta=meta,
        )

    if meta["runner"] == "online":
        cmd = build_online_command(args=args, raw_csv=raw_csv, meta=meta)
        raw = execute_and_read_raw(
            cmd=cmd,
            cwd=online_dir,
            raw_csv=raw_csv,
            dry_run=args.dry_run,
        )
        if args.dry_run:
            return {}
        return build_online_unified_row(
            args=args,
            raw=raw,
            raw_csv=raw_csv,
            meta=meta,
        )

    raise ValueError(f"Unknown source runner: {meta['runner']}")
