"""CSV append helpers."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence


def append_rows_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    existing_rows = []
    rewrite = False
    if path.exists():
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            existing_fieldnames = reader.fieldnames or []
            for existing_row in reader:
                existing_row.pop(None, None)
                existing_rows.append(existing_row)
        for row in rows:
            for fieldname in row:
                if fieldname not in existing_fieldnames:
                    existing_fieldnames.append(fieldname)
                    rewrite = True
        for fieldname in existing_fieldnames:
            if fieldname not in fieldnames:
                fieldnames.append(fieldname)
        if existing_fieldnames:
            fieldnames = existing_fieldnames

    mode = "w" if rewrite or not path.exists() else "a"
    with path.open(mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if mode == "w":
            writer.writeheader()
            for existing_row in existing_rows:
                writer.writerow(existing_row)
        for row in rows:
            writer.writerow(row)


def append_result_row(output_csv: str | Path, row: dict) -> None:
    """Append one raw runner result row when an output path is configured."""
    if not output_csv:
        return
    append_rows_csv(Path(output_csv), [row])


def append_unified_result(
    path: Path,
    row: dict[str, object],
    *,
    fieldnames: Sequence[str],
) -> None:
    """Append one wrapper-level unified result row using a fixed schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(fieldnames)
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            existing_rows = list(reader)
            existing_header = reader.fieldnames or []
        if existing_header != columns:
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns)
                writer.writeheader()
                for existing in existing_rows:
                    writer.writerow({key: existing.get(key, "") for key in columns})
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in columns})
