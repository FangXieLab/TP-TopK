#!/usr/bin/env python
"""Summarize normalized and raw CSV outputs from Core5 runs."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


GROUP_COLUMNS = [
    "display_method",
    "dataset",
    "seed",
    "eps_target",
    "active_rate_target",
    "initial_active_rate",
    "epochs",
    "phase1_epochs",
    "phase2_epochs",
    "phase1_ratio",
    "phase2_ratio",
    "phase1_eps_frac",
    "accountant",
    "batchsize",
    "batch_partitions",
    "microbatch_size",
    "max_microbatch_size",
    "test_batchsize",
    "num_workers",
    "sampling_scheme",
    "steps_per_epoch",
    "clip",
    "lr",
    "momentum",
    "score_beta",
    "score_mode",
    "explore_frac",
]

SUMMARY_COLUMNS = GROUP_COLUMNS + [
    "n",
    "mean_test_accuracy",
    "std_test_accuracy",
    "mean_best_test_accuracy",
    "std_best_test_accuracy",
    "mean_final_loss",
    "std_final_loss",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def dataset_train_size(dataset: str) -> int | None:
    normalized = dataset.lower()
    if normalized == "cifar10":
        return 50000
    if normalized in {"mnist", "fmnist", "fashion_mnist", "fashion-mnist"}:
        return 60000
    return None


def int_or_none(value: object) -> int | None:
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return None


def fill_batch_metadata(row: dict[str, str]) -> None:
    batchsize = int_or_none(row.get("batchsize"))
    batch_partitions = int_or_none(row.get("batch_partitions"))
    if batch_partitions is None:
        batch_partitions = 2
        row["batch_partitions"] = str(batch_partitions)
    if batchsize is not None and batch_partitions > 0 and not row.get("microbatch_size"):
        row["microbatch_size"] = str(batchsize // batch_partitions)
    if not row.get("max_microbatch_size"):
        row["max_microbatch_size"] = row.get("microbatch_size", "")
    if not row.get("test_batchsize"):
        row["test_batchsize"] = ""
    if not row.get("num_workers"):
        row["num_workers"] = "0"
    if not row.get("sampling_scheme"):
        source_runner = row.get("source_runner", "")
        row["sampling_scheme"] = "poisson" if source_runner == "two_phase" else "fixed_shuffle"
    train_size = dataset_train_size(row.get("dataset", ""))
    if train_size is not None and batchsize and batchsize > 0 and not row.get("steps_per_epoch"):
        row["steps_per_epoch"] = str((train_size + batchsize - 1) // batchsize)


def fill_phase_metadata(row: dict[str, str]) -> None:
    if not row.get("accountant"):
        row["accountant"] = "rdp"
    if row.get("source_runner") == "two_phase" and not row.get("phase1_eps_frac"):
        row["phase1_eps_frac"] = ""
    epochs = to_float(row.get("epochs"))
    phase1_epochs = to_float(row.get("phase1_epochs"))
    phase2_epochs = to_float(row.get("phase2_epochs"))
    if epochs and epochs > 0:
        if phase1_epochs is not None and not row.get("phase1_ratio"):
            row["phase1_ratio"] = f"{phase1_epochs / epochs:.10g}"
        if phase2_epochs is not None and not row.get("phase2_ratio"):
            row["phase2_ratio"] = f"{phase2_epochs / epochs:.10g}"


def to_float(value: object) -> float | None:
    if value in (None, ""):
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def mean_std(values: list[float]) -> tuple[str, str]:
    clean = [v for v in values if v is not None and math.isfinite(v)]
    if not clean:
        return "", ""
    mean = sum(clean) / len(clean)
    if len(clean) == 1:
        return f"{mean:.10g}", "0"
    var = sum((v - mean) ** 2 for v in clean) / (len(clean) - 1)
    return f"{mean:.10g}", f"{math.sqrt(var):.10g}"


def read_rows(input_dir: Path) -> list[dict[str, str]]:
    if input_dir.is_file():
        csvs = [input_dir]
    else:
        preferred = sorted(input_dir.rglob("unified_results*.csv"))
        csvs = preferred if preferred else sorted(input_dir.rglob("*.csv"))
    rows: list[dict[str, str]] = []
    for path in csvs:
        if path.name == Path(__file__).name:
            continue
        if path.name.startswith("summary"):
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if "display_method" not in row and "method" in row:
                    row["display_method"] = row["method"]
                if "test_accuracy" not in row:
                    row["test_accuracy"] = row.get("test_acc", row.get("accuracy", ""))
                if "best_test_accuracy" not in row:
                    row["best_test_accuracy"] = row.get("best_acc", row.get("best_accuracy", ""))
                if "final_loss" not in row:
                    row["final_loss"] = row.get("loss", row.get("train_loss", ""))
                fill_batch_metadata(row)
                fill_phase_metadata(row)
                rows.append(row)
    return rows


def main() -> None:
    args = parse_args()
    rows = read_rows(Path(args.input_dir))
    groups: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = tuple(row.get(col, "") for col in GROUP_COLUMNS)
        groups[key].append(row)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for key, group_rows in sorted(groups.items()):
            test_values = [to_float(r.get("test_accuracy")) for r in group_rows]
            best_values = [to_float(r.get("best_test_accuracy")) for r in group_rows]
            loss_values = [to_float(r.get("final_loss")) for r in group_rows]
            test_mean, test_std = mean_std([v for v in test_values if v is not None])
            best_mean, best_std = mean_std([v for v in best_values if v is not None])
            loss_mean, loss_std = mean_std([v for v in loss_values if v is not None])
            out = {col: value for col, value in zip(GROUP_COLUMNS, key)}
            out.update(
                {
                    "n": len(group_rows),
                    "mean_test_accuracy": test_mean,
                    "std_test_accuracy": test_std,
                    "mean_best_test_accuracy": best_mean,
                    "std_best_test_accuracy": best_std,
                    "mean_final_loss": loss_mean,
                    "std_final_loss": loss_std,
                }
            )
            writer.writerow(out)
    print(f"Wrote summary: {output}")


if __name__ == "__main__":
    main()
