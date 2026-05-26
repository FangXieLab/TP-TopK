#!/usr/bin/env python
"""Unified wrapper for the reduced Core5 sparse DP-SGD methods."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rs_core5.schema import UNIFIED_COLUMNS_V1
from rs_core5.io.csv import append_unified_result
from rs_core5.io.paths import raw_result_csv_path
from rs_core5.methods.execution import run_source_runner

RUNNERS_DIR = ROOT / "runners"
TWO_PHASE_DIR = RUNNERS_DIR
ONLINE_DIR = RUNNERS_DIR

METHODS = {
    "DP-SGD": {
        "runner": "two_phase",
        "source_method": "full",
        "formal_dp": "True",
    },
    "TP-Rand": {
        "runner": "two_phase",
        "source_method": "warmstart_random_gradual",
        "formal_dp": "True",
    },
    "TP-TopK": {
        "runner": "two_phase",
        "source_method": "learned_gradual",
        "formal_dp": "True",
    },
    "ON-Rand": {
        "runner": "online",
        "source_method": "rs",
        "formal_dp": "True",
    },
    "ON-TopK": {
        "runner": "online",
        "source_method": "irs_free",
        "formal_dp": "True",
    },
}

UNIFIED_COLUMNS = UNIFIED_COLUMNS_V1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        required=True,
        choices=sorted(METHODS.keys()),
        help="Paper method name.",
    )
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--path-to-data", default=os.environ.get("DATA_DIR", "~/data"))
    parser.add_argument("--dataset", default="cifar10")
    parser.add_argument("--download-data", action="store_true")
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--epochs", default=90, type=int)
    parser.add_argument("--phase1-epochs", default=27, type=int)
    parser.add_argument("--phase1-eps-frac", default=0.3, type=float)
    parser.add_argument(
        "--accountant",
        default="rdp",
        choices=["rdp"],
        help="Privacy accountant metadata. Core5 runners currently use RDP.",
    )
    parser.add_argument("--active-rate", default=0.4, type=float)
    parser.add_argument("--initial-active-rate", default=1.0, type=float)
    parser.add_argument("--eps", default=8.0, type=float)
    parser.add_argument("--sigma", default=None, type=float)
    parser.add_argument("--delta", default=1e-5, type=float)
    parser.add_argument("--clip", default=2.0, type=float)
    parser.add_argument("--lr", default=0.05, type=float)
    parser.add_argument("--momentum", default=0.9, type=float)
    parser.add_argument("--batchsize", default=1000, type=int)
    parser.add_argument("--batch-partitions", default=2, type=int)
    parser.add_argument("--max-microbatch-size", default=64, type=int)
    parser.add_argument("--test-batchsize", default=2000, type=int)
    parser.add_argument("--num-workers", default=0, type=int)
    parser.add_argument("--model", default="dpcnn")
    parser.add_argument("--gn-groups", default=4, type=int)
    parser.add_argument("--gn-affine", action="store_true")
    parser.add_argument("--selection-scope", default="global", choices=["global", "layerwise"])
    parser.add_argument("--sampling-scheme", default="poisson", choices=["poisson", "fixed_shuffle"])
    parser.add_argument("--refresh", default=1, type=int)
    parser.add_argument("--score-beta", default=0.9, type=float)
    parser.add_argument(
        "--online-score-mode",
        default="clamped_ema",
        choices=["clamped_ema", "unclamped_exposure_ema"],
    )
    parser.add_argument(
        "--two-phase-score-mode",
        default="denoised_l2_sq",
        choices=["mean_abs", "rms", "denoised_l2_sq"],
    )
    parser.add_argument("--explore-frac", default=0.1, type=float)
    parser.add_argument("--rate-proxy-csv", default="")
    parser.add_argument(
        "--rate-proxy-grid",
        default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9",
    )
    parser.add_argument("--log-oracle-energy-curve", action="store_true")
    parser.add_argument(
        "--oracle-energy-rho-grid",
        default="0.05,0.1,0.2,0.3,0.5,0.8,1.0",
    )
    parser.add_argument("--oracle-energy-max-batches", default=1, type=int)
    parser.add_argument("--oracle-energy-output-dir", default="")
    parser.add_argument("--log-clipping-bias-diagnostic", action="store_true")
    parser.add_argument("--clipping-bias-eval-every", default=1, type=int)
    parser.add_argument("--clipping-bias-max-batches", default=1, type=int)
    parser.add_argument("--clipping-bias-output-dir", default="")
    parser.add_argument("--no-diagnostics", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    meta = METHODS[args.method]
    outdir = Path(args.outdir).resolve()
    raw_csv = raw_result_csv_path(
        outdir,
        method=args.method,
        eps=args.eps,
        active_rate=args.active_rate,
        model=args.model,
        lr=args.lr,
        clip=args.clip,
        batchsize=args.batchsize,
        epochs=args.epochs,
        max_microbatch_size=args.max_microbatch_size,
        seed=args.seed,
    )
    raw_csv.parent.mkdir(parents=True, exist_ok=True)
    unified_csv = outdir / "unified_results.csv"

    if raw_csv.exists():
        raw_csv.unlink()

    row = run_source_runner(
        args=args,
        raw_csv=raw_csv,
        meta=meta,
        root=ROOT,
        two_phase_dir=TWO_PHASE_DIR,
        online_dir=ONLINE_DIR,
    )
    if not args.dry_run:
        append_unified_result(unified_csv, row, fieldnames=UNIFIED_COLUMNS)
        print(f"Wrote unified result: {unified_csv}", flush=True)


if __name__ == "__main__":
    main()
