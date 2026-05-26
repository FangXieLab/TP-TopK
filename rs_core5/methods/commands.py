"""Command builders for preserved method wrapper entry points."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _resolve_under_root(path_value: str, root: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return root / path


def build_two_phase_command(
    *,
    args: Any,
    raw_csv: Path,
    meta: dict[str, str],
    root: Path,
) -> list[str]:
    """Build the command used to invoke the preserved two-phase runner."""
    cmd = [
        args.python_bin,
        "-u",
        "train_two_phase_topk.py",
        "--path-to-data",
        args.path_to_data,
        "--dataset",
        args.dataset,
        "--method",
        meta["source_method"],
        "--epochs",
        str(args.epochs),
        "--phase1-epochs",
        str(args.phase1_epochs),
        "--phase1-eps-frac",
        str(args.phase1_eps_frac),
        "--active-rate",
        str(args.active_rate),
        "--initial-active-rate",
        str(args.initial_active_rate),
        "--eps",
        str(args.eps),
        "--delta",
        str(args.delta),
        "--clip",
        str(args.clip),
        "--lr",
        str(args.lr),
        "--momentum",
        str(args.momentum),
        "--batchsize",
        str(args.batchsize),
        "--batch_partitions",
        str(args.batch_partitions),
        "--max-microbatch-size",
        str(args.max_microbatch_size),
        "--test-batchsize",
        str(args.test_batchsize),
        "--num-workers",
        str(args.num_workers),
        "--model",
        args.model,
        "--gn-groups",
        str(args.gn_groups),
        "--selection-scope",
        args.selection_scope,
        "--sampling-scheme",
        args.sampling_scheme,
        "--score-mode",
        args.two_phase_score_mode,
        "--seed",
        str(args.seed),
        "--output-csv",
        str(raw_csv),
    ]
    if args.download_data:
        cmd.append("--download-data")
    if args.gn_affine:
        cmd.append("--gn-affine")
    if args.sigma is not None:
        cmd.extend(["--sigma", str(args.sigma)])
    if args.rate_proxy_csv:
        cmd.extend(["--rate-proxy-csv", str(_resolve_under_root(args.rate_proxy_csv, root))])
        cmd.extend(["--rate-proxy-grid", args.rate_proxy_grid])
    if args.log_oracle_energy_curve and meta["source_method"] in {
        "learned_topk",
        "learned_gradual",
    }:
        cmd.append("--log-oracle-energy-curve")
        cmd.extend(["--oracle-energy-rho-grid", args.oracle_energy_rho_grid])
        cmd.extend(
            ["--oracle-energy-max-batches", str(args.oracle_energy_max_batches)]
        )
        if args.oracle_energy_output_dir:
            output_dir = _resolve_under_root(args.oracle_energy_output_dir, root)
            cmd.extend(["--oracle-energy-output-dir", str(output_dir)])
    if args.log_clipping_bias_diagnostic:
        cmd.append("--log-clipping-bias-diagnostic")
        cmd.extend(
            ["--clipping-bias-eval-every", str(args.clipping_bias_eval_every)]
        )
        cmd.extend(
            ["--clipping-bias-max-batches", str(args.clipping_bias_max_batches)]
        )
        if args.clipping_bias_output_dir:
            output_dir = _resolve_under_root(args.clipping_bias_output_dir, root)
            cmd.extend(["--clipping-bias-output-dir", str(output_dir)])
    return cmd


def build_online_command(
    *,
    args: Any,
    raw_csv: Path,
    meta: dict[str, str],
) -> list[str]:
    """Build the command used to invoke the preserved online runner."""
    rho = args.active_rate
    cmd = [
        args.python_bin,
        "-u",
        "train_online.py",
        "--path-to-data",
        args.path_to_data,
        "--dataset",
        args.dataset,
        "--method",
        meta["source_method"],
        "--model",
        args.model,
        "--gn-groups",
        str(args.gn_groups),
        "--epochs",
        str(args.epochs),
        "--lr",
        str(args.lr),
        "--batchsize",
        str(args.batchsize),
        "--batch_partitions",
        str(args.batch_partitions),
        "--max-microbatch-size",
        str(args.max_microbatch_size),
        "--num-workers",
        str(args.num_workers),
        "--sampling-scheme",
        args.sampling_scheme,
        "--clip",
        str(args.clip),
        "--momentum",
        str(args.momentum),
        "--eps",
        str(args.eps),
        "--delta",
        str(args.delta),
        "--rho",
        str(rho),
        "--refresh",
        str(args.refresh),
        "--seed",
        str(args.seed),
        "--log-csv",
        str(raw_csv),
    ]
    if args.no_diagnostics:
        cmd.append("--no-diagnostics")
    if args.gn_affine:
        cmd.append("--gn-affine")
    if args.download_data:
        cmd.append("--download-data")
    if args.sigma is not None:
        cmd.extend(["--sigma", str(args.sigma)])
    if meta["source_method"] == "irs_free":
        cmd.extend(
            [
                "--score-beta",
                str(args.score_beta),
                "--score-mode",
                args.online_score_mode,
                "--explore-frac",
                str(args.explore_frac),
            ]
        )
    return cmd
