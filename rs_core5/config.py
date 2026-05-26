"""Shared experiment configuration objects for Core5 wrappers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class ExperimentConfig:
    """Configuration matching the current ``scripts/run_method.py`` surface."""

    dataset: str
    method: str
    eps: float
    seed: int
    output_dir: str

    model: str = "dpcnn"
    data_dir: str = ""
    python_bin: str = "python"
    download_data: bool = False

    epochs: int = 90
    phase1_epochs: int = 27
    phase1_eps_frac: float = 0.3
    accountant: str = "rdp"
    delta: float = 1e-5
    sigma: float | None = None

    batchsize: int = 1000
    batch_partitions: int = 2
    max_microbatch_size: int = 64
    test_batchsize: int = 2000
    num_workers: int = 0
    sampling_scheme: str = "poisson"

    clip: float = 2.0
    lr: float = 0.05
    momentum: float = 0.9

    active_rate: float = 0.4
    initial_active_rate: float = 1.0
    refresh: int = 1
    score_beta: float = 0.9
    online_score_mode: str = "clamped_ema"
    two_phase_score_mode: str = "denoised_l2_sq"
    explore_frac: float = 0.1
    selection_scope: str = "global"

    gn_groups: int = 4
    gn_affine: bool = False

    rate_proxy_csv: str = ""
    rate_proxy_grid: str = "0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9"
    log_oracle_energy_curve: bool = False
    oracle_energy_rho_grid: str = "0.05,0.1,0.2,0.3,0.5,0.8,1.0"
    oracle_energy_max_batches: int = 1
    oracle_energy_output_dir: str = ""
    log_clipping_bias_diagnostic: bool = False
    clipping_bias_eval_every: int = 1
    clipping_bias_max_batches: int = 1
    clipping_bias_output_dir: str = ""
    no_diagnostics: bool = False


def _get_arg(args: Any, name: str, default: Any) -> Any:
    return getattr(args, name, default)


def _infer_output_dir(args: Any, explicit_output_dir: str | None = None) -> str:
    if explicit_output_dir:
        return explicit_output_dir
    output_dir = _get_arg(args, "output_dir", "")
    if output_dir:
        return str(output_dir)
    output_csv = _get_arg(args, "output_csv", "")
    if output_csv:
        path = Path(output_csv)
        if path.parent.name == "raw":
            return str(path.parent.parent)
        return str(path.parent)
    return "."


def experiment_config_from_args(
    args: Any,
    *,
    output_dir: str | None = None,
    python_bin: str | None = None,
) -> ExperimentConfig:
    """Build an ExperimentConfig from an argparse-like namespace.

    This is intentionally a compatibility mapper. It accepts current runner and
    wrapper argument names without changing CLI behavior.
    """
    return ExperimentConfig(
        dataset=str(_get_arg(args, "dataset", "")),
        method=str(_get_arg(args, "method", "")),
        eps=float(_get_arg(args, "eps", 0.0)),
        seed=int(_get_arg(args, "seed", 0)),
        output_dir=_infer_output_dir(args, output_dir),
        model=str(_get_arg(args, "model", "dpcnn")),
        data_dir=str(_get_arg(args, "data_dir", _get_arg(args, "path_to_data", ""))),
        python_bin=str(python_bin or _get_arg(args, "python_bin", "python")),
        download_data=bool(_get_arg(args, "download_data", False)),
        epochs=int(_get_arg(args, "epochs", 90)),
        phase1_epochs=int(_get_arg(args, "phase1_epochs", 27)),
        phase1_eps_frac=float(_get_arg(args, "phase1_eps_frac", 0.3)),
        accountant=str(_get_arg(args, "accountant", "rdp")),
        delta=float(_get_arg(args, "delta", 1e-5)),
        sigma=_get_arg(args, "sigma", None),
        batchsize=int(_get_arg(args, "batchsize", 1000)),
        batch_partitions=int(_get_arg(args, "batch_partitions", 2)),
        max_microbatch_size=int(_get_arg(args, "max_microbatch_size", 64)),
        test_batchsize=int(_get_arg(args, "test_batchsize", 2000)),
        num_workers=int(_get_arg(args, "num_workers", 0)),
        sampling_scheme=str(_get_arg(args, "sampling_scheme", "poisson")),
        clip=float(_get_arg(args, "clip", 2.0)),
        lr=float(_get_arg(args, "lr", 0.05)),
        momentum=float(_get_arg(args, "momentum", 0.9)),
        active_rate=float(_get_arg(args, "active_rate", 0.4)),
        initial_active_rate=float(_get_arg(args, "initial_active_rate", 1.0)),
        refresh=int(_get_arg(args, "refresh", _get_arg(args, "refresh_period", 1))),
        score_beta=float(_get_arg(args, "score_beta", 0.9)),
        online_score_mode=str(_get_arg(args, "online_score_mode", "clamped_ema")),
        two_phase_score_mode=str(_get_arg(args, "score_mode", "denoised_l2_sq")),
        explore_frac=float(_get_arg(args, "explore_frac", 0.1)),
        selection_scope=str(_get_arg(args, "selection_scope", "global")),
        gn_groups=int(_get_arg(args, "gn_groups", 4)),
        gn_affine=bool(_get_arg(args, "gn_affine", False)),
        rate_proxy_csv=str(_get_arg(args, "rate_proxy_csv", "")),
        rate_proxy_grid=str(
            _get_arg(args, "rate_proxy_grid", "0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")
        ),
        log_oracle_energy_curve=bool(_get_arg(args, "log_oracle_energy_curve", False)),
        oracle_energy_rho_grid=str(
            _get_arg(args, "oracle_energy_rho_grid", "0.05,0.1,0.2,0.3,0.5,0.8,1.0")
        ),
        oracle_energy_max_batches=int(_get_arg(args, "oracle_energy_max_batches", 1)),
        oracle_energy_output_dir=str(_get_arg(args, "oracle_energy_output_dir", "")),
        log_clipping_bias_diagnostic=bool(
            _get_arg(args, "log_clipping_bias_diagnostic", False)
        ),
        clipping_bias_eval_every=int(_get_arg(args, "clipping_bias_eval_every", 1)),
        clipping_bias_max_batches=int(_get_arg(args, "clipping_bias_max_batches", 1)),
        clipping_bias_output_dir=str(_get_arg(args, "clipping_bias_output_dir", "")),
        no_diagnostics=bool(_get_arg(args, "no_diagnostics", False)),
    )
