"""Result row builders for method runners."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _get(row: dict[str, str], names: list[str], default: str = "") -> str:
    for name in names:
        value = row.get(name)
        if value not in (None, ""):
            return value
    return default


def _dataset_train_size(dataset: str) -> int | None:
    normalized = dataset.lower()
    if normalized == "cifar10":
        return 50000
    if normalized in {"mnist", "fmnist", "fashion_mnist", "fashion-mnist"}:
        return 60000
    return None


def _steps_per_epoch(dataset: str, batchsize: int) -> str:
    train_size = _dataset_train_size(dataset)
    if train_size is None or batchsize <= 0:
        return ""
    return str((train_size + batchsize - 1) // batchsize)


def _phase_ratio(phase_epochs: object, total_epochs: object) -> str:
    try:
        phase = float(str(phase_epochs))
        total = float(str(total_epochs))
    except (TypeError, ValueError):
        return ""
    if total <= 0:
        return ""
    return f"{phase / total:.10g}"


def _wrapper_batch_metadata(
    args: Any,
    *,
    sampling_scheme: str | None = None,
) -> dict[str, object]:
    microbatch_size = args.batchsize // args.batch_partitions
    return {
        "batch_partitions": args.batch_partitions,
        "microbatch_size": microbatch_size,
        "max_microbatch_size": args.max_microbatch_size,
        "test_batchsize": args.test_batchsize,
        "num_workers": args.num_workers,
        "sampling_scheme": sampling_scheme or args.sampling_scheme,
        "steps_per_epoch": _steps_per_epoch(args.dataset, args.batchsize),
    }


def build_two_phase_unified_row(
    *,
    args: Any,
    raw: dict[str, str],
    raw_csv: Path,
    meta: dict[str, str],
) -> dict[str, object]:
    """Build the wrapper-level unified row for the two-phase runner."""
    return {
        "display_method": args.method,
        "source_runner": "two_phase",
        "source_method": meta["source_method"],
        "dataset": args.dataset,
        "model": _get(raw, ["model"], args.model),
        "seed": _get(raw, ["seed"], str(args.seed)),
        "epochs": _get(raw, ["epochs"], str(args.epochs)),
        "phase1_epochs": _get(raw, ["phase1_epochs"]),
        "phase2_epochs": _get(raw, ["phase2_epochs"]),
        "phase1_ratio": _phase_ratio(
            _get(raw, ["phase1_epochs"]),
            _get(raw, ["epochs"], str(args.epochs)),
        ),
        "phase2_ratio": _phase_ratio(
            _get(raw, ["phase2_epochs"]),
            _get(raw, ["epochs"], str(args.epochs)),
        ),
        "phase1_eps_frac": str(args.phase1_eps_frac),
        "accountant": args.accountant,
        "eps_target": _get(raw, ["eps_target"], str(args.eps)),
        "epsilon": _get(raw, ["epsilon_total_predicted", "epsilon"]),
        "delta": _get(raw, ["delta"], str(args.delta)),
        "sigma": "",
        "sigma1": _get(raw, ["sigma1"]),
        "sigma2": _get(raw, ["sigma2"]),
        "clip": _get(raw, ["clip"], str(args.clip)),
        "lr": _get(raw, ["lr"], str(args.lr)),
        "momentum": _get(raw, ["momentum"], str(args.momentum)),
        "batchsize": _get(raw, ["batchsize"], str(args.batchsize)),
        **_wrapper_batch_metadata(args),
        "active_rate_target": _get(raw, ["active_rate_target"], str(args.active_rate)),
        "initial_active_rate": _get(raw, ["initial_active_rate"]),
        "active_rate_actual": _get(raw, ["active_rate_actual"]),
        "refresh": "",
        "score_beta": "",
        "score_mode": _get(raw, ["score_mode"], args.two_phase_score_mode),
        "explore_frac": "",
        "selection_scope": _get(raw, ["selection_scope"], args.selection_scope),
        "test_accuracy": _get(raw, ["test_accuracy", "test_acc"]),
        "best_test_accuracy": _get(raw, ["best_test_accuracy", "best_acc"]),
        "final_loss": _get(raw, ["test_loss", "loss", "train_loss"]),
        "clipping_bias_diagnostic_csv": _get(raw, ["clipping_bias_diagnostic_csv"]),
        "clipping_bias_diagnostic_json": _get(raw, ["clipping_bias_diagnostic_json"]),
        "mean_clip_rate": _get(raw, ["mean_clip_rate"]),
        "max_clip_rate": _get(raw, ["max_clip_rate"]),
        "mean_relative_clip_residual": _get(raw, ["mean_relative_clip_residual"]),
        "max_relative_clip_residual": _get(raw, ["max_relative_clip_residual"]),
        "mean_bias_signal_ratio": _get(raw, ["mean_bias_signal_ratio"]),
        "max_bias_signal_ratio": _get(raw, ["max_bias_signal_ratio"]),
        "mean_bias_dpnoise_ratio": _get(raw, ["mean_bias_dpnoise_ratio"]),
        "max_bias_dpnoise_ratio": _get(raw, ["max_bias_dpnoise_ratio"]),
        "oracle_energy_curve_csv": _get(raw, ["oracle_energy_curve_csv"]),
        "oracle_energy_curve_json": _get(raw, ["oracle_energy_curve_json"]),
        "formal_dp": meta["formal_dp"],
        "raw_csv": str(raw_csv),
    }


def build_online_unified_row(
    *,
    args: Any,
    raw: dict[str, str],
    raw_csv: Path,
    meta: dict[str, str],
) -> dict[str, object]:
    """Build the wrapper-level unified row for online runners."""
    rho = args.active_rate
    is_irs_free = meta["source_method"] == "irs_free"
    return {
        "display_method": args.method,
        "source_runner": "online",
        "source_method": meta["source_method"],
        "dataset": args.dataset,
        "model": _get(raw, ["model"], args.model),
        "seed": _get(raw, ["seed"], str(args.seed)),
        "epochs": _get(raw, ["epoch"], str(args.epochs)),
        "phase1_epochs": "",
        "phase2_epochs": "",
        "phase1_ratio": "",
        "phase2_ratio": "",
        "phase1_eps_frac": "",
        "accountant": args.accountant,
        "eps_target": _get(raw, ["eps_target"], str(args.eps)),
        "epsilon": _get(raw, ["epsilon_cur"]),
        "delta": _get(raw, ["delta"], str(args.delta)),
        "sigma": _get(raw, ["sigma"]),
        "sigma1": "",
        "sigma2": "",
        "clip": _get(raw, ["clip"], str(args.clip)),
        "lr": _get(raw, ["lr"], str(args.lr)),
        "momentum": _get(raw, ["momentum"], str(args.momentum)),
        "batchsize": _get(raw, ["batchsize"], str(args.batchsize)),
        **_wrapper_batch_metadata(args),
        "active_rate_target": str(rho),
        "initial_active_rate": "",
        "active_rate_actual": _get(raw, ["rho"], str(rho)),
        "refresh": str(args.refresh),
        "score_beta": str(args.score_beta) if is_irs_free else "",
        "score_mode": args.online_score_mode if is_irs_free else "",
        "explore_frac": str(args.explore_frac) if is_irs_free else "",
        "selection_scope": (
            "coordinate_global_with_layerwise_irs_support"
            if is_irs_free
            else "coordinate_global"
        ),
        "test_accuracy": _get(raw, ["test_acc"]),
        "best_test_accuracy": _get(raw, ["best_acc"]),
        "final_loss": _get(raw, ["train_loss"]),
        "formal_dp": meta["formal_dp"],
        "raw_csv": str(raw_csv),
    }


def build_two_phase_result_row(
    *,
    args: Any,
    formal_dp: bool,
    support_refresh_output: str,
    is_biased_random: bool,
    uses_refresh_sampling: bool,
    is_hybrid_exploration: bool,
    is_layer_budget_random: bool,
    is_two_phase: bool,
    is_gradual: bool,
    is_learned: bool,
    effective_bias_lambda: float,
    phase1_epochs: int,
    phase2_epochs: int,
    final_active_ratio: float,
    cache_path: Any,
    loaded_phase1_cache: bool,
    epsilon_total_predicted: float,
    sigma1: float | None,
    sigma2: float,
    diagnostic_summary: dict[str, Any],
    final_mask_diagnostic_summary: dict[str, Any],
    layer_budget_summary: str,
    sampling_diagnostic_summary: dict[str, Any],
    phase2_capture_overall: dict[str, Any],
    clipping_bias_paths: dict[str, str],
    clipping_bias_summary: dict[str, Any],
    oracle_energy_curve_paths: dict[str, str],
    support_quality_summary: dict[str, Any],
    final_acc: float,
    best_acc: float,
    last5_mean_acc: float,
    last10_mean_acc: float,
) -> dict[str, Any]:
    """Build the unified raw result row for the two-phase runner.

    This preserves the existing runner field names and value semantics. It is a
    first Phase 5 thinning slice, not a method rewrite.
    """
    return {
        "method": args.requested_method,
        "method_canonical": args.method,
        "dataset": args.dataset,
        "model": args.model,
        "gn_groups": args.gn_groups if args.model != "dpcnn" else "",
        "gn_affine": args.gn_affine if args.model != "dpcnn" else "",
        "selection_scope": args.selection_scope,
        "formal_dp": formal_dp,
        "support_refresh": support_refresh_output,
        "refresh_period": (
            args.refresh_period if args.support_refresh == "periodic_fixed_rank" else ""
        ),
        "bias_score_source": args.bias_score_source if is_biased_random else "",
        "bias_lambda": effective_bias_lambda if uses_refresh_sampling else "",
        "bias_gamma": args.bias_gamma if uses_refresh_sampling else "",
        "bias_c0": args.bias_c0 if uses_refresh_sampling else "",
        "hybrid_biased_rate": (
            args.hybrid_biased_rate if is_hybrid_exploration else ""
        ),
        "hybrid_random_rate": (
            args.hybrid_random_rate if is_hybrid_exploration else ""
        ),
        "layer_budget_lambda": (
            args.layer_budget_lambda if is_layer_budget_random else ""
        ),
        "seed": args.seed,
        "epochs": args.epochs,
        "phase1_epochs": phase1_epochs,
        "phase2_epochs": phase2_epochs,
        "phase1_eps_frac": args.phase1_eps_frac if args.method != "full" else "",
        "active_rate_target": args.active_rate if args.method != "full" else 1.0,
        "initial_active_rate": (
            args.initial_active_rate if is_two_phase and is_gradual else ""
        ),
        "active_rate_actual": final_active_ratio,
        "score_mode": args.score_mode if is_learned else "",
        "denoised_clamp": args.denoised_clamp if args.score_mode == "denoised_l2_sq" else "",
        "phase1_cache_path": str(cache_path) if is_two_phase and cache_path else "",
        "phase1_cache_loaded": loaded_phase1_cache if is_two_phase else "",
        "eps_target": args.eps,
        "epsilon_total_predicted": epsilon_total_predicted,
        "delta": args.delta,
        "sigma1": sigma1 if sigma1 is not None else "",
        "sigma2": sigma2,
        "clip": args.clip,
        "lr": args.lr,
        "momentum": args.momentum,
        "batchsize": args.batchsize,
        "sampling_scheme": args.sampling_scheme,
        "test_batchsize": args.test_batchsize,
        "num_workers": args.num_workers,
        "energy_retention": diagnostic_summary["energy_retention"],
        "cosine_retention": diagnostic_summary["cosine_retention"],
        "topk_overlap_oracle": diagnostic_summary["topk_overlap_oracle"],
        "per_layer_active_ratio": diagnostic_summary["per_layer_active_ratio"],
        "final_mask_energy_retention": final_mask_diagnostic_summary[
            "final_mask_energy_retention"
        ],
        "final_mask_cosine_retention": final_mask_diagnostic_summary[
            "final_mask_cosine_retention"
        ],
        "final_mask_topk_overlap_oracle": final_mask_diagnostic_summary[
            "final_mask_topk_overlap_oracle"
        ],
        "final_mask_per_layer_active_ratio": final_mask_diagnostic_summary[
            "final_mask_per_layer_active_ratio"
        ],
        "final_mask_energy_gain": final_mask_diagnostic_summary[
            "final_mask_energy_gain"
        ],
        "final_mask_oracle_energy_retention": final_mask_diagnostic_summary[
            "final_mask_oracle_energy_retention"
        ],
        "final_mask_oracle_energy_gain": final_mask_diagnostic_summary[
            "final_mask_oracle_energy_gain"
        ],
        "final_mask_headroom_capture": final_mask_diagnostic_summary[
            "final_mask_headroom_capture"
        ],
        "layer_budget": layer_budget_summary,
        "bias_sampling_entropy_norm": sampling_diagnostic_summary[
            "bias_sampling_entropy_norm"
        ],
        "bias_sampling_entropy_norm_min": sampling_diagnostic_summary[
            "bias_sampling_entropy_norm_min"
        ],
        "active_coverage_fraction": sampling_diagnostic_summary[
            "active_coverage_fraction"
        ],
        "never_active_fraction": sampling_diagnostic_summary["never_active_fraction"],
        "active_frequency_std": sampling_diagnostic_summary["active_frequency_std"],
        "active_frequency_gini": sampling_diagnostic_summary["active_frequency_gini"],
        "layer_budget_entropy_norm": sampling_diagnostic_summary[
            "layer_budget_entropy_norm"
        ],
        "phase2_capture_proxy": (
            "full_clipped_gradient_before_mask"
            if args.record_phase2_capture
            else ""
        ),
        "phase2_capture_energy_ratio": phase2_capture_overall.get(
            "phase2_capture_energy_ratio", ""
        ),
        "phase2_capture_mean": phase2_capture_overall.get(
            "phase2_capture_mean", ""
        ),
        "phase2_capture_full_energy_sum": phase2_capture_overall.get(
            "phase2_capture_full_energy_sum", ""
        ),
        "phase2_capture_projected_energy_sum": phase2_capture_overall.get(
            "phase2_capture_projected_energy_sum", ""
        ),
        "phase2_capture_steps": phase2_capture_overall.get(
            "phase2_capture_steps", ""
        ),
        "clipping_bias_diagnostic_csv": clipping_bias_paths[
            "clipping_bias_diagnostic_csv"
        ],
        "clipping_bias_diagnostic_json": clipping_bias_paths[
            "clipping_bias_diagnostic_json"
        ],
        "mean_clip_rate": clipping_bias_summary["mean_clip_rate"],
        "max_clip_rate": clipping_bias_summary["max_clip_rate"],
        "mean_relative_clip_residual": clipping_bias_summary[
            "mean_relative_clip_residual"
        ],
        "max_relative_clip_residual": clipping_bias_summary[
            "max_relative_clip_residual"
        ],
        "mean_bias_signal_ratio": clipping_bias_summary[
            "mean_bias_signal_ratio"
        ],
        "max_bias_signal_ratio": clipping_bias_summary["max_bias_signal_ratio"],
        "mean_bias_dpnoise_ratio": clipping_bias_summary[
            "mean_bias_dpnoise_ratio"
        ],
        "max_bias_dpnoise_ratio": clipping_bias_summary[
            "max_bias_dpnoise_ratio"
        ],
        "oracle_energy_curve_csv": oracle_energy_curve_paths[
            "oracle_energy_curve_csv"
        ],
        "oracle_energy_curve_json": oracle_energy_curve_paths[
            "oracle_energy_curve_json"
        ],
        "G": support_quality_summary["G"],
        "random_G": support_quality_summary["random_G"],
        "oracle_G": support_quality_summary["oracle_G"],
        "R_k": support_quality_summary["R_k"],
        "Psi": support_quality_summary["Psi"],
        "tail_energy": support_quality_summary["tail_energy"],
        "saved_noise": support_quality_summary["saved_noise"],
        "mse_margin": support_quality_summary["mse_margin"],
        "spearman_score_energy": support_quality_summary["spearman_score_energy"],
        "oracle_overlap": support_quality_summary["oracle_overlap"],
        "test_accuracy": final_acc,
        "best_test_accuracy": best_acc,
        "last5_mean_accuracy": last5_mean_acc,
        "last10_mean_accuracy": last10_mean_acc,
    }
