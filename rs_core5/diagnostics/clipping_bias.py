"""Clipping-bias diagnostic row and summary helpers."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from rs_core5.io.csv import append_rows_csv


def clipping_bias_warning_row(
    *,
    total_examples: int,
    n_batches: int,
    active_dim: int,
    ambient_dim: int,
    C2: float,
    sigma2: float,
    batch_size: int,
    dp_noise_energy: float,
    warning: str,
) -> dict[str, float | int | str]:
    return {
        "total_examples": int(total_examples),
        "n_batches": int(n_batches),
        "active_dim": int(active_dim),
        "ambient_dim": int(ambient_dim),
        "rho_actual": float(active_dim / ambient_dim) if ambient_dim else 0.0,
        "C2": float(C2),
        "sigma2": float(sigma2),
        "batch_size": int(batch_size),
        "clip_rate": 0.0,
        "mean_masked_grad_norm": 0.0,
        "mean_clip_residual": 0.0,
        "relative_clip_residual": 0.0,
        "bias_norm_sq": 0.0,
        "signal_norm_sq": 0.0,
        "bias_signal_ratio": 0.0,
        "dp_noise_energy": float(dp_noise_energy),
        "bias_dpnoise_ratio": 0.0,
        "warning": warning,
    }


def clipping_bias_row_from_sums(
    *,
    sum_unclipped: torch.Tensor,
    sum_clipped: torch.Tensor,
    sum_norm: float,
    sum_residual: float,
    sum_clipped_indicator: float,
    total_examples: int,
    n_batches: int,
    active_dim: int,
    ambient_dim: int,
    C2: float,
    sigma2: float,
    batch_size: int,
) -> dict[str, float | int | str]:
    rho_actual = float(active_dim / ambient_dim) if ambient_dim else 0.0
    dp_noise_energy = float(active_dim) * (
        float(sigma2) * float(C2) / float(batch_size)
    ) ** 2
    if total_examples <= 0:
        return clipping_bias_warning_row(
            total_examples=0,
            n_batches=n_batches,
            active_dim=active_dim,
            ambient_dim=ambient_dim,
            C2=C2,
            sigma2=sigma2,
            batch_size=batch_size,
            dp_noise_energy=dp_noise_energy,
            warning="no examples processed",
        )

    g_unclipped = sum_unclipped / float(total_examples)
    g_clipped = sum_clipped / float(total_examples)
    b_hat = g_clipped - g_unclipped
    clip_rate = sum_clipped_indicator / float(total_examples)
    mean_norm = sum_norm / float(total_examples)
    mean_residual = sum_residual / float(total_examples)
    relative_residual = mean_residual / (mean_norm + 1e-12)
    bias_norm_sq = float(b_hat.pow(2).sum().item())
    signal_norm_sq = float(g_unclipped.pow(2).sum().item())
    return {
        "total_examples": int(total_examples),
        "n_batches": int(n_batches),
        "active_dim": int(active_dim),
        "ambient_dim": int(ambient_dim),
        "rho_actual": rho_actual,
        "C2": float(C2),
        "sigma2": float(sigma2),
        "batch_size": int(batch_size),
        "clip_rate": clip_rate,
        "mean_masked_grad_norm": mean_norm,
        "mean_clip_residual": mean_residual,
        "relative_clip_residual": relative_residual,
        "bias_norm_sq": bias_norm_sq,
        "signal_norm_sq": signal_norm_sq,
        "bias_signal_ratio": bias_norm_sq / (signal_norm_sq + 1e-12),
        "dp_noise_energy": dp_noise_energy,
        "bias_dpnoise_ratio": bias_norm_sq / (dp_noise_energy + 1e-12),
        "warning": "",
    }


def summarize_clipping_bias_rows(
    rows: list[dict[str, float | int | str]],
) -> dict[str, float | str]:
    if not rows:
        return {
            "mean_clip_rate": "",
            "max_clip_rate": "",
            "mean_relative_clip_residual": "",
            "max_relative_clip_residual": "",
            "mean_bias_signal_ratio": "",
            "max_bias_signal_ratio": "",
            "mean_bias_dpnoise_ratio": "",
            "max_bias_dpnoise_ratio": "",
        }

    def values(key: str) -> list[float]:
        return [
            float(row[key])
            for row in rows
            if row.get(key, "") not in ("", None)
        ]

    def mean_or_empty(key: str) -> float | str:
        vals = values(key)
        return sum(vals) / len(vals) if vals else ""

    def max_or_empty(key: str) -> float | str:
        vals = values(key)
        return max(vals) if vals else ""

    return {
        "mean_clip_rate": mean_or_empty("clip_rate"),
        "max_clip_rate": max_or_empty("clip_rate"),
        "mean_relative_clip_residual": mean_or_empty("relative_clip_residual"),
        "max_relative_clip_residual": max_or_empty("relative_clip_residual"),
        "mean_bias_signal_ratio": mean_or_empty("bias_signal_ratio"),
        "max_bias_signal_ratio": max_or_empty("bias_signal_ratio"),
        "mean_bias_dpnoise_ratio": mean_or_empty("bias_dpnoise_ratio"),
        "max_bias_dpnoise_ratio": max_or_empty("bias_dpnoise_ratio"),
    }


def write_clipping_bias_diagnostics(
    *,
    output_dir: Path,
    rows: list[dict[str, float | int | str]],
    summary: dict[str, float | str],
    metadata: dict[str, float | int | str | bool],
) -> dict[str, str]:
    if not rows:
        return {"clipping_bias_diagnostic_csv": "", "clipping_bias_diagnostic_json": ""}
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "clipping_bias_diagnostic.csv"
    json_path = output_dir / "clipping_bias_diagnostic.json"
    append_rows_csv(csv_path, rows)
    payload = {
        "warning": (
            "Clipping-bias diagnostic uses non-private per-example gradients. "
            "For post-hoc diagnostics only."
        ),
        **metadata,
        "summary": summary,
        "rows": rows,
    }
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Saved clipping-bias diagnostics: {csv_path}", flush=True)
    print(f"Saved clipping-bias diagnostic JSON: {json_path}", flush=True)
    return {
        "clipping_bias_diagnostic_csv": str(csv_path),
        "clipping_bias_diagnostic_json": str(json_path),
    }
