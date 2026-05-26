"""Support quality diagnostics for coordinate masks."""

from __future__ import annotations

import json

import torch


def per_layer_active_ratio_json(
    active_mask: torch.Tensor,
    slices: list[tuple[str, int, int]],
) -> str:
    ratios = {}
    for name, start, end in slices:
        ratios[name] = float(active_mask[start:end].mean().item())
    return json.dumps(ratios, sort_keys=True)


def diagnostic_metrics(
    *,
    clean_grad: torch.Tensor,
    active_mask: torch.Tensor,
    slices: list[tuple[str, int, int]],
) -> dict[str, float | str]:
    projected_grad = clean_grad * active_mask
    clean_energy = clean_grad.pow(2).sum()
    projected_energy = projected_grad.pow(2).sum()
    clean_norm = torch.sqrt(clean_energy)
    projected_norm = torch.sqrt(projected_energy)
    active_count = int(active_mask.sum().item())
    if active_count <= 0:
        topk_overlap = ""
    else:
        oracle_indices = torch.topk(clean_grad.abs(), active_count).indices
        oracle_mask = torch.zeros_like(active_mask)
        oracle_mask[oracle_indices] = 1.0
        overlap = ((active_mask > 0) & (oracle_mask > 0)).sum().item()
        topk_overlap = float(overlap / active_count)

    return {
        "energy_retention": float(
            projected_energy.item() / (clean_energy.item() + 1e-12)
        ),
        "cosine_retention": float(
            torch.dot(clean_grad, projected_grad).item()
            / ((clean_norm.item() * projected_norm.item()) + 1e-12)
        ),
        "topk_overlap_oracle": topk_overlap,
        "per_layer_active_ratio": per_layer_active_ratio_json(active_mask, slices),
    }


def support_energy_diagnostics(
    *,
    clean_grad: torch.Tensor,
    active_mask: torch.Tensor,
) -> dict[str, float | str]:
    active_count = int(active_mask.sum().item())
    total_params = active_mask.numel()
    if active_count <= 0 or total_params <= 0:
        return {
            "energy_gain": "",
            "oracle_energy_retention": "",
            "oracle_energy_gain": "",
            "headroom_capture": "",
        }

    clean_energy = clean_grad.pow(2).sum()
    projected_energy = (clean_grad * active_mask).pow(2).sum()
    energy_retention = float(projected_energy.item() / (clean_energy.item() + 1e-12))
    oracle_indices = torch.topk(clean_grad.abs(), active_count).indices
    oracle_mask = torch.zeros_like(active_mask)
    oracle_mask[oracle_indices] = 1.0
    oracle_energy = (clean_grad * oracle_mask).pow(2).sum()
    oracle_retention = float(oracle_energy.item() / (clean_energy.item() + 1e-12))
    active_ratio = active_count / total_params
    return {
        "energy_gain": energy_retention / active_ratio,
        "oracle_energy_retention": oracle_retention,
        "oracle_energy_gain": oracle_retention / active_ratio,
        "headroom_capture": energy_retention / (oracle_retention + 1e-12),
    }


def spearman_rank_correlation(x: torch.Tensor, y: torch.Tensor) -> float | str:
    if x.numel() <= 1 or y.numel() != x.numel():
        return ""
    x_rank = torch.argsort(torch.argsort(x.float())).float()
    y_rank = torch.argsort(torch.argsort(y.float())).float()
    x_centered = x_rank - x_rank.mean()
    y_centered = y_rank - y_rank.mean()
    denom = torch.sqrt(x_centered.pow(2).sum() * y_centered.pow(2).sum())
    if float(denom.item()) <= 0.0:
        return ""
    return float(torch.dot(x_centered, y_centered).item() / (denom.item() + 1e-12))


def support_quality_metrics(
    *,
    clean_grad: torch.Tensor,
    active_mask: torch.Tensor,
    score: torch.Tensor | None,
) -> dict[str, float | str]:
    active_count = int(active_mask.sum().item())
    total_params = active_mask.numel()
    if active_count <= 0 or total_params <= 0:
        return {
            "G": "",
            "random_G": "",
            "oracle_G": "",
            "R_k": "",
            "Psi": "",
            "tail_energy": "",
            "saved_noise": "",
            "mse_margin": "",
            "spearman_score_energy": "",
            "oracle_overlap": "",
        }

    clean_energy = clean_grad.pow(2)
    clean_energy_sum = float(clean_energy.sum().item())
    selected_energy = float((clean_energy * active_mask).sum().item())
    oracle_indices = torch.topk(clean_grad.abs(), active_count).indices
    oracle_mask = torch.zeros_like(active_mask)
    oracle_mask[oracle_indices] = 1.0
    oracle_energy = float((clean_energy * oracle_mask).sum().item())
    active_ratio = active_count / total_params
    G = selected_energy / (clean_energy_sum + 1e-12)
    random_G = active_ratio
    oracle_G = oracle_energy / (clean_energy_sum + 1e-12)
    Psi = oracle_energy - selected_energy
    tail_energy = clean_energy_sum - selected_energy
    saved_noise = 1.0 - active_ratio
    oracle_overlap = float(
        (((active_mask > 0) & (oracle_mask > 0)).sum().item()) / active_count
    )
    return {
        "G": G,
        "random_G": random_G,
        "oracle_G": oracle_G,
        "R_k": G / (random_G + 1e-12),
        "Psi": Psi,
        "tail_energy": tail_energy,
        "saved_noise": saved_noise,
        "mse_margin": saved_noise - (Psi / (clean_energy_sum + 1e-12)),
        "spearman_score_energy": (
            spearman_rank_correlation(score.detach(), clean_energy.detach())
            if score is not None
            else ""
        ),
        "oracle_overlap": oracle_overlap,
    }


def prefix_diagnostic_metrics(
    metrics: dict[str, float | str],
    prefix: str,
) -> dict[str, float | str]:
    return {f"{prefix}{key}": value for key, value in metrics.items()}
