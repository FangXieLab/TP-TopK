"""Mask diagnostics helpers."""

from __future__ import annotations

import torch

from rs_core5.masks.coordinate import mix_with_uniform, rank_based_weights


def normalized_entropy(probabilities: torch.Tensor, eps: float = 1e-12) -> float:
    probabilities = torch.clamp(probabilities, min=eps)
    entropy = -(probabilities * torch.log(probabilities)).sum()
    normalizer = torch.log(
        torch.tensor(float(probabilities.numel()), device=probabilities.device)
    )
    return float((entropy / normalizer).item()) if probabilities.numel() > 1 else 1.0


def biased_sampling_entropy_summary(
    *,
    score: torch.Tensor,
    slices: list[tuple[str, int, int]],
    selection_scope: str,
    bias_lambda: float,
    bias_gamma: float,
    bias_c0: float,
) -> dict[str, float | str]:
    if selection_scope == "global":
        weights = rank_based_weights(score, gamma=bias_gamma, c0=bias_c0)
        probabilities = mix_with_uniform(weights, bias_lambda)
        return {
            "bias_sampling_entropy_norm": normalized_entropy(probabilities),
            "bias_sampling_entropy_norm_min": normalized_entropy(probabilities),
        }

    entropies = []
    weighted_sum = 0.0
    total_params = 0
    for _, start, end in slices:
        layer_score = score[start:end]
        weights = rank_based_weights(layer_score, gamma=bias_gamma, c0=bias_c0)
        probabilities = mix_with_uniform(weights, bias_lambda)
        entropy = normalized_entropy(probabilities)
        entropies.append(entropy)
        layer_params = end - start
        weighted_sum += entropy * layer_params
        total_params += layer_params
    return {
        "bias_sampling_entropy_norm": weighted_sum / total_params
        if total_params > 0
        else "",
        "bias_sampling_entropy_norm_min": min(entropies) if entropies else "",
    }


def gini(values: torch.Tensor, eps: float = 1e-12) -> float:
    values = values.float().flatten()
    if values.numel() == 0:
        return 0.0
    total = values.sum()
    if float(total.item()) <= eps:
        return 0.0
    sorted_values = torch.sort(values).values
    n = sorted_values.numel()
    index = torch.arange(1, n + 1, device=values.device, dtype=torch.float32)
    coefficient = (2.0 * (index * sorted_values).sum() / (n * total)) - (
        (n + 1.0) / n
    )
    return float(coefficient.item())


def active_frequency_diagnostics(
    active_frequency: torch.Tensor,
    epochs: int,
) -> dict[str, float | str]:
    if epochs <= 0:
        return {
            "active_coverage_fraction": "",
            "never_active_fraction": "",
            "active_frequency_std": "",
            "active_frequency_gini": "",
        }
    frequency = active_frequency.float() / epochs
    coverage = float((active_frequency > 0).float().mean().item())
    return {
        "active_coverage_fraction": coverage,
        "never_active_fraction": 1.0 - coverage,
        "active_frequency_std": float(frequency.std(unbiased=False).item()),
        "active_frequency_gini": gini(frequency),
    }
