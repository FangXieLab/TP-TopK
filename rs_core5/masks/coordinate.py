"""Coordinate-mask scoring helpers."""

from __future__ import annotations

import numpy as np
import torch


def score_tensor_from_state(
    score_state: dict[str, torch.Tensor | int | float],
    *,
    score_mode: str,
    denoised_clamp: bool = False,
) -> torch.Tensor:
    """Compute coordinate scores from privatized warm-up gradients.

    Paper setting:
        ``denoised_l2_sq`` computes
        ``sum_t g_tilde[t, p]^2 - noise_floor[p]``, matching the
        TP-TopK coordinate score used in the paper.

    Other modes:
        ``mean_abs`` and ``rms`` are implementation alternatives kept
        for robustness checks; they are not used in the reported main
        results.
    """
    steps = max(int(score_state["steps"]), 1)
    if score_mode == "mean_abs":
        score = score_state["abs"] / steps
    elif score_mode == "rms":
        score = torch.sqrt(score_state["sq"] / steps)
    elif score_mode == "denoised_l2_sq":
        score = score_state["sq"] - score_state["noise_floor"]
        if denoised_clamp:
            score = torch.clamp(score, min=0.0)
    else:
        raise ValueError(f"Unsupported score mode: {score_mode}")
    return torch.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)


def _global_active_count(active_rate: float, num_params: int) -> int:
    return max(1, min(num_params, int(round(active_rate * num_params))))


def _layer_active_count(active_rate: float, numel: int) -> int:
    return max(1, min(numel, int(np.ceil(active_rate * numel))))


def mask_from_score(
    *,
    score: torch.Tensor,
    active_rate: float,
    total_params: int,
    slices: list[tuple[str, int, int]],
    selection_scope: str,
    device: torch.device,
) -> torch.Tensor:
    active_mask = torch.zeros(total_params, device=device, dtype=torch.float32)
    if selection_scope == "global":
        active_count = _global_active_count(active_rate, total_params)
        active_indices = torch.topk(score, active_count).indices
        active_mask[active_indices] = 1.0
    elif selection_scope == "layerwise":
        for _, start, end in slices:
            layer_score = score[start:end]
            active_count = _layer_active_count(active_rate, end - start)
            active_indices = torch.topk(layer_score, active_count).indices + start
            active_mask[active_indices] = 1.0
    else:
        raise ValueError(f"Unsupported selection scope: {selection_scope}")
    return active_mask


def random_support_scoped(
    *,
    active_rate: float,
    total_params: int,
    slices: list[tuple[str, int, int]],
    selection_scope: str,
    device: torch.device,
) -> torch.Tensor:
    if selection_scope == "global":
        active_count = _global_active_count(active_rate, total_params)
        active_indices = torch.randperm(total_params, device=device)[:active_count]
        active_mask = torch.zeros(total_params, device=device, dtype=torch.float32)
        active_mask[active_indices] = 1.0
        return active_mask

    if selection_scope != "layerwise":
        raise ValueError(f"Unsupported selection scope: {selection_scope}")

    active_mask = torch.zeros(total_params, device=device, dtype=torch.float32)
    for _, start, end in slices:
        numel = end - start
        active_count = _layer_active_count(active_rate, numel)
        active_indices = torch.randperm(numel, device=device)[:active_count]
        active_mask[active_indices + start] = 1.0
    return active_mask


def rank_based_weights(
    score: torch.Tensor,
    *,
    gamma: float = 1.0,
    c0: float = 10.0,
    eps: float = 1e-12,
) -> torch.Tensor:
    device = score.device
    n = score.numel()
    order = torch.argsort(score, descending=True)
    ranks = torch.empty(n, device=device, dtype=torch.float32)
    ranks[order] = torch.arange(1, n + 1, device=device, dtype=torch.float32)
    weights = (ranks + c0).pow(-gamma)
    weights = torch.clamp(weights, min=eps)
    return weights / weights.sum()


def mix_with_uniform(weights: torch.Tensor, bias_lambda: float) -> torch.Tensor:
    if not 0.0 <= bias_lambda <= 1.0:
        raise ValueError("bias_lambda must be in [0, 1]")
    uniform = torch.ones_like(weights) / weights.numel()
    probabilities = (1.0 - bias_lambda) * uniform + bias_lambda * weights
    return probabilities / probabilities.sum()


def mask_from_indices(active_indices: torch.Tensor, total_params: int) -> torch.Tensor:
    active_mask = torch.zeros(
        total_params,
        device=active_indices.device,
        dtype=torch.float32,
    )
    active_mask[active_indices] = 1.0
    return active_mask


def mask_from_ranking(
    *,
    ranking: torch.Tensor,
    active_rate: float,
    num_params: int,
    device: torch.device,
) -> torch.Tensor:
    active_count = _global_active_count(active_rate, num_params)
    active_mask = torch.zeros(num_params, device=device, dtype=torch.float32)
    active_mask[ranking[:active_count]] = 1.0
    return active_mask


def _probabilities_from_score(
    score: torch.Tensor,
    *,
    bias_lambda: float,
    bias_gamma: float,
    bias_c0: float,
) -> torch.Tensor:
    weights = rank_based_weights(score, gamma=bias_gamma, c0=bias_c0)
    return mix_with_uniform(weights, bias_lambda)


def fixed_rank_support_scoped(
    *,
    score: torch.Tensor,
    active_rate: float,
    total_params: int,
    slices: list[tuple[str, int, int]],
    selection_scope: str,
    bias_lambda: float,
    bias_gamma: float,
    bias_c0: float,
) -> torch.Tensor:
    if selection_scope == "global":
        active_count = max(1, min(total_params, int(active_rate * total_params)))
        if bias_lambda == 0.0:
            permutation = torch.randperm(total_params, device=score.device)
            return mask_from_indices(permutation[:active_count], total_params)
        probabilities = _probabilities_from_score(
            score,
            bias_lambda=bias_lambda,
            bias_gamma=bias_gamma,
            bias_c0=bias_c0,
        )
        permutation = torch.multinomial(
            probabilities,
            num_samples=total_params,
            replacement=False,
        )
        return mask_from_indices(permutation[:active_count], total_params)

    if selection_scope != "layerwise":
        raise ValueError(f"Unsupported selection scope: {selection_scope}")

    active_parts = []
    if bias_lambda == 0.0:
        random_score = torch.rand(total_params, device=score.device)
        for _, start, end in slices:
            active_count = max(1, min(end - start, int(active_rate * (end - start))))
            permutation_local = torch.argsort(
                random_score[start:end],
                descending=True,
            )
            active_parts.append(permutation_local[:active_count] + start)
        return mask_from_indices(torch.cat(active_parts), total_params)

    for _, start, end in slices:
        layer_score = score[start:end]
        active_count = max(1, min(end - start, int(active_rate * (end - start))))
        probabilities = _probabilities_from_score(
            layer_score,
            bias_lambda=bias_lambda,
            bias_gamma=bias_gamma,
            bias_c0=bias_c0,
        )
        permutation_local = torch.multinomial(
            probabilities,
            num_samples=end - start,
            replacement=False,
        )
        active_parts.append(permutation_local[:active_count] + start)
    return mask_from_indices(torch.cat(active_parts), total_params)


def fixed_rank_permutation_scoped(
    *,
    score: torch.Tensor,
    total_params: int,
    slices: list[tuple[str, int, int]],
    selection_scope: str,
    bias_lambda: float,
    bias_gamma: float,
    bias_c0: float,
) -> torch.Tensor | list[tuple[int, int, torch.Tensor]]:
    if selection_scope == "global":
        if bias_lambda == 0.0:
            return torch.randperm(total_params, device=score.device)
        probabilities = _probabilities_from_score(
            score,
            bias_lambda=bias_lambda,
            bias_gamma=bias_gamma,
            bias_c0=bias_c0,
        )
        return torch.multinomial(
            probabilities,
            num_samples=total_params,
            replacement=False,
        )

    if selection_scope != "layerwise":
        raise ValueError(f"Unsupported selection scope: {selection_scope}")

    layer_permutations = []
    if bias_lambda == 0.0:
        random_score = torch.rand(total_params, device=score.device)
        for _, start, end in slices:
            permutation = torch.argsort(
                random_score[start:end],
                descending=True,
            )
            layer_permutations.append((start, end, permutation))
        return layer_permutations

    for _, start, end in slices:
        layer_score = score[start:end]
        probabilities = _probabilities_from_score(
            layer_score,
            bias_lambda=bias_lambda,
            bias_gamma=bias_gamma,
            bias_c0=bias_c0,
        )
        permutation = torch.multinomial(
            probabilities,
            num_samples=end - start,
            replacement=False,
        )
        layer_permutations.append((start, end, permutation))
    return layer_permutations


def mask_from_fixed_rank_permutation(
    *,
    permutation: torch.Tensor | list[tuple[int, int, torch.Tensor]],
    active_rate: float,
    total_params: int,
    selection_scope: str,
) -> torch.Tensor:
    if selection_scope == "global":
        assert torch.is_tensor(permutation)
        active_count = max(1, min(total_params, int(active_rate * total_params)))
        return mask_from_indices(permutation[:active_count], total_params)

    if selection_scope != "layerwise":
        raise ValueError(f"Unsupported selection scope: {selection_scope}")

    active_parts = []
    assert isinstance(permutation, list)
    for start, end, layer_permutation in permutation:
        active_count = max(1, min(end - start, int(active_rate * (end - start))))
        active_parts.append(layer_permutation[:active_count] + start)
    return mask_from_indices(torch.cat(active_parts), total_params)
