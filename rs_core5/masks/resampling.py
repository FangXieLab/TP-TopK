"""Biased and hybrid coordinate-resampling helpers."""

from __future__ import annotations

import numpy as np
import torch

from rs_core5.masks.coordinate import _probabilities_from_score, mask_from_indices


def _layer_active_count_allow_zero(active_rate: float, numel: int) -> int:
    if active_rate <= 0.0:
        return 0
    return max(1, min(numel, int(np.ceil(active_rate * numel))))


def hybrid_exploration_support_scoped(
    *,
    biased_permutation: list[tuple[int, int, torch.Tensor]],
    biased_rate: float,
    random_rate: float,
    total_params: int,
    device: torch.device,
) -> torch.Tensor:
    active_parts = []
    for start, end, layer_permutation in biased_permutation:
        numel = end - start
        biased_count = _layer_active_count_allow_zero(biased_rate, numel)
        random_count = _layer_active_count_allow_zero(random_rate, numel)
        biased_local = layer_permutation[:biased_count]
        layer_active = torch.zeros(numel, device=layer_permutation.device, dtype=torch.bool)
        if biased_count > 0:
            layer_active[biased_local] = True
            active_parts.append(biased_local + start)
        remaining = torch.nonzero(~layer_active, as_tuple=False).flatten()
        random_count = min(random_count, remaining.numel())
        if random_count > 0:
            random_order = torch.randperm(
                remaining.numel(),
                device=layer_permutation.device,
            )
            random_local = remaining[random_order[:random_count]]
            active_parts.append(random_local + start)

    if not active_parts:
        return torch.zeros(total_params, device=device, dtype=torch.float32)
    return mask_from_indices(torch.cat(active_parts), total_params)


def resampled_support_scoped(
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
        probabilities = _probabilities_from_score(
            score,
            bias_lambda=bias_lambda,
            bias_gamma=bias_gamma,
            bias_c0=bias_c0,
        )
        active_indices = torch.multinomial(
            probabilities,
            num_samples=active_count,
            replacement=False,
        )
        return mask_from_indices(active_indices, total_params)

    if selection_scope != "layerwise":
        raise ValueError(f"Unsupported selection scope: {selection_scope}")

    active_parts = []
    for _, start, end in slices:
        layer_score = score[start:end]
        active_count = max(1, min(end - start, int(active_rate * (end - start))))
        probabilities = _probabilities_from_score(
            layer_score,
            bias_lambda=bias_lambda,
            bias_gamma=bias_gamma,
            bias_c0=bias_c0,
        )
        active_local = torch.multinomial(
            probabilities,
            num_samples=active_count,
            replacement=False,
        )
        active_parts.append(active_local + start)
    return mask_from_indices(torch.cat(active_parts), total_params)


def biased_random_support_scoped(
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
    return resampled_support_scoped(
        score=score,
        active_rate=active_rate,
        total_params=total_params,
        slices=slices,
        selection_scope=selection_scope,
        bias_lambda=bias_lambda,
        bias_gamma=bias_gamma,
        bias_c0=bias_c0,
    )
