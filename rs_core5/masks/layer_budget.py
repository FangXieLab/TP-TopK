"""Layer-budget coordinate-mask helpers."""

from __future__ import annotations

import json

import numpy as np
import torch

from rs_core5.masks.coordinate import _global_active_count, mask_from_indices
from rs_core5.masks.diagnostics import normalized_entropy


def layer_budget_probabilities(
    *,
    score: torch.Tensor,
    slices: list[tuple[str, int, int]],
    total_params: int,
    layer_budget_lambda: float,
) -> list[tuple[str, int, int, float]]:
    if not 0.0 <= layer_budget_lambda <= 1.0:
        raise ValueError("layer_budget_lambda must be in [0, 1]")
    layer_energies = []
    for _, start, end in slices:
        layer_energies.append(float(score[start:end].pow(2).sum().item()))
    energy_sum = sum(layer_energies)

    budgets = []
    for (name, start, end), energy in zip(slices, layer_energies):
        size_share = (end - start) / total_params
        energy_share = energy / energy_sum if energy_sum > 0 else size_share
        probability = (
            (1.0 - layer_budget_lambda) * size_share
            + layer_budget_lambda * energy_share
        )
        budgets.append((name, start, end, probability))
    return budgets


def layer_budget_counts(
    *,
    score: torch.Tensor,
    active_rate: float,
    total_params: int,
    slices: list[tuple[str, int, int]],
    layer_budget_lambda: float,
) -> list[tuple[str, int, int, int, float]]:
    total_active = _global_active_count(active_rate, total_params)
    budgets = layer_budget_probabilities(
        score=score,
        slices=slices,
        total_params=total_params,
        layer_budget_lambda=layer_budget_lambda,
    )
    raw_counts = [total_active * probability for _, _, _, probability in budgets]
    counts = [
        min(end - start, int(np.floor(raw_count)))
        for (_, start, end, _), raw_count in zip(budgets, raw_counts)
    ]
    remainder = total_active - sum(counts)
    fractional = [
        raw_count - np.floor(raw_count)
        for raw_count in raw_counts
    ]
    while remainder > 0:
        candidates = [
            index
            for index, (_, start, end, _) in enumerate(budgets)
            if counts[index] < end - start
        ]
        if not candidates:
            break
        candidates.sort(key=lambda index: fractional[index], reverse=True)
        for index in candidates:
            if remainder <= 0:
                break
            counts[index] += 1
            remainder -= 1

    return [
        (name, start, end, count, probability)
        for (name, start, end, probability), count in zip(budgets, counts)
    ]


def layer_budget_json(
    layer_counts: list[tuple[str, int, int, int, float]],
) -> str:
    return json.dumps(
        {
            name: {
                "active_count": int(count),
                "active_ratio": float(count / (end - start)),
                "budget_probability": float(probability),
            }
            for name, start, end, count, probability in layer_counts
        },
        sort_keys=True,
    )


def layer_budget_entropy_norm(
    layer_counts: list[tuple[str, int, int, int, float]],
    device: torch.device,
) -> float | str:
    if not layer_counts:
        return ""
    probabilities = torch.tensor(
        [probability for _, _, _, _, probability in layer_counts],
        device=device,
        dtype=torch.float32,
    )
    probabilities = probabilities / probabilities.sum()
    return normalized_entropy(probabilities)


def random_layer_permutations(
    slices: list[tuple[str, int, int]],
    device: torch.device,
) -> list[tuple[int, int, torch.Tensor]]:
    return [
        (start, end, torch.randperm(end - start, device=device))
        for _, start, end in slices
    ]


def mask_from_layer_budget_permutation(
    *,
    permutation: list[tuple[int, int, torch.Tensor]],
    layer_counts: list[tuple[str, int, int, int, float]],
    total_params: int,
    device: torch.device,
) -> torch.Tensor:
    active_parts = []
    for (_, start, end, count, _), (perm_start, perm_end, layer_permutation) in zip(
        layer_counts,
        permutation,
    ):
        if start != perm_start or end != perm_end:
            raise ValueError("Layer budget counts and permutation slices differ")
        if count > 0:
            active_parts.append(layer_permutation[:count] + start)
    if not active_parts:
        return torch.zeros(total_params, device=device, dtype=torch.float32)
    return mask_from_indices(torch.cat(active_parts), total_params)
