"""Active-rate utility proxy diagnostics."""

from __future__ import annotations

from pathlib import Path

import torch

from rs_core5.io.csv import append_rows_csv
from rs_core5.masks.coordinate import mask_from_score


def parse_rate_proxy_grid(grid: str) -> list[float]:
    rates: list[float] = []
    for item in grid.split(","):
        item = item.strip()
        if not item:
            continue
        value = float(item)
        if not 0.0 < value <= 1.0:
            raise ValueError("--rate-proxy-grid values must be in (0, 1]")
        rates.append(value)
    if not rates:
        raise ValueError("--rate-proxy-grid must contain at least one active rate")
    return rates


def rate_proxy_rows_from_score(
    *,
    score: torch.Tensor,
    rates: list[float],
    sigma: float,
    clip: float,
    batchsize: int,
    total_params: int,
    slices: list[tuple[str, int, int]],
    selection_scope: str,
    device: torch.device,
) -> list[dict[str, float | int | str]]:
    # Importance energies should be non-negative. Denoised scores can be
    # negative, so clamp only for this utility proxy, not for support selection.
    energy = torch.clamp(score.detach().float(), min=0.0)
    total_energy = float(energy.sum().item())
    noise_per_coord = float((sigma * clip / batchsize) ** 2)
    rows = []
    for rate in rates:
        active_mask = mask_from_score(
            score=energy,
            active_rate=rate,
            total_params=total_params,
            slices=slices,
            selection_scope=selection_scope,
            device=device,
        )
        active_count = int(active_mask.sum().item())
        active_rate_actual = active_count / total_params if total_params else 0.0
        retained_topk = float((energy * active_mask).sum().item())
        retained_random = active_rate_actual * total_energy
        tail_energy = total_energy - retained_topk
        active_noise = active_count * noise_per_coord
        saved_noise = (total_params - active_count) * noise_per_coord
        mse_proxy = tail_energy + active_noise
        rows.append(
            {
                "active_rate_target": rate,
                "active_rate_actual": active_rate_actual,
                "active_count": active_count,
                "total_params": total_params,
                "selection_scope": selection_scope,
                "score_energy_total": total_energy,
                "retained_energy_topk": retained_topk,
                "retained_energy_random_expected": retained_random,
                "energy_retention_topk": retained_topk / (total_energy + 1e-12),
                "energy_retention_random_expected": active_rate_actual,
                "tail_energy_proxy": tail_energy,
                "noise_per_coord": noise_per_coord,
                "active_noise_proxy": active_noise,
                "saved_noise_proxy": saved_noise,
                "mse_proxy": mse_proxy,
                "mse_margin_proxy": saved_noise - tail_energy,
            }
        )
    return rows


def write_rate_proxy_csv(
    *,
    path: str,
    score: torch.Tensor,
    sigma: float,
    phase: str,
    rates: list[float],
    total_params: int,
    slices: list[tuple[str, int, int]],
    clip: float,
    batchsize: int,
    selection_scope: str,
    device: torch.device,
    metadata: dict[str, float | int | str | bool],
) -> None:
    if not path:
        return
    rows = rate_proxy_rows_from_score(
        score=score,
        rates=rates,
        sigma=sigma,
        clip=clip,
        batchsize=batchsize,
        total_params=total_params,
        slices=slices,
        selection_scope=selection_scope,
        device=device,
    )
    for row in rows:
        row.update(metadata)
        row.update(
            {
                "sigma_for_noise_proxy": sigma,
                "clip": clip,
                "batchsize": batchsize,
                "selection_scope": selection_scope,
                "phase": phase,
            }
        )
    append_rows_csv(Path(path), rows)
    print(f"Saved active-rate proxy diagnostics: {path}", flush=True)
