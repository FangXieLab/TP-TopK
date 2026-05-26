"""Phase 1 cache helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from rs_core5.seed import get_rng_state, set_rng_state


def _safe_float(value: float) -> str:
    return f"{value:.12g}".replace("-", "m").replace(".", "p")


def model_cache_id(*, model: str, gn_groups: int, gn_affine: bool) -> str:
    if model == "dpcnn":
        return "dpcnn"
    parts = [model, f"gn{gn_groups}"]
    if gn_affine:
        parts.append("affine")
    return "_".join(parts)


def phase1_cache_path(
    *,
    cache_dir: str,
    model: str,
    gn_groups: int,
    gn_affine: bool,
    seed: int,
    eps: float,
    delta: float,
    phase1_eps_frac: float,
    phase1_epochs: int,
    batchsize: int,
    batch_partitions: int,
    sampling_scheme: str,
    clip: float,
    lr: float,
    momentum: float,
    sigma1: float,
    total_params: int,
) -> Path | None:
    if not cache_dir:
        return None
    root = Path(cache_dir).expanduser()
    name = "_".join(
        [
            "phase1",
            model_cache_id(model=model, gn_groups=gn_groups, gn_affine=gn_affine),
            f"seed{seed}",
            f"eps{_safe_float(eps)}",
            f"delta{_safe_float(delta)}",
            f"epsfrac{_safe_float(phase1_eps_frac)}",
            f"epochs{phase1_epochs}",
            f"batch{batchsize}",
            f"parts{batch_partitions}",
            f"sampling{sampling_scheme}",
            f"clip{_safe_float(clip)}",
            f"lr{_safe_float(lr)}",
            f"momentum{_safe_float(momentum)}",
            f"sigma{_safe_float(sigma1)}",
            f"params{total_params}",
        ]
    )
    return root / f"{name}.pt"


def move_optimizer_state_to_device(optimizer, *, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device=device)


def save_phase1_cache(
    *,
    path: Path,
    net: nn.Module,
    optimizer,
    score_state: dict[str, torch.Tensor | int | float],
    metadata: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": net.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "score_state": score_state,
            "rng_state": get_rng_state(),
            "metadata": metadata,
        },
        path,
    )


def load_phase1_cache(
    *,
    path: Path,
    net: nn.Module,
    optimizer,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor | int | float]:
    try:
        checkpoint = torch.load(
            path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    net.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    move_optimizer_state_to_device(optimizer, device=device)
    score_state = checkpoint["score_state"]
    for key in ("abs", "sq", "noise_floor"):
        score_state[key] = score_state[key].to(device=device, dtype=dtype)
    score_state["steps"] = int(score_state["steps"])
    set_rng_state(checkpoint["rng_state"])
    return score_state
