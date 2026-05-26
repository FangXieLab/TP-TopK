"""Active-rate schedules for coordinate masks."""

from __future__ import annotations

import numpy as np


def active_rate_for_phase2_epoch(
    epoch: int,
    total_epochs: int,
    *,
    active_rate: float,
    initial_active_rate: float,
) -> float:
    if total_epochs <= 1:
        return float(active_rate)
    progress = epoch / (total_epochs - 1)
    scheduled_rate = initial_active_rate + (active_rate - initial_active_rate) * progress
    lo = min(initial_active_rate, active_rate)
    hi = max(initial_active_rate, active_rate)
    return float(np.clip(scheduled_rate, lo, hi))
