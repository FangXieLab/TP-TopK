"""Phase 2 capture diagnostic aggregation helpers."""

from __future__ import annotations


def init_capture_state() -> dict[str, float | int]:
    return {
        "full_energy_sum": 0.0,
        "projected_energy_sum": 0.0,
        "capture_sum": 0.0,
        "steps": 0,
    }


def summarize_capture_state(state: dict[str, float | int]) -> dict[str, float | int]:
    full_energy_sum = float(state["full_energy_sum"])
    projected_energy_sum = float(state["projected_energy_sum"])
    steps = int(state["steps"])
    return {
        "phase2_capture_energy_ratio": (
            projected_energy_sum / full_energy_sum if full_energy_sum > 0 else ""
        ),
        "phase2_capture_mean": (
            float(state["capture_sum"]) / steps if steps > 0 else ""
        ),
        "phase2_capture_full_energy_sum": full_energy_sum,
        "phase2_capture_projected_energy_sum": projected_energy_sum,
        "phase2_capture_steps": steps,
    }
