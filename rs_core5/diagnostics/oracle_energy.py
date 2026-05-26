"""Oracle-energy diagnostic row construction."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from rs_core5.io.csv import append_rows_csv


def parse_rho_grid(grid: str) -> list[float]:
    rhos: list[float] = []
    for item in grid.replace(" ", ",").split(","):
        item = item.strip()
        if not item:
            continue
        value = float(item)
        if not 0.0 < value <= 1.0:
            raise ValueError("--oracle-energy-rho-grid values must be in (0, 1]")
        rhos.append(value)
    if not rhos:
        raise ValueError("--oracle-energy-rho-grid must contain at least one rho")
    return rhos


def oracle_energy_rows_from_tensors(
    *,
    score: torch.Tensor,
    clean_grad: torch.Tensor,
    rho_grid: list[float],
    selected_active_dim: int,
) -> list[dict[str, float | int | bool]]:
    if score.numel() != clean_grad.numel():
        raise ValueError(
            "Oracle energy diagnostic score/gradient size mismatch: "
            f"score.numel()={score.numel()} vs G_hat_flat.numel()={clean_grad.numel()}"
        )
    d = int(score.numel())
    if d <= 0:
        raise ValueError("Oracle energy diagnostic requires at least one coordinate.")
    selected_active_dim = max(0, min(d, int(selected_active_dim)))
    selected_rho = selected_active_dim / d
    rhos = sorted({float(rho) for rho in rho_grid} | {selected_rho, 1.0})
    g_sq = clean_grad.detach().float().pow(2)
    total_energy = float(g_sq.sum().item())
    if total_energy < 1e-12:
        print(
            "WARNING: Oracle energy capture clean gradient energy is near zero; "
            "setting alpha_oracle to 0.0.",
            flush=True,
        )
    rows = []
    for rho in rhos:
        if rho <= 0.0:
            continue
        is_selected = abs(rho - selected_rho) <= 1e-12
        k = selected_active_dim if is_selected else max(1, min(d, int(rho * d)))
        if k <= 0:
            active_energy = 0.0
            alpha_oracle = 0.0
        else:
            top_idx = torch.topk(score.detach().float(), k).indices
            active_energy = float(g_sq[top_idx].sum().item())
            alpha_oracle = (
                0.0
                if total_energy < 1e-12
                else active_energy / (total_energy + 1e-12)
            )
        alpha_random = k / d
        rows.append(
            {
                "rho": rho,
                "k": k,
                "alpha_oracle": alpha_oracle,
                "alpha_random": alpha_random,
                "alpha_gain": alpha_oracle - alpha_random,
                "oracle_active_energy": active_energy,
                "oracle_total_energy": total_energy,
                "is_selected_rho": is_selected,
            }
        )
    if total_energy >= 1e-12:
        rho_one = [row for row in rows if int(row["k"]) == d]
        if rho_one and abs(float(rho_one[-1]["alpha_oracle"]) - 1.0) > 1e-3:
            raise AssertionError(
                "Oracle energy diagnostic expected rho=1.0 to capture all energy; "
                f"got alpha_oracle={rho_one[-1]['alpha_oracle']}"
            )
    return rows


def write_oracle_energy_outputs(
    *,
    output_dir: Path,
    rows: list[dict[str, float | int | bool | str]],
    metadata: dict[str, float | int | str | bool],
) -> dict[str, str]:
    for row in rows:
        row.update(metadata)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "oracle_energy_capture_curve.csv"
    json_path = output_dir / "oracle_energy_capture_curve.json"
    append_rows_csv(csv_path, rows)
    payload = {
        "warning": (
            "Oracle energy capture uses non-private clean gradients. "
            "For post-hoc diagnostics only."
        ),
        **metadata,
        "rows": rows,
    }
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Saved oracle energy capture curve: {csv_path}", flush=True)
    print(f"Saved oracle energy capture JSON: {json_path}", flush=True)
    return {
        "oracle_energy_curve_csv": str(csv_path),
        "oracle_energy_curve_json": str(json_path),
    }
