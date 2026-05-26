"""Path helpers for experiment outputs."""

from __future__ import annotations

from pathlib import Path


def safe_path_tag(value: object) -> str:
    """Format a value for deterministic result file names."""
    text = str(value)
    return (
        text.replace("-", "m")
        .replace("+", "")
        .replace(".", "p")
        .replace("/", "_")
        .replace(" ", "")
    )


def method_slug(method: str) -> str:
    """Normalize a display method name for result file names."""
    return method.lower().replace(" ", "_").replace("-", "_")


def raw_result_csv_path(
    outdir: Path,
    *,
    method: str,
    eps: float,
    active_rate: float,
    model: str,
    lr: float,
    clip: float,
    batchsize: int,
    epochs: int,
    max_microbatch_size: int,
    seed: int,
) -> Path:
    """Return the raw CSV path used by the unified method wrapper."""
    raw_dir = outdir / "raw"
    slug = method_slug(method)
    return raw_dir / (
        f"{slug}_eps{safe_path_tag(eps)}_ar{safe_path_tag(active_rate)}"
        f"_model{safe_path_tag(model)}"
        f"_lr{safe_path_tag(lr)}"
        f"_clip{safe_path_tag(clip)}"
        f"_bs{safe_path_tag(batchsize)}"
        f"_ep{safe_path_tag(epochs)}"
        f"_mb{safe_path_tag(max_microbatch_size)}"
        f"_seed{seed}.csv"
    )


def default_run_output_dir(
    output_dir: str | None = None,
    *,
    output_csv: str = "",
) -> Path:
    """Resolve an output directory from an explicit directory or raw CSV path."""
    if output_dir:
        return Path(output_dir)
    if output_csv:
        output_path = Path(output_csv)
        if output_path.parent.name == "raw":
            return output_path.parent.parent
        return output_path.parent
    return Path(".")


def default_oracle_energy_output_dir(
    oracle_energy_output_dir: str = "",
    *,
    output_csv: str = "",
) -> Path:
    """Resolve the oracle-energy diagnostic output directory."""
    return default_run_output_dir(
        oracle_energy_output_dir or None,
        output_csv=output_csv,
    )
