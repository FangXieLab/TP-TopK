"""Poisson-sampling diagnostics."""

from __future__ import annotations

import numpy as np


def print_poisson_summary(
    batch_sizes: list[int],
    microbatch_counts: list[int],
) -> None:
    if not batch_sizes:
        return
    bs = np.array(batch_sizes)
    mb = np.array(microbatch_counts)
    print(
        "[POISSON_SUMMARY] "
        f"steps={len(bs)} "
        f"bs_min={bs.min()} bs_mean={bs.mean():.2f} bs_max={bs.max()} "
        f"bs_p95={np.percentile(bs, 95):.1f} "
        f"micro_max={mb.max()} micro_mean={mb.mean():.2f}",
        flush=True,
    )
