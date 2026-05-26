"""Data iteration helpers."""

from __future__ import annotations

import torch


def iter_microbatches(
    data: torch.Tensor,
    targets: torch.Tensor,
    max_microbatch_size: int,
):
    if max_microbatch_size <= 0 or data.shape[0] <= max_microbatch_size:
        yield data, targets
        return
    for start in range(0, data.shape[0], max_microbatch_size):
        end = min(start + max_microbatch_size, data.shape[0])
        if end > start:
            yield data[start:end], targets[start:end]
