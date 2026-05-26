"""Model parameter structure helpers."""

from __future__ import annotations

import torch.nn as nn


def num_parameters(net: nn.Module) -> int:
    return sum(parameter.numel() for parameter in net.parameters())


def parameter_slices(net: nn.Module) -> list[tuple[str, int, int]]:
    slices = []
    offset = 0
    for name, parameter in net.named_parameters():
        next_offset = offset + parameter.numel()
        slices.append((name, offset, next_offset))
        offset = next_offset
    return slices
