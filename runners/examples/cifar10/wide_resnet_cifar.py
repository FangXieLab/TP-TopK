"""WideResNet models for CIFAR-10 with GroupNorm."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_count(num_channels: int, requested_groups: int) -> int:
    if requested_groups <= 0:
        raise ValueError(f"gn_groups must be positive, got {requested_groups}")
    if num_channels % requested_groups == 0:
        return requested_groups
    return 1


def _group_norm(num_channels: int, requested_groups: int) -> nn.GroupNorm:
    return nn.GroupNorm(
        num_groups=_group_count(num_channels, requested_groups),
        num_channels=num_channels,
    )


class WideBasicBlock(nn.Module):
    def __init__(
        self,
        in_planes: int,
        out_planes: int,
        stride: int,
        dropout: float,
        gn_groups: int,
    ) -> None:
        super().__init__()
        self.equal_in_out = in_planes == out_planes
        self.dropout = float(dropout)
        self.gn1 = _group_norm(in_planes, gn_groups)
        self.conv1 = nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.gn2 = _group_norm(out_planes, gn_groups)
        self.conv2 = nn.Conv2d(
            out_planes,
            out_planes,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.shortcut = (
            None
            if self.equal_in_out and stride == 1
            else nn.Conv2d(
                in_planes,
                out_planes,
                kernel_size=1,
                stride=stride,
                padding=0,
                bias=False,
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.gn1(x))
        shortcut = x if self.shortcut is None else self.shortcut(out)
        out = self.conv1(out)
        out = F.relu(self.gn2(out))
        if self.dropout > 0:
            out = F.dropout(out, p=self.dropout, training=self.training)
        out = self.conv2(out)
        return shortcut + out


class NetworkBlock(nn.Module):
    def __init__(
        self,
        num_blocks: int,
        in_planes: int,
        out_planes: int,
        stride: int,
        dropout: float,
        gn_groups: int,
    ) -> None:
        super().__init__()
        layers = []
        for block_idx in range(num_blocks):
            layers.append(
                WideBasicBlock(
                    in_planes=in_planes if block_idx == 0 else out_planes,
                    out_planes=out_planes,
                    stride=stride if block_idx == 0 else 1,
                    dropout=dropout,
                    gn_groups=gn_groups,
                )
            )
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class WideResNet(nn.Module):
    def __init__(
        self,
        depth: int,
        widen_factor: int,
        num_classes: int,
        gn_groups: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if (depth - 4) % 6 != 0:
            raise ValueError(f"WideResNet depth must be 6n+4, got {depth}")
        blocks_per_group = (depth - 4) // 6
        channels = [16, 16 * widen_factor, 32 * widen_factor, 64 * widen_factor]

        self.conv1 = nn.Conv2d(
            3,
            channels[0],
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.block1 = NetworkBlock(
            blocks_per_group,
            channels[0],
            channels[1],
            stride=1,
            dropout=dropout,
            gn_groups=gn_groups,
        )
        self.block2 = NetworkBlock(
            blocks_per_group,
            channels[1],
            channels[2],
            stride=2,
            dropout=dropout,
            gn_groups=gn_groups,
        )
        self.block3 = NetworkBlock(
            blocks_per_group,
            channels[2],
            channels[3],
            stride=2,
            dropout=dropout,
            gn_groups=gn_groups,
        )
        self.gn = _group_norm(channels[3], gn_groups)
        self.fc = nn.Linear(channels[3], num_classes)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                fan_out = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
                module.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            elif isinstance(module, nn.GroupNorm):
                module.weight.data.fill_(1)
                module.bias.data.zero_()
            elif isinstance(module, nn.Linear):
                module.bias.data.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.block1(out)
        out = self.block2(out)
        out = self.block3(out)
        out = F.relu(self.gn(out))
        out = F.adaptive_avg_pool2d(out, output_size=1)
        out = torch.flatten(out, 1)
        return self.fc(out)


def cifar_wrn16_4_gn(num_classes: int = 10, gn_groups: int = 8) -> nn.Module:
    return WideResNet(
        depth=16,
        widen_factor=4,
        num_classes=num_classes,
        gn_groups=gn_groups,
        dropout=0.0,
    )
