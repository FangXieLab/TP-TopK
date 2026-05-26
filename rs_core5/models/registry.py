"""Model builders for RandomSparsification image experiments."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch.nn as nn


RUNNERS_DIR = Path(__file__).resolve().parents[2] / "runners"
if str(RUNNERS_DIR) not in sys.path:
    sys.path.insert(0, str(RUNNERS_DIR))

from dpcnn import DPCNN


MODEL_CHOICES = (
    "dpcnn",
    "cifar_resnet20_gn",
    "cifar_resnet32_gn",
    "cifar_wrn16_4_gn",
    "simple_cnn_1ch",
    "mnist_cnn",
    "mnist_cnn_gn",
    "mnist_cnn_gn_gap",
    "mnist_cnn_gn_tanh",
    "mnist_cnn_gn_tanh_gap",
    "mnist_cnn_v2",
    "mnist_deep_cnn_gn",
    "fmnist_cnn",
    "sample_convnet",
)


def _repo_root() -> Path:
    return RUNNERS_DIR


def _load_module(module_name: str, path: Path):
    if not path.exists():
        raise ImportError(f"Could not find module file: {path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_cifar_resnet_module():
    return _load_module(
        "random_sparsification_cifar_resnet",
        _repo_root() / "examples" / "cifar10" / "resnet_cifar.py",
    )


def _load_cifar_wrn_module():
    return _load_module(
        "random_sparsification_cifar_wrn",
        _repo_root() / "examples" / "cifar10" / "wide_resnet_cifar.py",
    )


def _disable_groupnorm_affine(model: nn.Module) -> nn.Module:
    """Remove GroupNorm affine params unsupported by Backpack BatchGrad here."""
    for module in model.modules():
        if isinstance(module, nn.GroupNorm) and module.affine:
            module.affine = False
            module.weight = None
            module.bias = None
    return model


def _gn(num_channels: int, requested_groups: int) -> nn.GroupNorm:
    groups = max(1, min(int(requested_groups), int(num_channels)))
    while num_channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, num_channels, affine=False)


class SimpleCNN1ch(nn.Module):
    """Small 1-channel CNN matching the Opacus MNIST SampleConvNet shape."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=8, stride=2, padding=3),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=1),
            nn.Conv2d(16, 32, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=1),
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def make_simple_cnn_1ch(num_classes: int = 10) -> nn.Sequential:
    """Return a plain Sequential model so Backpack can match built-in modules."""
    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=8, stride=2, padding=3),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=1),
        nn.Conv2d(16, 32, kernel_size=4, stride=2),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=1),
        nn.Flatten(),
        nn.Linear(32 * 4 * 4, 32),
        nn.ReLU(),
        nn.Linear(32, num_classes),
    )


def make_mnist_cnn_gn(
    *,
    num_classes: int = 10,
    width: int = 64,
    gn_groups: int = 8,
) -> nn.Sequential:
    """Wider shallow MNIST CNN with non-affine GroupNorm."""
    return nn.Sequential(
        nn.Conv2d(1, width, kernel_size=3, padding=1),
        _gn(width, gn_groups),
        nn.ReLU(),
        nn.Conv2d(width, width, kernel_size=3, padding=1),
        _gn(width, gn_groups),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
        nn.Conv2d(width, 2 * width, kernel_size=3, padding=1),
        _gn(2 * width, gn_groups),
        nn.ReLU(),
        nn.Conv2d(2 * width, 2 * width, kernel_size=3, padding=1),
        _gn(2 * width, gn_groups),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
        nn.Flatten(),
        nn.Linear(2 * width * 7 * 7, 256),
        nn.ReLU(),
        nn.Linear(256, num_classes),
    )


def make_mnist_cnn_gn_gap(
    *,
    num_classes: int = 10,
    width: int = 64,
    gn_groups: int = 8,
) -> nn.Sequential:
    """Same as mnist_cnn_gn, but replace the large FC head with GAP."""
    return nn.Sequential(
        nn.Conv2d(1, width, kernel_size=3, padding=1),
        _gn(width, gn_groups),
        nn.ReLU(),
        nn.Conv2d(width, width, kernel_size=3, padding=1),
        _gn(width, gn_groups),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
        nn.Conv2d(width, 2 * width, kernel_size=3, padding=1),
        _gn(2 * width, gn_groups),
        nn.ReLU(),
        nn.Conv2d(2 * width, 2 * width, kernel_size=3, padding=1),
        _gn(2 * width, gn_groups),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(2 * width, num_classes),
    )


def make_mnist_cnn_gn_tanh(
    *,
    num_classes: int = 10,
    width: int = 64,
    gn_groups: int = 8,
) -> nn.Sequential:
    """Same as mnist_cnn_gn, but with Tanh activations."""
    return nn.Sequential(
        nn.Conv2d(1, width, kernel_size=3, padding=1),
        _gn(width, gn_groups),
        nn.Tanh(),
        nn.Conv2d(width, width, kernel_size=3, padding=1),
        _gn(width, gn_groups),
        nn.Tanh(),
        nn.MaxPool2d(kernel_size=2),
        nn.Conv2d(width, 2 * width, kernel_size=3, padding=1),
        _gn(2 * width, gn_groups),
        nn.Tanh(),
        nn.Conv2d(2 * width, 2 * width, kernel_size=3, padding=1),
        _gn(2 * width, gn_groups),
        nn.Tanh(),
        nn.MaxPool2d(kernel_size=2),
        nn.Flatten(),
        nn.Linear(2 * width * 7 * 7, 256),
        nn.Tanh(),
        nn.Linear(256, num_classes),
    )


def make_mnist_cnn_gn_tanh_gap(
    *,
    num_classes: int = 10,
    width: int = 64,
    gn_groups: int = 8,
) -> nn.Sequential:
    """Tanh MNIST CNN with original pooling and a global-average-pool head."""
    return nn.Sequential(
        nn.Conv2d(1, width, kernel_size=3, padding=1),
        _gn(width, gn_groups),
        nn.Tanh(),
        nn.Conv2d(width, width, kernel_size=3, padding=1),
        _gn(width, gn_groups),
        nn.Tanh(),
        nn.MaxPool2d(kernel_size=2),
        nn.Conv2d(width, 2 * width, kernel_size=3, padding=1),
        _gn(2 * width, gn_groups),
        nn.Tanh(),
        nn.Conv2d(2 * width, 2 * width, kernel_size=3, padding=1),
        _gn(2 * width, gn_groups),
        nn.Tanh(),
        nn.MaxPool2d(kernel_size=2),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(2 * width, num_classes),
    )


def make_mnist_cnn_v2(
    *,
    num_classes: int = 10,
    width: int = 64,
    gn_groups: int = 8,
) -> nn.Sequential:
    """MNIST CNN with Tanh, strided convolutions, and global average pooling."""
    return nn.Sequential(
        nn.Conv2d(1, width, kernel_size=3, padding=1),
        _gn(width, gn_groups),
        nn.Tanh(),
        nn.Conv2d(width, width, kernel_size=3, stride=2, padding=1),
        _gn(width, gn_groups),
        nn.Tanh(),
        nn.Conv2d(width, 2 * width, kernel_size=3, padding=1),
        _gn(2 * width, gn_groups),
        nn.Tanh(),
        nn.Conv2d(2 * width, 2 * width, kernel_size=3, stride=2, padding=1),
        _gn(2 * width, gn_groups),
        nn.Tanh(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(2 * width, num_classes),
    )


def make_mnist_deep_cnn_gn(
    *,
    num_classes: int = 10,
    gn_groups: int = 8,
) -> nn.Sequential:
    """Three-block MNIST CNN with non-affine GroupNorm."""
    return nn.Sequential(
        nn.Conv2d(1, 32, kernel_size=3, padding=1),
        _gn(32, gn_groups),
        nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=3, padding=1),
        _gn(32, gn_groups),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        _gn(64, gn_groups),
        nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, padding=1),
        _gn(64, gn_groups),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        _gn(128, gn_groups),
        nn.ReLU(),
        nn.Conv2d(128, 128, kernel_size=3, padding=1),
        _gn(128, gn_groups),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
        nn.Flatten(),
        nn.Linear(128 * 3 * 3, 512),
        nn.ReLU(),
        nn.Linear(512, num_classes),
    )


def build_model(
    model_name: str,
    *,
    gn_groups: int = 4,
    gn_affine: bool = False,
) -> nn.Module:
    """Build an image model without changing the original DPCNN default."""
    if model_name == "dpcnn":
        return DPCNN()

    if model_name in {"simple_cnn_1ch", "mnist_cnn", "fmnist_cnn", "sample_convnet"}:
        return make_simple_cnn_1ch()

    if gn_affine:
        raise ValueError(
            "GroupNorm affine parameters are not supported by Backpack BatchGrad "
            "in this RandomSparsification runner; use --gn-affine only with a "
            "different per-sample-gradient implementation."
        )

    if model_name == "mnist_cnn_gn":
        return make_mnist_cnn_gn(gn_groups=int(gn_groups))

    if model_name == "mnist_cnn_gn_gap":
        return make_mnist_cnn_gn_gap(gn_groups=int(gn_groups))

    if model_name == "mnist_cnn_gn_tanh":
        return make_mnist_cnn_gn_tanh(gn_groups=int(gn_groups))

    if model_name == "mnist_cnn_gn_tanh_gap":
        return make_mnist_cnn_gn_tanh_gap(gn_groups=int(gn_groups))

    if model_name == "mnist_cnn_v2":
        return make_mnist_cnn_v2(gn_groups=int(gn_groups))

    if model_name == "mnist_deep_cnn_gn":
        return make_mnist_deep_cnn_gn(gn_groups=int(gn_groups))

    if model_name == "cifar_resnet20_gn":
        cifar_resnet = _load_cifar_resnet_module()
        return cifar_resnet.resnet20(
            gn_groups=int(gn_groups),
            gn_affine=False,
        )

    if model_name == "cifar_resnet32_gn":
        cifar_resnet = _load_cifar_resnet_module()
        return cifar_resnet.resnet32(
            gn_groups=int(gn_groups),
            gn_affine=False,
        )

    if model_name == "cifar_wrn16_4_gn":
        cifar_wrn = _load_cifar_wrn_module()
        return _disable_groupnorm_affine(
            cifar_wrn.cifar_wrn16_4_gn(
                num_classes=10,
                gn_groups=int(gn_groups),
            )
        )

    raise ValueError(
        f"Unsupported model {model_name!r}; expected one of {MODEL_CHOICES}"
    )
