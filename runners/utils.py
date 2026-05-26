import torch
import torchvision
import torchvision.transforms as transformers
from pathlib import Path
import sys
from typing import Iterator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rs_core5.privacy import get_epsilon


class PoissonBatchSampler(torch.utils.data.Sampler):
    """Yield independent Poisson DP-step samples.

    The runner is responsible for splitting each yielded logical batch into
    BackPACK-sized microbatches. The sampler itself does not duplicate or fill
    empty chunks.
    """

    def __init__(
        self,
        *,
        dataset_size: int,
        expected_batch_size: int,
        batch_partitions: int,
    ) -> None:
        if dataset_size <= 0:
            raise ValueError("dataset_size must be positive")
        if expected_batch_size <= 0:
            raise ValueError("expected_batch_size must be positive")
        if batch_partitions <= 0:
            raise ValueError("batch_partitions must be positive")
        self.dataset_size = int(dataset_size)
        self.expected_batch_size = int(expected_batch_size)
        self.sample_rate = min(1.0, self.expected_batch_size / self.dataset_size)
        self.steps_per_epoch = max(1, int(round(1.0 / self.sample_rate)))

    def __iter__(self) -> Iterator[list[int]]:
        yielded = 0
        while yielded < self.steps_per_epoch:
            selected = torch.nonzero(
                torch.rand(self.dataset_size) < self.sample_rate,
                as_tuple=False,
            ).flatten()
            if selected.numel() == 0:
                continue
            selected = selected[torch.randperm(selected.numel())]
            yielded += 1
            yield selected.tolist()

    def __len__(self) -> int:
        return self.steps_per_epoch


def dataloader(args, path):
    data_root = Path(path).expanduser()
    download = bool(getattr(args, "download_data", True))
    dataset = str(getattr(args, "dataset", "cifar10")).lower()

    if dataset == "cifar10":
        transform = transformers.Compose([
            transformers.ToTensor(),
            transformers.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        dataset_cls = torchvision.datasets.CIFAR10
    elif dataset == "mnist":
        transform = transformers.Compose([
            transformers.ToTensor(),
            transformers.Normalize((0.1307,), (0.3081,)),
        ])
        dataset_cls = torchvision.datasets.MNIST
    elif dataset in {"fmnist", "fashion_mnist", "fashion-mnist"}:
        transform = transformers.Compose([
            transformers.ToTensor(),
            transformers.Normalize((0.2860,), (0.3530,)),
        ])
        dataset_cls = torchvision.datasets.FashionMNIST
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    trainset = dataset_cls(
        root=str(data_root),
        train=True,
        download=download,
        transform=transform,
    )
    testset = dataset_cls(
        root=str(data_root),
        train=False,
        download=download,
        transform=transform,
    )

    train_batch_size = args.batchsize // args.batch_partitions
    test_batch_size = getattr(args, "test_batchsize", None) or train_batch_size
    num_workers = int(getattr(args, "num_workers", 0))
    pin_memory = torch.cuda.is_available()

    sampling_scheme = getattr(args, "sampling_scheme", "fixed_shuffle")
    if sampling_scheme == "poisson":
        trainloader = torch.utils.data.DataLoader(
            trainset,
            batch_sampler=PoissonBatchSampler(
                dataset_size=len(trainset),
                expected_batch_size=args.batchsize,
                batch_partitions=args.batch_partitions,
            ),
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=num_workers > 0,
        )
    elif sampling_scheme == "fixed_shuffle":
        trainloader = torch.utils.data.DataLoader(
            trainset,
            batch_size=train_batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=num_workers > 0,
        )
    else:
        raise ValueError(f"Unsupported sampling scheme: {sampling_scheme}")
    testloader = torch.utils.data.DataLoader(
        testset,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )

    return trainloader, testloader
