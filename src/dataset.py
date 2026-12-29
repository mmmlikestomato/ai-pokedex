"""Dataset, transform, and DataLoader builders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from .utils import get_device


def build_transforms(
    image_size: int,
    mean: list[float] | tuple[float, ...],
    std: list[float] | tuple[float, ...],
    is_train: bool,
    augmentation: str = "basic",
) -> transforms.Compose:
    """Build deterministic evaluation transforms or stochastic training transforms."""
    augmentation = augmentation.lower()
    if augmentation not in {"none", "basic", "strong"}:
        raise ValueError(
            "augmentation must be 'none', 'basic', or 'strong', "
            f"got {augmentation!r}."
        )
    normalization = transforms.Normalize(mean=list(mean), std=list(std))
    if not is_train or augmentation == "none":
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                normalization,
            ]
        )

    if image_size <= 48:
        crop: transforms.Transform = transforms.RandomCrop(
            image_size, padding=4
        )
    else:
        crop = transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0))
    layers: list[transforms.Transform] = [
        crop,
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
        transforms.ToTensor(),
        normalization,
    ]
    if augmentation == "strong":
        layers.append(transforms.RandomErasing(p=0.25, scale=(0.02, 0.2)))
    return transforms.Compose(layers)


def _loader(
    dataset: Dataset[Any],
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    seed: int,
) -> DataLoader[Any]:
    """Create a consistently configured dataloader."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        generator=generator if shuffle else None,
    )


def _imagefolder_dataset(root: Path, transform: transforms.Compose) -> datasets.ImageFolder:
    """Open an ImageFolder with a clear error when a split is missing."""
    if not root.is_dir():
        raise FileNotFoundError(f"ImageFolder split directory not found: {root}")
    return datasets.ImageFolder(root=str(root), transform=transform)


def build_dataloaders(
    config: dict[str, Any],
) -> tuple[DataLoader[Any], DataLoader[Any], DataLoader[Any], list[str]]:
    """Build train, validation, and test loaders for CIFAR-10 or ImageFolder."""
    data_config = config["dataset"]
    dataset_type = str(data_config["type"]).lower()
    batch_size = int(data_config.get("batch_size", config.get("batch_size", 32)))
    num_workers = int(data_config.get("num_workers", 0))
    image_size = int(data_config.get("image_size", 32))
    augmentation = str(data_config.get("augmentation", "basic")).lower()
    mean = data_config.get("mean", (0.485, 0.456, 0.406))
    std = data_config.get("std", (0.229, 0.224, 0.225))
    seed = int(config.get("seed", 42))
    device = get_device(str(config.get("device", "auto")))
    pin_memory = device.type == "cuda"

    train_transform = build_transforms(
        image_size, mean, std, is_train=True, augmentation=augmentation
    )
    eval_transform = build_transforms(
        image_size, mean, std, is_train=False, augmentation=augmentation
    )

    if dataset_type == "cifar10":
        data_dir = Path(data_config.get("data_dir", data_config.get("root", "data")))
        download = bool(data_config.get("download", True))
        # Keep separate dataset instances so train data can never see eval transforms.
        train_source = datasets.CIFAR10(
            root=str(data_dir),
            train=True,
            download=download,
            transform=train_transform,
        )
        val_source = datasets.CIFAR10(
            root=str(data_dir),
            train=True,
            download=download,
            transform=eval_transform,
        )
        test_set = datasets.CIFAR10(
            root=str(data_dir),
            train=False,
            download=download,
            transform=eval_transform,
        )
        val_ratio = float(data_config.get("val_ratio", 0.1))
        if not 0.0 < val_ratio < 1.0:
            raise ValueError("dataset.val_ratio must be between 0 and 1.")
        val_size = int(len(train_source) * val_ratio)
        train_size = len(train_source) - val_size
        split_generator = torch.Generator().manual_seed(seed)
        permutation = torch.randperm(len(train_source), generator=split_generator).tolist()
        train_set: Dataset[Any] = Subset(train_source, permutation[:train_size])
        val_set: Dataset[Any] = Subset(val_source, permutation[train_size:])
        class_names = list(test_set.classes)
        test_set_or_loader: Dataset[Any] | DataLoader[Any] = test_set
    elif dataset_type == "imagefolder":
        if "data_dir" not in data_config:
            raise ValueError("dataset.data_dir is required for ImageFolder datasets.")
        root = Path(data_config["data_dir"])
        train_set = _imagefolder_dataset(root / "train", train_transform)
        val_set = _imagefolder_dataset(root / "val", eval_transform)
        class_names = list(train_set.classes)
        val_classes = list(val_set.classes)
        if val_classes != class_names:
            raise ValueError(
                f"Validation classes {val_classes} do not match training classes {class_names}."
            )
        test_dir = root / "test"
        if test_dir.is_dir():
            test_set_or_loader = _imagefolder_dataset(test_dir, eval_transform)
            test_classes = list(test_set_or_loader.classes)
            if test_classes != class_names:
                raise ValueError(
                    f"Test classes {test_classes} do not match training classes {class_names}."
                )
        else:
            test_set_or_loader = None
    else:
        raise ValueError(
            "dataset.type must be 'cifar10' or 'imagefolder', "
            f"got {dataset_type!r}."
        )

    train_loader = _loader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        seed=seed,
    )
    val_loader = _loader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        seed=seed,
    )
    if dataset_type == "imagefolder" and test_set_or_loader is None:
        test_loader = val_loader
    else:
        assert test_set_or_loader is not None
        test_loader = _loader(
            test_set_or_loader,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            seed=seed,
        )
    return train_loader, val_loader, test_loader, class_names
