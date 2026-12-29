"""Shared configuration, reproducibility, device, and checkpoint utilities."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device(preference: str = "auto") -> torch.device:
    """Resolve a device, with automatic MPS, CUDA, then CPU fallback."""
    preference = preference.lower()
    if preference == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    if preference == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available on this machine.")
        return torch.device("mps")
    if preference == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available on this machine.")
        return torch.device("cuda")
    if preference == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device preference: {preference!r}")


def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a YAML configuration file as a dictionary."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {config_path}")
    return config


def save_checkpoint(
    path: str | os.PathLike[str],
    model: torch.nn.Module,
    class_names: list[str],
    config: dict[str, Any],
    epoch: int,
    val_acc: float,
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    """Save a model checkpoint with everything needed for inference."""
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "class_names": list(class_names),
        "config": config,
        "epoch": int(epoch),
        "val_acc": float(val_acc),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, checkpoint_path)


def load_checkpoint(
    path: str | os.PathLike[str], device: torch.device | str = "cpu"
) -> dict[str, Any]:
    """Load a local checkpoint onto the requested device."""
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    resolved_device = torch.device(device)
    # Project checkpoints can contain optimizer state and arbitrary config values.
    checkpoint = torch.load(
        checkpoint_path, map_location=resolved_device, weights_only=False
    )
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Not a valid project checkpoint: {checkpoint_path}")
    return checkpoint
