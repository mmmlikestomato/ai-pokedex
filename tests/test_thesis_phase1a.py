"""Offline tests for Phase 1A model, ablation, efficiency, and benchmark features."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import torch
import yaml
from PIL import Image
from torch import nn
from torchvision import transforms

from src import benchmark, train
from src.dataset import build_dataloaders, build_transforms
from src.model import (
    CustomResCNN,
    ResNet18Small,
    SEResCNN,
    SimpleCNN,
    build_model,
    measure_model_efficiency,
)


def _make_image(path: Path, class_index: int, sample_index: int, size: int = 32) -> None:
    """Create a deterministic synthetic RGB image."""
    image = Image.new("RGB", (size, size))
    pixels = [
        (
            (class_index * 67 + sample_index * 13 + x * 3) % 256,
            (class_index * 43 + sample_index * 19 + y * 4) % 256,
            (class_index * 29 + (x + y) * 5) % 256,
        )
        for y in range(size)
        for x in range(size)
    ]
    image.putdata(pixels)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def _make_imagefolder(root: Path) -> None:
    """Create three classes with enough samples for small batches and validation."""
    for class_index, class_name in enumerate(("alpha", "beta", "gamma")):
        for split, count in (("train", 6), ("val", 3), ("test", 3)):
            for sample_index in range(count):
                _make_image(
                    root / split / class_name / f"{sample_index:03d}.png",
                    class_index,
                    sample_index,
                )


def _base_config(data_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Return a compact CPU ImageFolder configuration."""
    return {
        "seed": 19,
        "device": "cpu",
        "output_dir": str(output_dir),
        "model": {
            "name": "res_cnn",
            "base_channels": 4,
            "dropout": 0.0,
            "in_channels": 3,
            "se_reduction": 2,
        },
        "dataset": {
            "type": "imagefolder",
            "data_dir": str(data_dir),
            "image_size": 16,
            "batch_size": 4,
            "num_workers": 0,
            "augmentation": "basic",
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
        },
        "training": {
            "epochs": 2,
            "lr": 0.01,
            "weight_decay": 0.0,
            "label_smoothing": 0.0,
            "mixup_alpha": 0.0,
            "early_stopping_patience": 5,
        },
    }


@pytest.mark.parametrize(
    ("model_name", "expected_type", "feature_dim"),
    [
        ("simple_cnn", SimpleCNN, 16),
        ("res_cnn", CustomResCNN, 16),
        ("se_res_cnn", SEResCNN, 16),
        ("resnet18_small", ResNet18Small, 512),
    ],
)
def test_model_zoo_forward_features_target_and_efficiency(
    model_name: str,
    expected_type: type[nn.Module],
    feature_dim: int,
) -> None:
    config = {
        "model": {
            "name": model_name,
            "base_channels": 4,
            "dropout": 0.0,
            "se_reduction": 2,
        }
    }
    model = build_model(config, num_classes=5)
    model.eval()

    with torch.inference_mode():
        inputs = torch.randn(2, 3, 32, 32)
        logits = model(inputs)
        features = model.extract_features(inputs)

    assert isinstance(model, expected_type)
    assert logits.shape == (2, 5)
    assert features.shape == (2, feature_dim)
    assert isinstance(model.get_target_layer(), nn.Module)
    efficiency = measure_model_efficiency(model, 32, "cpu", runs=2)
    assert efficiency["params"] > 0
    assert efficiency["model_size_mb"] > 0.0
    assert efficiency["latency_ms"] > 0.0


def test_augmentation_levels_and_dataloader_selection(tmp_path: Path) -> None:
    image = Image.new("RGB", (24, 32), color=(90, 120, 150))
    mean = [0.5, 0.5, 0.5]
    std = [0.5, 0.5, 0.5]

    no_augmentation = build_transforms(
        16, mean, std, is_train=True, augmentation="none"
    )
    assert torch.equal(no_augmentation(image), no_augmentation(image))
    assert not any(
        isinstance(layer, transforms.RandomErasing)
        for layer in no_augmentation.transforms
    )

    basic = build_transforms(16, mean, std, is_train=True, augmentation="basic")
    strong = build_transforms(16, mean, std, is_train=True, augmentation="strong")
    evaluation = build_transforms(
        16, mean, std, is_train=False, augmentation="strong"
    )
    assert basic(image).shape == (3, 16, 16)
    assert strong(image).shape == (3, 16, 16)
    assert torch.equal(evaluation(image), evaluation(image))
    assert not any(
        isinstance(layer, transforms.RandomErasing)
        for layer in basic.transforms
    )
    assert isinstance(strong.transforms[-1], transforms.RandomErasing)
    assert strong.transforms[-1].p == pytest.approx(0.25)

    data_dir = tmp_path / "augmentation_data"
    _make_imagefolder(data_dir)
    config = _base_config(data_dir, tmp_path / "unused")
    config["dataset"]["augmentation"] = "strong"
    train_loader, _, _, _ = build_dataloaders(config)
    assert isinstance(train_loader.dataset.transform.transforms[-1], transforms.RandomErasing)


def test_mixup_training_writes_rich_summary(tmp_path: Path) -> None:
    data_dir = tmp_path / "mixup_data"
    _make_imagefolder(data_dir)
    output_dir = tmp_path / "mixup_run"
    config = _base_config(data_dir, output_dir)
    config["training"]["mixup_alpha"] = 0.2

    result = train.run_training(config, max_train_batches=2)

    summary_path = output_dir / "train_summary.json"
    assert summary_path.is_file()
    saved = json.loads(summary_path.read_text(encoding="utf-8"))
    for key in (
        "params",
        "model_size_mb",
        "latency_ms",
        "model_name",
        "train_time_sec",
    ):
        assert key in saved
        assert saved[key] == result[key]
    assert saved["model_name"] == "res_cnn"
    assert saved["params"] > 0


def test_benchmark_runner_generates_all_report_artifacts(tmp_path: Path) -> None:
    data_dir = tmp_path / "benchmark_data"
    _make_imagefolder(data_dir)
    base_path = tmp_path / "base.yaml"
    base_config = _base_config(data_dir, tmp_path / "individual_runs")
    base_config["training"]["epochs"] = 1
    base_path.write_text(yaml.safe_dump(base_config), encoding="utf-8")
    suite_path = tmp_path / "suite.yaml"
    suite = {
        "base_config": base_path.name,
        "output_dir": str(tmp_path / "configured_output"),
        "experiments": [
            {
                "name": "Plain CNN",
                "group": "model_comparison",
                "overrides": {"model": {"name": "simple_cnn"}},
            },
            {
                "name": "SE-ResCNN Strong",
                "group": "ablation",
                "overrides": {
                    "model.name": "se_res_cnn",
                    "dataset.augmentation": "strong",
                    "training.mixup_alpha": 0.2,
                },
            },
        ],
    }
    suite_path.write_text(yaml.safe_dump(suite), encoding="utf-8")
    output_dir = tmp_path / "benchmark_output"

    result = benchmark.run_benchmark(
        suite_path,
        epochs=1,
        max_train_batches=1,
        output_dir=output_dir,
    )

    summary_path = output_dir / "benchmark_summary.json"
    markdown_path = output_dir / "comparison_table.md"
    latex_path = output_dir / "comparison_table.tex"
    chart_path = output_dir / "model_comparison.png"
    for artifact in (summary_path, markdown_path, latex_path, chart_path):
        assert artifact.is_file()
        assert artifact.stat().st_size > 0

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert len(result["experiments"]) == 2
    assert len(summary["experiments"]) == 2
    expected_keys = {
        "name",
        "group",
        "model_name",
        "params",
        "model_size_mb",
        "latency_ms",
        "best_val_acc",
        "test_top1",
        "test_top3",
        "macro_f1",
        "train_time_sec",
    }
    assert expected_keys <= set(summary["experiments"][0])
    assert summary["experiments"][1]["model_name"] == "se_res_cnn"
    assert "| Experiment | Group | Model |" in markdown_path.read_text(encoding="utf-8")
    latex = latex_path.read_text(encoding="utf-8")
    assert "\\toprule" in latex
    assert "\\bottomrule" in latex
    assert chart_path.read_bytes().startswith(b"\x89PNG")
