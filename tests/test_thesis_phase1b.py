"""Offline tests for Grad-CAM, explainability artifacts, and robustness curves."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pytest
import torch
from PIL import Image

from src import train
from src.explain import (
    GradCAM,
    overlay_gradcam,
    run_explainability_suite,
)
from src.model import CustomResCNN, SEResCNN


def _make_image(path: Path, class_index: int, sample_index: int) -> None:
    """Create a deterministic synthetic RGB image."""
    size = 32
    image = Image.new("RGB", (size, size))
    image.putdata(
        [
            (
                (class_index * 71 + sample_index * 17 + x * 3) % 256,
                (class_index * 47 + sample_index * 13 + y * 4) % 256,
                (class_index * 31 + (x + y) * 5) % 256,
            )
            for y in range(size)
            for x in range(size)
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


@pytest.fixture(scope="module")
def synthetic_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Train one tiny synthetic ImageFolder checkpoint for both Phase 1B tests."""
    root = tmp_path_factory.mktemp("phase1b")
    data_dir = root / "dataset"
    for class_index, class_name in enumerate(("alpha", "beta", "gamma")):
        for split, count in (("train", 4), ("val", 2), ("test", 3)):
            for sample_index in range(count):
                _make_image(
                    data_dir / split / class_name / f"{sample_index:03d}.png",
                    class_index,
                    sample_index,
                )
    output_dir = root / "run"
    config = {
        "seed": 13,
        "device": "cpu",
        "output_dir": str(output_dir),
        "model": {
            "name": "res_cnn",
            "base_channels": 4,
            "dropout": 0.0,
            "in_channels": 3,
        },
        "dataset": {
            "type": "imagefolder",
            "data_dir": str(data_dir),
            "image_size": 16,
            "batch_size": 3,
            "num_workers": 0,
            "augmentation": "basic",
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
        },
        "training": {
            "epochs": 1,
            "lr": 0.01,
            "weight_decay": 0.0,
            "label_smoothing": 0.0,
            "mixup_alpha": 0.0,
            "early_stopping_patience": 5,
        },
    }
    result = train.run_training(config)
    return {
        "checkpoint": result["best_checkpoint"],
        "root": root,
    }


@pytest.mark.parametrize(
    "model_factory",
    [
        lambda: CustomResCNN(num_classes=3, base_channels=4, dropout=0.0),
        lambda: SEResCNN(
            num_classes=3, base_channels=4, dropout=0.0, se_reduction=2
        ),
    ],
    ids=["res_cnn", "se_res_cnn"],
)
def test_gradcam_heatmap_and_overlay(model_factory: Any) -> None:
    torch.manual_seed(5)
    model = model_factory()
    model.eval()
    target_layer = model.get_target_layer()
    hook_registries = (
        "_forward_hooks",
        "_forward_pre_hooks",
        "_backward_hooks",
        "_backward_pre_hooks",
    )
    hooks_before = {
        name: len(getattr(target_layer, name, {})) for name in hook_registries
    }
    grad_cam = GradCAM(model)
    inputs = torch.randn(1, 3, 32, 32)

    heatmap, predicted_class, confidence = grad_cam.generate(inputs)

    assert heatmap.shape == (32, 32)
    assert heatmap.dtype == np.float32
    assert np.isfinite(heatmap).all()
    assert float(heatmap.min()) >= 0.0
    assert float(heatmap.max()) <= 1.0
    assert 0 <= predicted_class < 3
    assert 0.0 <= confidence <= 1.0
    grad_cam.close()
    grad_cam.close()
    hooks_after = {
        name: len(getattr(target_layer, name, {})) for name in hook_registries
    }
    assert hooks_after == hooks_before

    image = Image.new("RGB", (48, 32), color=(80, 110, 140))
    overlay = overlay_gradcam(image, heatmap, alpha=0.45)
    assert isinstance(overlay, Image.Image)
    assert overlay.mode == "RGB"
    assert overlay.size == image.size


def test_explainability_suite_end_to_end(
    synthetic_checkpoint: dict[str, Any],
) -> None:
    output_dir = synthetic_checkpoint["root"] / "explainability"
    result = run_explainability_suite(
        synthetic_checkpoint["checkpoint"],
        output_dir,
        num_gradcam=4,
        max_tsne_samples=9,
        max_errors=4,
        max_robustness_batches=1,
        device="cpu",
    )

    expected_files = (
        "gradcam_grid.png",
        "tsne_features.png",
        "misclassified_gallery.png",
        "misclassified_samples.json",
        "robustness.json",
        "robustness_curve.png",
    )
    for filename in expected_files:
        artifact = output_dir / filename
        assert artifact.is_file()
        assert artifact.stat().st_size > 0

    assert set(result["artifacts"]) == {
        "gradcam_grid",
        "tsne_plot",
        "misclassified_gallery",
        "misclassified_samples",
        "robustness_summary",
        "robustness_curve",
    }
    assert all(Path(path).is_file() for path in result["artifacts"].values())

    misclassified = json.loads(
        (output_dir / "misclassified_samples.json").read_text(encoding="utf-8")
    )
    assert misclassified["total_samples"] == 9
    assert 0 <= misclassified["total_errors"] <= 9
    assert len(misclassified["top_errors"]) <= 4

    robustness = json.loads(
        (output_dir / "robustness.json").read_text(encoding="utf-8")
    )
    assert list(robustness) == [
        "gaussian_noise",
        "gaussian_blur",
        "brightness",
    ]
    assert all(len(entry["accuracy"]) == 5 for entry in robustness.values())
