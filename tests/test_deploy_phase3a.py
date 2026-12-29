"""Offline integration test for pruning, ONNX quantization, and Pareto reporting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from PIL import Image

from src import compress, train
from src.model import build_model
from src.utils import load_checkpoint


def _make_image(path: Path, class_index: int, sample_index: int) -> None:
    """Create a deterministic synthetic RGB image."""
    size = 24
    image = Image.new("RGB", (size, size))
    image.putdata(
        [
            (
                (class_index * 71 + sample_index * 17 + x * 3) % 256,
                (class_index * 43 + sample_index * 13 + y * 4) % 256,
                (class_index * 29 + (x + y) * 5) % 256,
            )
            for y in range(size)
            for x in range(size)
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def test_pruning_onnx_int8_and_compression_pipeline(tmp_path: Path) -> None:
    data_dir = tmp_path / "dataset"
    for class_index, class_name in enumerate(("alpha", "beta", "gamma")):
        for split, count in (("train", 3), ("val", 2), ("test", 2)):
            for sample_index in range(count):
                _make_image(
                    data_dir / split / class_name / f"{sample_index:03d}.png",
                    class_index,
                    sample_index,
                )
    source_dir = tmp_path / "source_run"
    config = {
        "seed": 29,
        "device": "cpu",
        "output_dir": str(source_dir),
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
    training_result = train.run_training(config, max_train_batches=1)
    output_dir = tmp_path / "deployment"

    result = compress.run_compression_pipeline(
        training_result["best_checkpoint"],
        output_dir,
        prune_amount=0.3,
        finetune_epochs=1,
        calibration_batches=2,
        max_train_batches=1,
        device="cpu",
    )

    expected_artifacts = (
        "model_pruned.pt",
        "model_fp32.onnx",
        "model_fp32.onnx.meta.json",
        "model_int8.onnx",
        "model_int8.onnx.meta.json",
        "compression_summary.json",
        "compression_table.md",
        "compression_table.tex",
        "pareto_frontier.png",
    )
    for filename in expected_artifacts:
        artifact = output_dir / filename
        assert artifact.is_file()
        assert artifact.stat().st_size > 0

    pruned_checkpoint = load_checkpoint(
        output_dir / "model_pruned.pt", torch.device("cpu")
    )
    pruned_model = build_model(pruned_checkpoint["config"], num_classes=3)
    pruned_model.load_state_dict(pruned_checkpoint["model_state_dict"])
    assert compress.compute_model_sparsity(pruned_model) > 0.1

    assert result["max_abs_diff"] < 1e-3
    assert result["quant_mode"] in {"static_qdq", "dynamic"}
    summary = json.loads(
        (output_dir / "compression_summary.json").read_text(encoding="utf-8")
    )
    variants = summary["variants"]
    assert [variant["name"] for variant in variants] == [
        "PyTorch FP32",
        "PyTorch Pruned + FT",
        "ONNX FP32",
        "ONNX INT8",
    ]
    for variant in variants:
        assert 0.0 <= variant["top1_accuracy"] <= 1.0
        assert 0.0 <= variant["top3_accuracy"] <= 1.0
        assert 0.0 <= variant["macro_f1"] <= 1.0
        assert variant["latency_ms"] > 0.0
        assert variant["fps"] > 0.0
        assert variant["size_mb"] > 0.0
        assert variant["speedup"] > 0.0
        assert variant["compression_ratio"] > 0.0
    assert variants[1]["sparsity"] > 0.1

    fp32_metadata = json.loads(
        (output_dir / "model_fp32.onnx.meta.json").read_text(encoding="utf-8")
    )
    int8_metadata = json.loads(
        (output_dir / "model_int8.onnx.meta.json").read_text(encoding="utf-8")
    )
    assert fp32_metadata["format"] == "onnx_fp32"
    assert int8_metadata["format"] == "onnx_int8"
    assert fp32_metadata["class_names"] == ["alpha", "beta", "gamma"]
    assert "\\toprule" in (output_dir / "compression_table.tex").read_text(
        encoding="utf-8"
    )
    assert (output_dir / "pareto_frontier.png").read_bytes().startswith(b"\x89PNG")
