"""Offline end-to-end tests using tiny generated ImageFolder datasets."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from PIL import Image
from torch import nn

from src import evaluate, predict, train
from src.dataset import build_dataloaders
from src.model import CustomResCNN, count_parameters


def _make_image(path: Path, class_index: int, sample_index: int, size: int = 32) -> None:
    """Create a deterministic RGB image with class-dependent color structure."""
    pixels = Image.new("RGB", (size, size))
    values: list[tuple[int, int, int]] = []
    for y in range(size):
        for x in range(size):
            red = (class_index * 73 + sample_index * 11 + x * 3) % 256
            green = (class_index * 41 + sample_index * 17 + y * 4) % 256
            blue = ((x + y) * 5 + class_index * 59) % 256
            values.append((red, green, blue))
    pixels.putdata(values)
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels.save(path)


def _make_imagefolder(
    root: Path,
    *,
    class_names: tuple[str, ...] = ("alpha", "beta", "gamma"),
    train_count: int = 6,
    val_count: int = 3,
    test_count: int = 3,
    size: int = 32,
) -> None:
    """Populate train, validation, and test directory trees with synthetic images."""
    for class_index, class_name in enumerate(class_names):
        for split, count in (
            ("train", train_count),
            ("val", val_count),
            ("test", test_count),
        ):
            for sample_index in range(count):
                _make_image(
                    root / split / class_name / f"{sample_index:03d}.png",
                    class_index,
                    sample_index,
                    size=size,
                )


def _imagefolder_config(data_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Return a small, fast CPU config used by pipeline tests."""
    return {
        "seed": 7,
        "device": "cpu",
        "output_dir": str(output_dir),
        "model": {
            "base_channels": 4,
            "dropout": 0.0,
            "in_channels": 3,
        },
        "dataset": {
            "type": "imagefolder",
            "data_dir": str(data_dir),
            "image_size": 16,
            "batch_size": 4,
            "num_workers": 0,
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
        },
        "training": {
            "epochs": 2,
            "lr": 0.01,
            "weight_decay": 0.0,
            "label_smoothing": 0.0,
            "early_stopping_patience": 5,
        },
    }


def test_model_forward_shapes_and_params() -> None:
    model = CustomResCNN(num_classes=10, base_channels=32, dropout=0.2)
    model.eval()

    with torch.inference_mode():
        output_32 = model(torch.randn(2, 3, 32, 32))
        output_128 = model(torch.randn(2, 3, 128, 128))

    assert output_32.shape == (2, 10)
    assert output_128.shape == (2, 10)
    assert 0 < count_parameters(model) < 2_000_000


def test_imagefolder_transforms_isolated(tmp_path: Path) -> None:
    data_dir = tmp_path / "dataset"
    _make_imagefolder(data_dir)
    config = _imagefolder_config(data_dir, tmp_path / "unused")

    train_loader, val_loader, test_loader, class_names = build_dataloaders(config)

    assert class_names == ["alpha", "beta", "gamma"]
    train_inputs, _ = next(iter(train_loader))
    assert train_inputs.shape == (4, 3, 16, 16)
    assert torch.isfinite(train_inputs).all()

    val_first = next(iter(val_loader))[0]
    val_second = next(iter(val_loader))[0]
    test_first = next(iter(test_loader))[0]
    test_second = next(iter(test_loader))[0]
    assert torch.equal(val_first, val_second)
    assert torch.equal(test_first, test_second)


def test_single_batch_overfit() -> None:
    torch.manual_seed(123)
    inputs = torch.randn(9, 3, 16, 16)
    targets = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2])
    model = CustomResCNN(num_classes=3, base_channels=8, dropout=0.0)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    initial_loss = criterion(model(inputs), targets)
    initial_loss.backward()
    gradients = [parameter.grad for parameter in model.parameters()]
    assert all(
        gradient is not None and torch.isfinite(gradient).all()
        for gradient in gradients
    )
    optimizer.step()

    final_loss = initial_loss.detach()
    for _ in range(24):
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        final_loss = criterion(logits, targets)
        final_loss.backward()
        optimizer.step()

    assert float(final_loss.detach()) < float(initial_loss.detach())


def test_end_to_end_train_eval_predict(tmp_path: Path) -> None:
    data_dir = tmp_path / "dataset"
    _make_imagefolder(data_dir)
    output_dir = tmp_path / "run"
    config = _imagefolder_config(data_dir, output_dir)

    training_result = train.run_training(config, max_train_batches=2)
    best_checkpoint = Path(training_result["best_checkpoint"])

    assert best_checkpoint == output_dir / "best.pt"
    assert (output_dir / "best.pt").is_file()
    assert (output_dir / "last.pt").is_file()
    assert (output_dir / "history.csv").is_file()
    assert (output_dir / "training_curves.png").is_file()
    history_lines = (output_dir / "history.csv").read_text(encoding="utf-8").splitlines()
    assert len(history_lines) == 3

    evaluation_dir = tmp_path / "evaluation"
    summary = evaluate.run_evaluation(
        best_checkpoint,
        output_dir=evaluation_dir,
        device="cpu",
    )
    assert (evaluation_dir / "confusion_matrix.png").is_file()
    assert (evaluation_dir / "eval_summary.json").is_file()
    assert 0.0 <= summary["top1_accuracy"] <= 1.0
    assert 0.0 <= summary["top3_accuracy"] <= 1.0
    assert 0.0 <= summary["top5_accuracy"] <= 1.0
    assert 0.0 <= summary["macro_f1"] <= 1.0

    sample = data_dir / "test" / "alpha" / "000.png"
    predictions = predict.predict_images(
        best_checkpoint,
        sample,
        topk=5,
        device="cpu",
        print_results=False,
    )
    assert len(predictions) == 1
    ranked = predictions[0]["predictions"]
    assert len(ranked) == 3
    assert [item["class_name"] for item in ranked] == ["alpha", "beta", "gamma"]
    assert all(0.0 <= item["probability"] <= 1.0 for item in ranked)
    assert abs(sum(item["probability"] for item in ranked) - 1.0) < 1e-5
