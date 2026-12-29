"""Test-set evaluation and command-line entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from .dataset import build_dataloaders
from .model import build_model
from .utils import get_device, load_checkpoint, load_config


def _top_k_accuracy(logits: torch.Tensor, targets: torch.Tensor, k: int) -> float:
    """Compute accuracy over the k highest-scoring classes."""
    predictions = logits.topk(k, dim=1).indices
    correct = predictions.eq(targets.unsqueeze(1)).any(dim=1).sum().item()
    return float(correct / targets.numel())


def _save_confusion_matrix(
    matrix: np.ndarray, class_names: list[str], output_path: Path
) -> None:
    """Save a readable confusion matrix figure."""
    size = max(6.0, min(14.0, len(class_names) * 0.55 + 2.0))
    figure, axis = plt.subplots(figsize=(size, size))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set(
        title="Confusion Matrix",
        xlabel="Predicted label",
        ylabel="True label",
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right")

    threshold = matrix.max() / 2.0 if matrix.size and matrix.max() else 0.0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(int(matrix[row, column])),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def run_evaluation(
    checkpoint: str | Path,
    *,
    config_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    """Evaluate a checkpoint, save JSON and a confusion matrix, and return the report."""
    resolved_device = get_device(device)
    checkpoint_data = load_checkpoint(checkpoint, resolved_device)
    config = (
        load_config(config_path)
        if config_path is not None
        else dict(checkpoint_data["config"])
    )
    config["device"] = str(resolved_device)
    class_names = [str(name) for name in checkpoint_data["class_names"]]
    model = build_model(config, num_classes=len(class_names)).to(resolved_device)
    model.load_state_dict(checkpoint_data["model_state_dict"])
    model.eval()

    _, _, test_loader, loaded_class_names = build_dataloaders(config)
    if loaded_class_names != class_names:
        raise ValueError(
            "The evaluation dataset classes do not match the checkpoint class names: "
            f"{loaded_class_names} != {class_names}."
        )

    all_logits: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    with torch.inference_mode():
        for inputs, targets in test_loader:
            logits = model(inputs.to(resolved_device)).cpu()
            all_logits.append(logits)
            all_targets.append(targets.cpu())
    if not all_logits:
        raise RuntimeError("Cannot evaluate an empty test loader.")

    logits_tensor = torch.cat(all_logits)
    targets_tensor = torch.cat(all_targets)
    predictions = logits_tensor.argmax(dim=1)
    num_classes = len(class_names)
    target_labels = list(range(num_classes))
    metrics = {
        "top1_accuracy": _top_k_accuracy(logits_tensor, targets_tensor, 1),
        "top3_accuracy": _top_k_accuracy(
            logits_tensor, targets_tensor, min(3, num_classes)
        ),
        "top5_accuracy": _top_k_accuracy(
            logits_tensor, targets_tensor, min(5, num_classes)
        ),
        "macro_f1": float(
            f1_score(
                targets_tensor.numpy(),
                predictions.numpy(),
                labels=target_labels,
                average="macro",
                zero_division=0,
            )
        ),
    }
    report = classification_report(
        targets_tensor.numpy(),
        predictions.numpy(),
        labels=target_labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(
        targets_tensor.numpy(), predictions.numpy(), labels=target_labels
    )

    destination = (
        Path(output_dir)
        if output_dir is not None
        else Path(config.get("output_dir", "outputs")) / "evaluation"
    )
    destination.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "num_samples": int(targets_tensor.numel()),
        **metrics,
        "classification_report": report,
    }
    summary_path = destination / "eval_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    _save_confusion_matrix(matrix, class_names, destination / "confusion_matrix.png")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to best.pt or last.pt.")
    parser.add_argument(
        "--config",
        help="Optional config override; defaults to the config stored in the checkpoint.",
    )
    parser.add_argument("--output-dir", help="Directory for evaluation artifacts.")
    parser.add_argument(
        "--device",
        choices=("auto", "mps", "cuda", "cpu"),
        default="auto",
    )
    return parser.parse_args()


def main() -> None:
    """Run test-set evaluation from command-line arguments."""
    args = _parse_args()
    summary = run_evaluation(
        args.checkpoint,
        config_path=args.config,
        output_dir=args.output_dir,
        device=args.device,
    )
    print(f"Test samples: {summary['num_samples']}")
    print(f"Top-1 accuracy: {summary['top1_accuracy']:.2%}")
    print(f"Top-3 accuracy: {summary['top3_accuracy']:.2%}")
    print(f"Top-K accuracy: {summary['top5_accuracy']:.2%}")
    print(f"Macro-F1: {summary['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
