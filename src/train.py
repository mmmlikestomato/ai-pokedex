"""Training loop and command-line entry point."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader

from .dataset import build_dataloaders
from .model import build_model, measure_model_efficiency
from .utils import get_device, load_config, save_checkpoint, set_seed


@torch.inference_mode()
def _evaluate(
    model: nn.Module, loader: DataLoader[Any], criterion: nn.Module, device: torch.device
) -> tuple[float, float]:
    """Return sample-weighted validation loss and accuracy."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        logits = model(inputs)
        loss = criterion(logits, targets)
        batch_size = targets.size(0)
        total_loss += float(loss.item()) * batch_size
        correct += int((logits.argmax(dim=1) == targets).sum().item())
        total += batch_size
    if total == 0:
        raise RuntimeError("Cannot evaluate an empty validation loader.")
    return total_loss / total, correct / total


def _write_history(path: Path, history: list[dict[str, float | int]]) -> None:
    """Write the complete epoch history as CSV."""
    fields = [
        "epoch",
        "train_loss",
        "train_acc",
        "val_loss",
        "val_acc",
        "lr",
        "elapsed_sec",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)


def plot_training_curves(
    history: list[dict[str, float | int]], output_path: str | Path
) -> None:
    """Plot loss and accuracy curves with a non-interactive backend."""
    output = Path(output_path)
    epochs = [int(row["epoch"]) for row in history]
    figure, (loss_axis, accuracy_axis) = plt.subplots(1, 2, figsize=(11, 4))
    loss_axis.plot(epochs, [row["train_loss"] for row in history], label="Train")
    loss_axis.plot(epochs, [row["val_loss"] for row in history], label="Validation")
    loss_axis.set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy")
    loss_axis.grid(alpha=0.25)
    loss_axis.legend()

    accuracy_axis.plot(epochs, [row["train_acc"] for row in history], label="Train")
    accuracy_axis.plot(epochs, [row["val_acc"] for row in history], label="Validation")
    accuracy_axis.set(
        title="Accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0.0, 1.05)
    )
    accuracy_axis.grid(alpha=0.25)
    accuracy_axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _epoch_batches(
    loader: Iterable[Any], max_batches: int | None
) -> Iterable[Any]:
    """Limit a loader without requiring a new sampler."""
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        yield batch


def run_training(
    config: dict[str, Any],
    *,
    max_train_batches: int | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Train a model, write artifacts, and return the run summary."""
    run_start = time.perf_counter()
    if max_train_batches is not None and max_train_batches < 1:
        raise ValueError("max_train_batches must be a positive integer or None.")

    resolved_config = copy.deepcopy(config)
    device = get_device(str(resolved_config.get("device", "auto")))
    # Persist the concrete device so data loading and checkpoint metadata agree.
    resolved_config["device"] = str(device)
    model_config = resolved_config.setdefault("model", {})
    model_name = str(model_config.get("name", "res_cnn"))
    model_config["name"] = model_name
    training_config = resolved_config["training"]
    seed = int(resolved_config.get("seed", 42))
    set_seed(seed)

    train_loader, val_loader, _, class_names = build_dataloaders(resolved_config)
    model = build_model(resolved_config, num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(
        label_smoothing=float(training_config.get("label_smoothing", 0.0))
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_config.get("lr", 1e-3)),
        weight_decay=float(training_config.get("weight_decay", 1e-4)),
    )
    epochs = int(training_config.get("epochs", 12))
    if epochs < 1:
        raise ValueError("training.epochs must be at least 1.")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )
    patience = int(training_config.get("early_stopping_patience", 5))
    if patience < 0:
        raise ValueError("training.early_stopping_patience cannot be negative.")
    mixup_alpha = float(training_config.get("mixup_alpha", 0.0))
    if mixup_alpha < 0.0:
        raise ValueError("training.mixup_alpha cannot be negative.")

    output_dir = Path(resolved_config.get("output_dir", "outputs"))
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / "best.pt"
    last_path = output_dir / "last.pt"
    history_path = output_dir / "history.csv"
    curves_path = output_dir / "training_curves.png"

    history: list[dict[str, float | int]] = []
    best_val_acc = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        learning_rate = float(optimizer.param_groups[0]["lr"])

        for inputs, targets in _epoch_batches(train_loader, max_train_batches):
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            if mixup_alpha > 0.0:
                lam = float(
                    torch.distributions.Beta(mixup_alpha, mixup_alpha)
                    .sample()
                    .item()
                )
                permutation = torch.randperm(targets.size(0), device=device)
                mixed_inputs = lam * inputs + (1.0 - lam) * inputs[permutation]
                mixed_targets = targets[permutation]
                logits = model(mixed_inputs)
                loss = lam * criterion(logits, targets) + (1.0 - lam) * criterion(
                    logits, mixed_targets
                )
            else:
                mixed_targets = targets
                logits = model(inputs)
                loss = criterion(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            predictions = logits.detach().argmax(dim=1)
            if mixup_alpha > 0.0:
                batch_correct = (
                    (predictions == targets).float().sum().item() * lam
                    + (predictions == mixed_targets).float().sum().item()
                    * (1.0 - lam)
                )
                correct += batch_correct
            else:
                correct += int((predictions == targets).sum().item())
            total += batch_size

        if total == 0:
            raise RuntimeError("Cannot train on an empty training loader.")
        train_loss = total_loss / total
        train_acc = correct / total
        val_loss, val_acc = _evaluate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed_sec = time.perf_counter() - epoch_start

        row: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": learning_rate,
            "elapsed_sec": elapsed_sec,
        }
        history.append(row)
        _write_history(history_path, history)

        improved = val_acc > best_val_acc
        if improved:
            best_val_acc = val_acc
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(
                best_path,
                model,
                class_names,
                resolved_config,
                epoch,
                val_acc,
                optimizer=optimizer,
            )
        else:
            epochs_without_improvement += 1
        save_checkpoint(
            last_path,
            model,
            class_names,
            resolved_config,
            epoch,
            val_acc,
            optimizer=optimizer,
        )

        if verbose:
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | "
                f"train loss {train_loss:.4f}, acc {train_acc:.2%} | "
                f"val loss {val_loss:.4f}, acc {val_acc:.2%} | "
                f"lr {learning_rate:.6g} | {elapsed_sec:.1f}s"
            )

        if patience and epochs_without_improvement >= patience:
            if verbose:
                print(
                    f"Early stopping after {patience} epoch(s) without validation improvement."
                )
            break

    plot_training_curves(history, curves_path)
    train_time_sec = time.perf_counter() - run_start
    efficiency = measure_model_efficiency(
        model,
        image_size=int(resolved_config["dataset"].get("image_size", 32)),
        device=device,
        in_channels=int(model_config.get("in_channels", 3)),
    )
    if verbose:
        print(
            f"Training finished. Best validation accuracy: {best_val_acc:.2%} "
            f"(epoch {best_epoch})."
        )
    summary: dict[str, Any] = {
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "output_dir": str(output_dir),
        "best_checkpoint": str(best_path),
        "model_name": model_name,
        **efficiency,
        "train_time_sec": train_time_sec,
    }
    with (output_dir / "train_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a residual CNN classifier.")
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    parser.add_argument("--epochs", type=int, help="Override training.epochs.")
    parser.add_argument(
        "--batch-size", type=int, help="Override dataset.batch_size."
    )
    parser.add_argument("--output-dir", help="Override the output directory.")
    parser.add_argument(
        "--device",
        choices=("auto", "mps", "cuda", "cpu"),
        help="Override device selection.",
    )
    parser.add_argument(
        "--model-name",
        help="Override model.name (simple_cnn, res_cnn, se_res_cnn, resnet18_small).",
    )
    parser.add_argument(
        "--max-train-batches",
        type=int,
        help="Limit training batches per epoch for quick smoke runs.",
    )
    return parser.parse_args()


def main() -> None:
    """Run training from command-line arguments."""
    args = _parse_args()
    config = load_config(args.config)
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        config["dataset"]["batch_size"] = args.batch_size
    if args.output_dir is not None:
        config["output_dir"] = args.output_dir
    if args.device is not None:
        config["device"] = args.device
    if args.model_name is not None:
        config.setdefault("model", {})["name"] = args.model_name
    run_training(config, max_train_batches=args.max_train_batches, verbose=True)


if __name__ == "__main__":
    main()
