"""Grad-CAM, latent-space visualization, error analysis, and robustness evaluation."""

from __future__ import annotations

import argparse
import heapq
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as functional
from matplotlib import colormaps
from PIL import Image
from sklearn.manifold import TSNE
from torch import nn
from torch.utils.data import DataLoader
from torchvision.transforms import functional as vision_functional

from .dataset import build_dataloaders
from .model import build_model
from .utils import get_device, load_checkpoint, load_config


class GradCAM:
    """Reusable Grad-CAM implementation with removable full backward hooks."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None) -> None:
        self.model = model
        self.target_layer = (
            model.get_target_layer()  # type: ignore[attr-defined]
            if target_layer is None
            else target_layer
        )
        if not isinstance(self.target_layer, nn.Module):
            raise TypeError("target_layer must be an nn.Module.")
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handles = [
            self.target_layer.register_forward_hook(self._save_activations),
            self.target_layer.register_full_backward_hook(self._save_gradients),
        ]

    def _save_activations(
        self, module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> None:
        """Store the target layer's forward output for one backward pass."""
        del module, inputs
        if not isinstance(output, torch.Tensor):
            raise TypeError("Grad-CAM target layers must return a single tensor.")
        self.activations = output.detach()

    def _save_gradients(
        self,
        module: nn.Module,
        grad_input: tuple[torch.Tensor | None, ...],
        grad_output: tuple[torch.Tensor | None, ...],
    ) -> None:
        """Store gradients flowing backward through the target layer output."""
        del module, grad_input
        if grad_output[0] is None:
            raise RuntimeError("Grad-CAM did not receive a gradient for the target layer.")
        self.gradients = grad_output[0].detach()

    def generate(
        self, input_tensor: torch.Tensor, target_class: int | None = None
    ) -> tuple[np.ndarray, int, float]:
        """Return a normalized Grad-CAM heatmap, predicted class, and confidence."""
        if not isinstance(input_tensor, torch.Tensor):
            raise TypeError("input_tensor must be a torch.Tensor.")
        if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
            raise ValueError("Grad-CAM expects an input tensor with shape (1, C, H, W).")
        if torch.is_inference_mode_enabled():
            raise RuntimeError("Grad-CAM requires gradients; disable inference mode first.")

        parameter = next(self.model.parameters(), None)
        model_device = parameter.device if parameter is not None else input_tensor.device
        batch = input_tensor.detach().to(model_device).clone().requires_grad_(True)
        height, width = int(input_tensor.shape[-2]), int(input_tensor.shape[-1])
        was_training = self.model.training
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None
        try:
            logits = self.model(batch)
            if logits.ndim != 2 or logits.shape[0] != 1:
                raise RuntimeError("The classifier must return logits with shape (1, classes).")
            predicted_class = int(logits.argmax(dim=1).item())
            selected_class = predicted_class if target_class is None else int(target_class)
            if not 0 <= selected_class < logits.shape[1]:
                raise ValueError(f"target_class {selected_class} is outside the class range.")
            confidence = float(torch.softmax(logits, dim=1)[0, predicted_class].item())
            logits[0, selected_class].backward()
            if self.activations is None or self.gradients is None:
                raise RuntimeError("Grad-CAM hooks did not capture activations and gradients.")

            weights = self.gradients.mean(dim=(2, 3), keepdim=True)
            cam = functional.relu((weights * self.activations).sum(dim=1, keepdim=True))
            cam_min = cam.amin()
            cam_max = cam.amax()
            if float((cam_max - cam_min).item()) > 1e-12:
                cam = (cam - cam_min) / (cam_max - cam_min)
            else:
                cam = torch.zeros_like(cam)
            cam = functional.interpolate(
                cam, size=(height, width), mode="bilinear", align_corners=False
            )
            heatmap = (
                cam[0, 0].detach().cpu().numpy().clip(0.0, 1.0).astype(np.float32)
            )
            return heatmap, predicted_class, confidence
        finally:
            self.model.zero_grad(set_to_none=True)
            self.model.train(was_training)

    def close(self) -> None:
        """Remove all registered hooks; repeated calls are safe."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.activations = None
        self.gradients = None

    def __enter__(self) -> GradCAM:
        """Return this Grad-CAM instance as a context manager."""
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        """Always remove hooks when leaving a context."""
        del exc_type, exc_value, traceback
        self.close()


def overlay_gradcam(
    image_rgb: Image.Image, heatmap: np.ndarray, alpha: float = 0.45
) -> Image.Image:
    """Blend a Grad-CAM heatmap over an RGB image and return a new PIL image."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in the range [0, 1].")
    if heatmap.ndim != 2:
        raise ValueError("heatmap must be a two-dimensional array.")
    base_image = image_rgb.convert("RGB")
    clipped = np.clip(heatmap, 0.0, 1.0).astype(np.float32)
    heat_pixels = Image.fromarray(np.rint(clipped * 255.0).astype(np.uint8))
    if heat_pixels.size != base_image.size:
        heat_pixels = heat_pixels.resize(base_image.size, Image.Resampling.BILINEAR)
    normalized = np.asarray(heat_pixels, dtype=np.float32) / 255.0
    colored = np.asarray(colormaps["turbo"](normalized)[..., :3], dtype=np.float32)
    base = np.asarray(base_image, dtype=np.float32) / 255.0
    blended = np.clip((1.0 - alpha) * base + alpha * colored, 0.0, 1.0)
    return Image.fromarray(np.rint(blended * 255.0).astype(np.uint8))


@dataclass
class _InferenceContext:
    """Everything shared by checkpoint-based analyses."""

    device: torch.device
    config: dict[str, Any]
    class_names: list[str]
    model: nn.Module
    test_loader: DataLoader[Any]


@dataclass
class _SamplePrediction:
    """A compact prediction record retained for visualizations."""

    image: torch.Tensor
    target: int
    prediction: int
    confidence: float
    sample_index: int


def _load_context(
    checkpoint: str | Path,
    *,
    device: str = "auto",
    config_path: str | Path | None = None,
) -> _InferenceContext:
    """Load a checkpoint, model, and deterministic test loader."""
    resolved_device = get_device(device)
    checkpoint_data = load_checkpoint(checkpoint, resolved_device)
    if config_path is None:
        config = dict(checkpoint_data["config"])
    else:
        config = load_config(config_path)
    config["device"] = str(resolved_device)
    class_names = [str(name) for name in checkpoint_data["class_names"]]
    model = build_model(config, num_classes=len(class_names)).to(resolved_device)
    model.load_state_dict(checkpoint_data["model_state_dict"])
    model.eval()
    _, _, test_loader, loaded_names = build_dataloaders(config)
    if loaded_names != class_names:
        raise ValueError(
            "Evaluation classes do not match checkpoint classes: "
            f"{loaded_names} != {class_names}."
        )
    return _InferenceContext(
        device=resolved_device,
        config=config,
        class_names=class_names,
        model=model,
        test_loader=test_loader,
    )


def _channel_tensor(values: Any, reference: torch.Tensor) -> torch.Tensor:
    """Reshape normalization values for broadcasting over CHW or BCHW tensors."""
    channels = torch.as_tensor(
        values, dtype=reference.dtype, device=reference.device
    )
    if reference.ndim == 4:
        return channels.view(1, -1, 1, 1)
    if reference.ndim == 3:
        return channels.view(-1, 1, 1)
    raise ValueError("Normalization expects a CHW or BCHW tensor.")


def _unnormalize(
    inputs: torch.Tensor, mean: Any, std: Any
) -> torch.Tensor:
    """Transform normalized images back to approximate [0, 1] pixel space."""
    return inputs * _channel_tensor(std, inputs) + _channel_tensor(mean, inputs)


def _normalize(pixels: torch.Tensor, mean: Any, std: Any) -> torch.Tensor:
    """Apply the checkpoint's channel normalization to pixel-space tensors."""
    return (pixels - _channel_tensor(mean, pixels)) / _channel_tensor(std, pixels)


def _tensor_to_rgb_image(
    tensor: torch.Tensor, mean: Any, std: Any
) -> Image.Image:
    """Convert one normalized CHW tensor into a display-ready RGB image."""
    pixels = _unnormalize(tensor.detach().cpu(), mean, std).clamp(0.0, 1.0)
    array = np.rint(pixels.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(array)


def _collect_representative_samples(
    context: _InferenceContext, num_samples: int
) -> list[_SamplePrediction]:
    """Collect up to num_samples of each outcome, then interleave both groups."""
    correct: list[_SamplePrediction] = []
    incorrect: list[_SamplePrediction] = []
    sample_index = 0
    context.model.eval()
    with torch.inference_mode():
        for inputs, targets in context.test_loader:
            logits = context.model(inputs.to(context.device)).cpu()
            probabilities = torch.softmax(logits, dim=1)
            predictions = probabilities.argmax(dim=1)
            for offset in range(targets.size(0)):
                target = int(targets[offset].item())
                prediction = int(predictions[offset].item())
                record = _SamplePrediction(
                    image=inputs[offset].detach().cpu().clone(),
                    target=target,
                    prediction=prediction,
                    confidence=float(probabilities[offset, prediction].item()),
                    sample_index=sample_index,
                )
                bucket = correct if target == prediction else incorrect
                if len(bucket) < num_samples:
                    bucket.append(record)
                sample_index += 1
            if len(correct) >= num_samples and len(incorrect) >= num_samples:
                break

    selected: list[_SamplePrediction] = []
    pools = [correct, incorrect]
    positions = [0, 0]
    while len(selected) < num_samples and any(
        positions[index] < len(pool) for index, pool in enumerate(pools)
    ):
        for index, pool in enumerate(pools):
            if positions[index] < len(pool) and len(selected) < num_samples:
                selected.append(pool[positions[index]])
                positions[index] += 1
    return selected


def _save_figure(figure: plt.Figure, output_path: Path) -> None:
    """Save a figure at publication resolution and release its resources."""
    try:
        figure.savefig(output_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(figure)


def generate_gradcam_grid(
    checkpoint: str | Path,
    output_path: str | Path,
    *,
    num_samples: int = 8,
    device: str = "auto",
    config_path: str | Path | None = None,
) -> Path:
    """Save a grid of original images paired with Grad-CAM overlays."""
    if num_samples < 1:
        raise ValueError("num_samples must be positive.")
    context = _load_context(checkpoint, device=device, config_path=config_path)
    samples = _collect_representative_samples(context, num_samples)
    if not samples:
        raise RuntimeError("No test samples were available for Grad-CAM.")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    data_config = context.config["dataset"]
    mean = data_config.get("mean", (0.485, 0.456, 0.406))
    std = data_config.get("std", (0.229, 0.224, 0.225))
    rows = math.ceil(len(samples) / 2)
    figure, raw_axes = plt.subplots(rows, 4, figsize=(11.0, max(2.8, rows * 2.65)))
    axes = np.asarray(raw_axes).reshape(rows, 4)
    grad_cam = GradCAM(context.model)
    try:
        for index, sample in enumerate(samples):
            row, pair = divmod(index, 2)
            original_axis = axes[row, pair * 2]
            overlay_axis = axes[row, pair * 2 + 1]
            image = _tensor_to_rgb_image(sample.image, mean, std)
            heatmap, _, _ = grad_cam.generate(
                sample.image.unsqueeze(0).to(context.device)
            )
            overlay = overlay_gradcam(image, heatmap)
            original_axis.imshow(image)
            overlay_axis.imshow(overlay)
            title = (
                f"{context.class_names[sample.target]} / "
                f"{context.class_names[sample.prediction]} "
                f"({sample.confidence:.1%})"
            )
            original_axis.set_title(f"Original\n{title}", fontsize=9)
            overlay_axis.set_title("Grad-CAM", fontsize=9)
            original_axis.axis("off")
            overlay_axis.axis("off")
        for axis in axes.flat[len(samples) * 2 :]:
            axis.axis("off")
        figure.suptitle("Grad-CAM explanations: True / Predicted (Confidence)", fontsize=15)
        figure.tight_layout()
        _save_figure(figure, output)
    finally:
        grad_cam.close()
    return output


def generate_tsne_plot(
    checkpoint: str | Path,
    output_path: str | Path,
    *,
    max_samples: int = 1000,
    device: str = "auto",
    config_path: str | Path | None = None,
) -> Path:
    """Project up to max_samples penultimate features into a labeled t-SNE plot."""
    if max_samples < 1:
        raise ValueError("max_samples must be positive.")
    context = _load_context(checkpoint, device=device, config_path=config_path)
    feature_batches: list[torch.Tensor] = []
    target_batches: list[torch.Tensor] = []
    collected = 0
    context.model.eval()
    with torch.inference_mode():
        for inputs, targets in context.test_loader:
            remaining = max_samples - collected
            if remaining <= 0:
                break
            inputs = inputs[:remaining]
            targets = targets[:remaining]
            features = context.model.extract_features(inputs.to(context.device))
            feature_batches.append(features.cpu())
            target_batches.append(targets.cpu())
            collected += targets.size(0)
    if not feature_batches:
        raise RuntimeError("No test samples were available for t-SNE.")
    features_tensor = torch.cat(feature_batches).numpy()
    targets_tensor = torch.cat(target_batches).numpy()
    sample_count = features_tensor.shape[0]
    if sample_count >= 3:
        perplexity = max(2.0, min(30.0, (sample_count - 1) / 3.0))
        # Bound joblib for one small visualization and avoid platform core-count probes.
        use_temporary_cpu_limit = "LOKY_MAX_CPU_COUNT" not in os.environ
        if use_temporary_cpu_limit:
            os.environ["LOKY_MAX_CPU_COUNT"] = "1"
        try:
            coordinates = TSNE(
                n_components=2,
                perplexity=perplexity,
                init="pca",
                learning_rate="auto",
                random_state=42,
            ).fit_transform(features_tensor)
        finally:
            if use_temporary_cpu_limit:
                os.environ.pop("LOKY_MAX_CPU_COUNT", None)
    else:
        coordinates = np.arange(sample_count * 2, dtype=np.float32).reshape(-1, 2)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(9, 7))
    color_map = plt.get_cmap("tab10")
    for class_index, class_name in enumerate(context.class_names):
        mask = targets_tensor == class_index
        axis.scatter(
            coordinates[mask, 0],
            coordinates[mask, 1],
            s=24,
            alpha=0.75,
            color=color_map(class_index % 10),
            label=class_name,
        )
    axis.set(
        title=f"t-SNE of penultimate features (n={sample_count})",
        xlabel="t-SNE dimension 1",
        ylabel="t-SNE dimension 2",
    )
    axis.grid(alpha=0.2, linestyle="--")
    axis.legend(title="Class", frameon=True)
    figure.tight_layout()
    _save_figure(figure, output)
    return output


def generate_misclassified_gallery(
    checkpoint: str | Path,
    output_dir: str | Path,
    *,
    max_samples: int = 12,
    device: str = "auto",
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Save the highest-confidence classification errors and a JSON summary."""
    if max_samples < 1:
        raise ValueError("max_samples must be positive.")
    context = _load_context(checkpoint, device=device, config_path=config_path)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    mean = context.config["dataset"].get("mean", (0.485, 0.456, 0.406))
    std = context.config["dataset"].get("std", (0.229, 0.224, 0.225))
    error_heap: list[tuple[float, int, _SamplePrediction]] = []
    total_samples = 0
    total_errors = 0
    context.model.eval()
    with torch.inference_mode():
        for inputs, targets in context.test_loader:
            logits = context.model(inputs.to(context.device)).cpu()
            probabilities = torch.softmax(logits, dim=1)
            predictions = probabilities.argmax(dim=1)
            for offset in range(targets.size(0)):
                target = int(targets[offset].item())
                prediction = int(predictions[offset].item())
                if target != prediction:
                    total_errors += 1
                    confidence = float(probabilities[offset, prediction].item())
                    sample = _SamplePrediction(
                        image=inputs[offset].detach().cpu().clone(),
                        target=target,
                        prediction=prediction,
                        confidence=confidence,
                        sample_index=total_samples,
                    )
                    if len(error_heap) < max_samples:
                        heapq.heappush(
                            error_heap, (confidence, sample.sample_index, sample)
                        )
                    elif confidence > error_heap[0][0]:
                        heapq.heapreplace(
                            error_heap, (confidence, sample.sample_index, sample)
                        )
                total_samples += 1
    top_errors = [entry[2] for entry in sorted(error_heap, reverse=True)]

    summary: dict[str, Any] = {
        "total_samples": total_samples,
        "total_errors": total_errors,
        "error_rate": total_errors / total_samples if total_samples else 0.0,
        "top_errors": [
            {
                "sample_index": sample.sample_index,
                "true_class": context.class_names[sample.target],
                "predicted_class": context.class_names[sample.prediction],
                "confidence": sample.confidence,
            }
            for sample in top_errors
        ],
    }
    with (destination / "misclassified_samples.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    figure, raw_axes = plt.subplots(1, 1) if not top_errors else plt.subplots(
        math.ceil(len(top_errors) / 4), min(4, len(top_errors)),
        figsize=(11.0, max(2.7, math.ceil(len(top_errors) / 4) * 2.8)),
    )
    axes = np.asarray(raw_axes).reshape(-1)
    if not top_errors:
        axes[0].axis("off")
        axes[0].text(
            0.5,
            0.5,
            f"0 misclassified test samples ({0.0:.1%} error rate)",
            ha="center",
            va="center",
            fontsize=16,
        )
    else:
        for axis, sample in zip(axes, top_errors, strict=False):
            image = _tensor_to_rgb_image(sample.image, mean, std)
            axis.imshow(image)
            axis.set_title(
                f"{context.class_names[sample.target]} → "
                f"{context.class_names[sample.prediction]} "
                f"({sample.confidence:.1%})",
                fontsize=9,
            )
            axis.axis("off")
        for axis in axes[len(top_errors) :]:
            axis.axis("off")
    figure.suptitle(
        f"Highest-confidence misclassifications ({total_errors}/{total_samples} errors)",
        fontsize=15,
    )
    figure.tight_layout()
    _save_figure(figure, destination / "misclassified_gallery.png")
    return summary


def _limited_batches(
    loader: Iterable[Any], max_batches: int | None
) -> Iterable[Any]:
    """Yield at most max_batches from a dataloader."""
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        yield batch


def _accuracy_at_level(
    context: _InferenceContext,
    suite: str,
    level: float,
    *,
    mean: Any,
    std: Any,
    max_batches: int | None,
) -> float:
    """Evaluate one perturbation level in clamped pixel space."""
    correct = 0
    total = 0
    context.model.eval()
    with torch.inference_mode():
        for inputs, targets in _limited_batches(context.test_loader, max_batches):
            inputs = inputs.to(context.device)
            targets = targets.to(context.device)
            pixels = _unnormalize(inputs, mean, std).clamp(0.0, 1.0)
            if suite == "gaussian_noise":
                if level > 0.0:
                    perturbed = (pixels + torch.randn_like(pixels) * level).clamp(
                        0.0, 1.0
                    )
                else:
                    perturbed = pixels
            elif suite == "gaussian_blur":
                if level > 0.0:
                    perturbed = vision_functional.gaussian_blur(
                        pixels, kernel_size=5, sigma=level
                    ).clamp(0.0, 1.0)
                else:
                    perturbed = pixels
            elif suite == "brightness":
                perturbed = (pixels * level).clamp(0.0, 1.0)
            else:
                raise ValueError(f"Unknown robustness suite: {suite!r}.")
            logits = context.model(_normalize(perturbed, mean, std))
            correct += int((logits.argmax(dim=1) == targets).sum().item())
            total += targets.size(0)
    if total == 0:
        raise RuntimeError("Robustness evaluation received an empty test loader.")
    return correct / total


def evaluate_robustness(
    checkpoint: str | Path,
    output_dir: str | Path,
    *,
    device: str = "auto",
    config_path: str | Path | None = None,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Measure accuracy under noise, blur, and brightness perturbations."""
    if max_batches is not None and max_batches < 1:
        raise ValueError("max_batches must be positive or None.")
    context = _load_context(checkpoint, device=device, config_path=config_path)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    data_config = context.config["dataset"]
    mean = data_config.get("mean", (0.485, 0.456, 0.406))
    std = data_config.get("std", (0.229, 0.224, 0.225))
    levels_by_suite = {
        "gaussian_noise": [0.0, 0.05, 0.10, 0.15, 0.20],
        "gaussian_blur": [0.0, 0.5, 1.0, 1.5, 2.0],
        "brightness": [0.4, 0.7, 1.0, 1.3, 1.6],
    }
    results: dict[str, Any] = {}
    for suite, levels in levels_by_suite.items():
        accuracies = [
            _accuracy_at_level(
                context,
                suite,
                level,
                mean=mean,
                std=std,
                max_batches=max_batches,
            )
            for level in levels
        ]
        results[suite] = {"levels": levels, "accuracy": accuracies}

    with (destination / "robustness.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    titles_and_labels = {
        "gaussian_noise": ("Gaussian noise", "Noise standard deviation"),
        "gaussian_blur": ("Gaussian blur", "Blur sigma"),
        "brightness": ("Brightness shift", "Brightness factor"),
    }
    for axis, (suite, result) in zip(axes, results.items(), strict=True):
        title, x_label = titles_and_labels[suite]
        axis.plot(
            result["levels"],
            [100.0 * value for value in result["accuracy"]],
            marker="o",
            linewidth=2.0,
        )
        axis.set(
            title=title,
            xlabel=x_label,
            ylabel="Top-1 accuracy (%)",
            ylim=(0.0, 105.0),
        )
        axis.grid(alpha=0.25, linestyle="--")
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Model robustness under test-time perturbations", fontsize=15)
    figure.tight_layout()
    _save_figure(figure, destination / "robustness_curve.png")
    return results


def run_explainability_suite(
    checkpoint: str | Path,
    output_dir: str | Path,
    *,
    num_gradcam: int = 8,
    max_tsne_samples: int = 1000,
    max_errors: int = 12,
    max_robustness_batches: int | None = None,
    device: str = "auto",
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run Grad-CAM, t-SNE, error analysis, and robustness evaluation together."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    gradcam_path = generate_gradcam_grid(
        checkpoint,
        destination / "gradcam_grid.png",
        num_samples=num_gradcam,
        device=device,
        config_path=config_path,
    )
    tsne_path = generate_tsne_plot(
        checkpoint,
        destination / "tsne_features.png",
        max_samples=max_tsne_samples,
        device=device,
        config_path=config_path,
    )
    misclassification = generate_misclassified_gallery(
        checkpoint,
        destination,
        max_samples=max_errors,
        device=device,
        config_path=config_path,
    )
    robustness = evaluate_robustness(
        checkpoint,
        destination,
        device=device,
        config_path=config_path,
        max_batches=max_robustness_batches,
    )
    return {
        "artifacts": {
            "gradcam_grid": str(gradcam_path),
            "tsne_plot": str(tsne_path),
            "misclassified_gallery": str(destination / "misclassified_gallery.png"),
            "misclassified_samples": str(destination / "misclassified_samples.json"),
            "robustness_summary": str(destination / "robustness.json"),
            "robustness_curve": str(destination / "robustness_curve.png"),
        },
        "metrics": {
            "misclassification": {
                "total_samples": misclassification["total_samples"],
                "total_errors": misclassification["total_errors"],
                "error_rate": misclassification["error_rate"],
            },
            "robustness": robustness,
        },
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run thesis explainability analyses.")
    parser.add_argument("--checkpoint", required=True, help="Path to best.pt or last.pt.")
    parser.add_argument("--output-dir", required=True, help="Artifact output directory.")
    parser.add_argument("--config", help="Optional config override for evaluation data.")
    parser.add_argument(
        "--device", choices=("auto", "mps", "cuda", "cpu"), default="auto"
    )
    parser.add_argument("--num-gradcam", type=int, default=8)
    parser.add_argument("--max-tsne-samples", type=int, default=1000)
    parser.add_argument("--max-errors", type=int, default=12)
    parser.add_argument("--max-robustness-batches", type=int)
    return parser.parse_args()


def main() -> None:
    """Run the complete explainability suite from command-line arguments."""
    args = _parse_args()
    result = run_explainability_suite(
        args.checkpoint,
        args.output_dir,
        num_gradcam=args.num_gradcam,
        max_tsne_samples=args.max_tsne_samples,
        max_errors=args.max_errors,
        max_robustness_batches=args.max_robustness_batches,
        device=args.device,
        config_path=args.config,
    )
    print(f"Explainability artifacts saved to: {args.output_dir}")
    print(f"Grad-CAM grid: {result['artifacts']['gradcam_grid']}")
    print(f"t-SNE plot: {result['artifacts']['tsne_plot']}")


if __name__ == "__main__":
    main()
