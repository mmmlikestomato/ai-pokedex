"""Pruning, ONNX export/quantization, and deployment Pareto benchmarking."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import tempfile
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import external_data_helper, numpy_helper
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_dynamic,
    quantize_static,
)
from sklearn.metrics import f1_score
from torch import nn
from torch.nn.utils import prune
from torch.utils.data import DataLoader

from .dataset import build_dataloaders
from .model import build_model
from .utils import get_device, load_checkpoint, load_config, save_checkpoint


@dataclass
class _ModelBundle:
    """A loaded checkpoint and the model needed for evaluation or export."""

    checkpoint: dict[str, Any]
    config: dict[str, Any]
    class_names: list[str]
    model: nn.Module
    device: torch.device

    @property
    def model_name(self) -> str:
        return str(self.config.get("model", {}).get("name", "res_cnn"))


def _load_model_bundle(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "auto",
    config_path: str | Path | None = None,
) -> _ModelBundle:
    """Load a checkpoint, configuration, class names, and model."""
    resolved_device = (
        get_device("auto") if device == "auto" else torch.device(device)
    )
    checkpoint = load_checkpoint(checkpoint_path, resolved_device)
    config = (
        copy.deepcopy(checkpoint["config"])
        if config_path is None
        else load_config(config_path)
    )
    config.setdefault("model", {})
    config["model"].setdefault("name", "res_cnn")
    class_names = [str(name) for name in checkpoint["class_names"]]
    model = build_model(config, num_classes=len(class_names)).to(resolved_device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return _ModelBundle(
        checkpoint=checkpoint,
        config=config,
        class_names=class_names,
        model=model,
        device=resolved_device,
    )


def compute_model_sparsity(model: nn.Module) -> float:
    """Return the exact-zero fraction across Conv2d and Linear weight tensors."""
    total = 0
    zeros = 0
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            weight = module.weight.detach()
            total += weight.numel()
            zeros += int((weight == 0).sum().item())
    return float(zeros / total) if total else 0.0


def _limited_batches(
    loader: Iterable[Any], max_batches: int | None
) -> Iterable[Any]:
    """Yield a bounded prefix of a data loader."""
    for index, batch in enumerate(loader):
        if max_batches is not None and index >= max_batches:
            break
        yield batch


def _validate_accuracy(model: nn.Module, loader: DataLoader[Any], device: torch.device) -> float:
    """Return validation accuracy without retaining gradients."""
    model.eval()
    correct = 0
    total = 0
    with torch.inference_mode():
        for inputs, targets in loader:
            logits = model(inputs.to(device))
            correct += int((logits.argmax(dim=1).cpu() == targets).sum().item())
            total += targets.size(0)
    if total == 0:
        raise RuntimeError("Validation loader is empty.")
    return correct / total


def prune_and_finetune(
    checkpoint: str | Path,
    output_checkpoint: str | Path,
    *,
    prune_amount: float = 0.3,
    finetune_epochs: int = 2,
    finetune_lr: float = 1e-4,
    max_train_batches: int | None = None,
    device: str = "auto",
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Apply structured channel pruning and recover accuracy with masked fine-tuning."""
    if not 0.0 <= prune_amount < 1.0:
        raise ValueError("prune_amount must be in the range [0, 1).")
    if finetune_epochs < 0:
        raise ValueError("finetune_epochs cannot be negative.")
    if finetune_lr <= 0.0:
        raise ValueError("finetune_lr must be positive.")
    if max_train_batches is not None and max_train_batches < 1:
        raise ValueError("max_train_batches must be positive or None.")

    bundle = _load_model_bundle(
        checkpoint, device=device, config_path=config_path
    )
    bundle.config["device"] = str(bundle.device)
    train_loader, val_loader, _, class_names = build_dataloaders(bundle.config)
    model = bundle.model
    model.train()
    pruned_layers: list[nn.Conv2d] = []
    if prune_amount > 0.0:
        for module in model.modules():
            if isinstance(module, nn.Conv2d) and module.out_channels > 1:
                prune.ln_structured(
                    module,
                    name="weight",
                    amount=float(prune_amount),
                    n=2,
                    dim=0,
                )
                pruned_layers.append(module)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=finetune_lr)
    best_val_acc = -1.0
    for _epoch in range(finetune_epochs):
        model.train()
        for inputs, targets in _limited_batches(train_loader, max_train_batches):
            inputs = inputs.to(bundle.device)
            targets = targets.to(bundle.device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs), targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        val_acc = _validate_accuracy(model, val_loader, bundle.device)
        best_val_acc = max(best_val_acc, val_acc)

    if finetune_epochs == 0:
        best_val_acc = _validate_accuracy(model, val_loader, bundle.device)

    # Masks remain active for every optimizer step and are materialized only now.
    for module in pruned_layers:
        prune.remove(module, "weight")
    model.eval()
    sparsity = compute_model_sparsity(model)
    destination = Path(output_checkpoint)
    save_checkpoint(
        destination,
        model,
        class_names,
        bundle.config,
        epoch=finetune_epochs,
        val_acc=best_val_acc,
        optimizer=None,
    )
    return {
        "checkpoint": str(destination),
        "sparsity": sparsity,
        "best_val_acc": float(best_val_acc),
    }


def _onnx_io_names(opset: int) -> dict[str, Any]:
    """Return the common named input/output export options."""
    return {
        "opset_version": opset,
        "input_names": ["input"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    }


def _consolidate_onnx_file(onnx_path: Path) -> None:
    """Fold a small model's external tensors back into its single ONNX file."""
    external_path = Path(f"{onnx_path}.data")
    if not external_path.exists():
        return
    model_proto = onnx.load(str(onnx_path))
    external_data_helper.convert_model_from_external_data(model_proto)
    onnx.save_model(model_proto, str(onnx_path), save_as_external_data=False)
    external_path.unlink(missing_ok=True)


def _checkpoint_metadata(
    checkpoint_data: dict[str, Any],
    source_checkpoint: str | Path,
    *,
    model_format: str,
) -> dict[str, Any]:
    """Build self-contained deployment metadata from checkpoint contents."""
    config = checkpoint_data["config"]
    data_config = config["dataset"]
    model_config = config.get("model", {})
    return {
        "model_name": str(model_config.get("name", "res_cnn")),
        "format": model_format,
        "class_names": [str(name) for name in checkpoint_data["class_names"]],
        "image_size": int(data_config.get("image_size", 32)),
        "in_channels": int(model_config.get("in_channels", 3)),
        "mean": list(data_config.get("mean", [0.485, 0.456, 0.406])),
        "std": list(data_config.get("std", [0.229, 0.224, 0.225])),
        "val_acc": float(checkpoint_data.get("val_acc", 0.0)),
        "source_checkpoint": str(source_checkpoint),
    }


def export_to_onnx(
    checkpoint: str | Path,
    onnx_path: str | Path,
    *,
    opset: int = 17,
    device: str = "cpu",
) -> dict[str, Any]:
    """Export a checkpoint to single-file FP32 ONNX and verify ORT parity."""
    if opset < 7:
        raise ValueError("opset must be at least 7.")
    bundle = _load_model_bundle(checkpoint, device=device)
    if bundle.device.type != "cpu":
        bundle.device = torch.device("cpu")
        bundle.model.to(bundle.device).eval()
    destination = Path(onnx_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.unlink(missing_ok=True)
    Path(f"{destination}.data").unlink(missing_ok=True)
    data_config = bundle.config["dataset"]
    model_config = bundle.config.get("model", {})
    image_size = int(data_config.get("image_size", 32))
    in_channels = int(model_config.get("in_channels", 3))
    generator = torch.Generator().manual_seed(0)
    dummy_input = torch.randn(
        1, in_channels, image_size, image_size, generator=generator
    )
    common_options = _onnx_io_names(opset)
    export_attempts = [
        {"dynamo": False, "external_data": False, **common_options},
        {"dynamo": False, **common_options},
        common_options,
    ]
    last_error: TypeError | None = None
    for options in export_attempts:
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="You are using the legacy TorchScript-based ONNX export.*",
                    category=DeprecationWarning,
                )
                warnings.filterwarnings(
                    "ignore",
                    message="The feature will be removed.*",
                    category=DeprecationWarning,
                )
                torch.onnx.export(
                    bundle.model,
                    (dummy_input,),
                    str(destination),
                    **options,
                )
            last_error = None
            break
        except TypeError as exc:
            last_error = exc
            destination.unlink(missing_ok=True)
            Path(f"{destination}.data").unlink(missing_ok=True)
    if last_error is not None:
        raise last_error
    _consolidate_onnx_file(destination)
    onnx.checker.check_model(str(destination))

    session = ort.InferenceSession(
        str(destination), providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    with torch.inference_mode():
        expected = bundle.model(dummy_input).cpu().numpy()
    actual = session.run([output_name], {input_name: dummy_input.numpy()})[0]
    max_abs_diff = float(np.max(np.abs(expected - actual)))
    if not math.isfinite(max_abs_diff) or max_abs_diff >= 1e-3:
        raise RuntimeError(
            f"ONNX parity check failed: max absolute difference is {max_abs_diff}."
        )

    meta_path = Path(f"{destination}.meta.json")
    metadata = _checkpoint_metadata(
        bundle.checkpoint, checkpoint, model_format="onnx_fp32"
    )
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
    return {
        "onnx_path": str(destination),
        "meta_path": str(meta_path),
        "size_mb": destination.stat().st_size / (1024.0 * 1024.0),
        "max_abs_diff": max_abs_diff,
    }


class _LoaderCalibrationDataReader(CalibrationDataReader):
    """Adapt an existing normalized PyTorch data loader for QDQ calibration."""

    def __init__(self, calibration_loader: Iterable[Any], max_batches: int) -> None:
        self._batches = iter(calibration_loader)
        self._remaining = max_batches

    def get_next(self) -> dict[str, np.ndarray] | None:
        """Return the next batch in the ONNX model's input format."""
        if self._remaining <= 0:
            return None
        try:
            inputs, _targets = next(self._batches)
        except StopIteration:
            return None
        self._remaining -= 1
        return {
            "input": np.ascontiguousarray(
                inputs.detach().cpu().numpy(), dtype=np.float32
            )
        }


def quantize_onnx_model(
    fp32_onnx_path: str | Path,
    int8_onnx_path: str | Path,
    calibration_loader: Iterable[Any],
    *,
    calibration_batches: int = 8,
) -> dict[str, Any]:
    """Create a static QDQ INT8 ONNX model with a dynamic-quantization fallback."""
    if calibration_batches < 1:
        raise ValueError("calibration_batches must be positive.")
    source = Path(fp32_onnx_path)
    destination = Path(int8_onnx_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.unlink(missing_ok=True)
    Path(f"{destination}.data").unlink(missing_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.stem}_preprocessed_",
        suffix=".onnx",
        dir=destination.parent,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    temporary_path.unlink(missing_ok=True)
    quant_mode = "static_qdq"
    try:
        reader = _LoaderCalibrationDataReader(
            calibration_loader, calibration_batches
        )
        quant_pre_process(
            input_model=str(source),
            output_model_path=str(temporary_path),
        )
        quantize_static(
            str(temporary_path),
            str(destination),
            reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=False,
            use_external_data_format=False,
        )
    except Exception:
        quant_mode = "dynamic"
        destination.unlink(missing_ok=True)
        Path(f"{destination}.data").unlink(missing_ok=True)
        quantize_dynamic(
            str(source),
            str(destination),
            weight_type=QuantType.QUInt8,
            use_external_data_format=False,
        )
    finally:
        temporary_path.unlink(missing_ok=True)
        Path(f"{temporary_path}.data").unlink(missing_ok=True)

    source_meta_path = Path(f"{source}.meta.json")
    with source_meta_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    metadata["format"] = "onnx_int8"
    metadata["quant_mode"] = quant_mode
    meta_path = Path(f"{destination}.meta.json")
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
    return {
        "onnx_path": str(destination),
        "meta_path": str(meta_path),
        "size_mb": destination.stat().st_size / (1024.0 * 1024.0),
        "quant_mode": quant_mode,
    }


def evaluate_onnx_model(
    onnx_path: str | Path,
    test_loader: Iterable[Any],
    *,
    latency_runs: int = 30,
) -> dict[str, float]:
    """Evaluate ONNX accuracy, Macro-F1, batch-1 latency, and throughput."""
    if latency_runs < 1:
        raise ValueError("latency_runs must be positive.")
    session = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    input_info = session.get_inputs()[0]
    input_name = input_info.name
    output_name = session.get_outputs()[0].name
    logits_batches: list[np.ndarray] = []
    target_batches: list[np.ndarray] = []
    for inputs, targets in test_loader:
        batch = np.ascontiguousarray(
            inputs.detach().cpu().numpy(), dtype=np.float32
        )
        logits_batches.append(session.run([output_name], {input_name: batch})[0])
        target_batches.append(targets.detach().cpu().numpy().astype(np.int64))
    if not logits_batches:
        raise RuntimeError("ONNX evaluation received an empty test loader.")
    logits = np.concatenate(logits_batches, axis=0)
    targets_array = np.concatenate(target_batches, axis=0)
    predictions = np.argmax(logits, axis=1)
    top1 = float(np.mean(predictions == targets_array))
    topk = min(3, int(logits.shape[1]))
    top_indices = np.argpartition(logits, -topk, axis=1)[:, -topk:]
    top3 = float(np.mean(np.any(top_indices == targets_array[:, None], axis=1)))
    macro_f1 = float(
        f1_score(
            targets_array,
            predictions,
            labels=list(range(int(logits.shape[1]))),
            average="macro",
            zero_division=0,
        )
    )

    sample_shape = [
        dimension if isinstance(dimension, int) and dimension > 0 else 1
        for dimension in input_info.shape
    ]
    sample = np.random.default_rng(0).standard_normal(sample_shape).astype(np.float32)
    for _ in range(5):
        session.run([output_name], {input_name: sample})
    start = time.perf_counter()
    for _ in range(latency_runs):
        session.run([output_name], {input_name: sample})
    latency_ms = (time.perf_counter() - start) * 1000.0 / latency_runs
    return {
        "top1_accuracy": top1,
        "top3_accuracy": top3,
        "macro_f1": macro_f1,
        "latency_ms": float(latency_ms),
        "fps": float(1000.0 / latency_ms),
    }


class _LimitedLoader:
    """Reusable iterable that caps any data loader at a fixed batch count."""

    def __init__(self, loader: Iterable[Any], max_batches: int) -> None:
        self.loader = loader
        self.max_batches = max_batches

    def __iter__(self) -> Iterable[Any]:
        return _limited_batches(self.loader, self.max_batches)


def _pytorch_model_size_mb(model: nn.Module) -> float:
    """Return the tensor storage size of a model's parameters and buffers."""
    byte_count = sum(
        tensor.numel() * tensor.element_size()
        for tensor in model.state_dict().values()
    )
    return byte_count / (1024.0 * 1024.0)


def _evaluate_pytorch_model(
    model: nn.Module,
    test_loader: Iterable[Any],
    device: torch.device,
    *,
    image_size: int,
    in_channels: int,
    latency_runs: int = 30,
) -> dict[str, float]:
    """Evaluate a PyTorch model with the same metrics and timing policy as ONNX."""
    model.eval()
    logits_batches: list[torch.Tensor] = []
    target_batches: list[torch.Tensor] = []
    with torch.inference_mode():
        for inputs, targets in test_loader:
            logits_batches.append(model(inputs.to(device)).cpu())
            target_batches.append(targets.cpu())
    if not logits_batches:
        raise RuntimeError("PyTorch evaluation received an empty test loader.")
    logits_tensor = torch.cat(logits_batches)
    targets_tensor = torch.cat(target_batches)
    predictions = logits_tensor.argmax(dim=1)
    top1 = float((predictions == targets_tensor).float().mean().item())
    topk = min(3, logits_tensor.shape[1])
    top_indices = logits_tensor.topk(topk, dim=1).indices
    top3 = float(
        top_indices.eq(targets_tensor.unsqueeze(1)).any(dim=1).float().mean().item()
    )
    macro_f1 = float(
        f1_score(
            targets_tensor.numpy(),
            predictions.numpy(),
            labels=list(range(int(logits_tensor.shape[1]))),
            average="macro",
            zero_division=0,
        )
    )

    sample = torch.randn(1, in_channels, image_size, image_size, device=device)

    def synchronize() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

    with torch.inference_mode():
        for _ in range(5):
            model(sample)
        synchronize()
        start = time.perf_counter()
        for _ in range(latency_runs):
            model(sample)
        synchronize()
    latency_ms = (time.perf_counter() - start) * 1000.0 / latency_runs
    return {
        "top1_accuracy": top1,
        "top3_accuracy": top3,
        "macro_f1": macro_f1,
        "latency_ms": float(latency_ms),
        "fps": float(1000.0 / latency_ms),
    }


def _onnx_sparsity(onnx_path: str | Path) -> float:
    """Measure exact-zero fractions for Conv and Linear-like ONNX weights."""
    model_proto = onnx.load(str(onnx_path))
    initializers = {
        initializer.name: initializer for initializer in model_proto.graph.initializer
    }
    producers = {
        output: node
        for node in model_proto.graph.node
        for output in node.output
        if output
    }
    visited: set[str] = set()
    total = 0
    zeros = 0
    for node in model_proto.graph.node:
        if node.op_type not in {"Conv", "Gemm", "MatMul"} or len(node.input) < 2:
            continue
        weight_name = node.input[1]
        producer = producers.get(weight_name)
        if producer is not None and producer.op_type == "DequantizeLinear":
            weight_name = producer.input[0]
        if weight_name in visited or weight_name not in initializers:
            continue
        visited.add(weight_name)
        values = numpy_helper.to_array(initializers[weight_name])
        total += values.size
        zeros += int(np.count_nonzero(values == 0))
    return float(zeros / total) if total else 0.0


def _escape_markdown(value: Any) -> str:
    """Escape separators in a Markdown table cell."""
    return str(value).replace("|", "\\|")


def _markdown_table(variants: list[dict[str, Any]]) -> str:
    """Create the deployment comparison Markdown table."""
    lines = [
        "| Variant | Backend | Sparsity | Size (MB) | Top-1 | Top-3 | Macro-F1 | "
        "Latency (ms) | FPS | Speedup | Compression |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in variants:
        lines.append(
            "| "
            + " | ".join(
                [
                    _escape_markdown(variant["name"]),
                    _escape_markdown(variant["backend"]),
                    f"{variant['sparsity']:.2%}",
                    f"{variant['size_mb']:.3f}",
                    f"{variant['top1_accuracy']:.2%}",
                    f"{variant['top3_accuracy']:.2%}",
                    f"{variant['macro_f1']:.4f}",
                    f"{variant['latency_ms']:.3f}",
                    f"{variant['fps']:.1f}",
                    f"{variant['speedup']:.2f}x",
                    f"{variant['compression_ratio']:.2f}x",
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def _escape_latex(value: Any) -> str:
    """Escape model and backend labels for LaTeX."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(character, character) for character in str(value))


def _latex_table(variants: list[dict[str, Any]]) -> str:
    """Create a booktabs deployment comparison table."""
    lines = [
        r"\begin{table*}[htbp]",
        r"  \centering",
        r"  \caption{Deployment variant accuracy, efficiency, and model size.}",
        r"  \label{tab:deployment-comparison}",
        r"  \scriptsize",
        r"  \begin{tabular}{llrrrrrrrrr}",
        r"    \toprule",
        r"    Variant & Backend & Sparsity & Size & Top-1 & Top-3 & F1 & "
        r"Latency & FPS & Speedup & Comp. \\",
        r"    & & (\%) & (MB) & (\%) & (\%) & & (ms) & & (x) & (x) \\",
        r"    \midrule",
    ]
    for variant in variants:
        cells = [
            _escape_latex(variant["name"]),
            _escape_latex(variant["backend"]),
            f"{100.0 * float(variant['sparsity']):.2f}",
            f"{float(variant['size_mb']):.3f}",
            f"{100.0 * float(variant['top1_accuracy']):.2f}",
            f"{100.0 * float(variant['top3_accuracy']):.2f}",
            f"{float(variant['macro_f1']):.4f}",
            f"{float(variant['latency_ms']):.3f}",
            f"{float(variant['fps']):.1f}",
            f"{float(variant['speedup']):.2f}",
            f"{float(variant['compression_ratio']):.2f}",
        ]
        lines.append("    " + " & ".join(cells) + r" \\")
    lines.extend([r"    \bottomrule", r"  \end{tabular}", r"\end{table*}", ""])
    return "\n".join(lines)


def _save_pareto_plot(
    variants: list[dict[str, Any]], output_path: Path
) -> None:
    """Plot accuracy against latency and model size at 300 DPI."""
    figure, (latency_axis, size_axis) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for index, variant in enumerate(variants):
        color = plt.get_cmap("tab10")(index % 10)
        accuracy = 100.0 * float(variant["top1_accuracy"])
        latency_axis.scatter(
            float(variant["latency_ms"]), accuracy, s=70, color=color, zorder=3
        )
        latency_axis.annotate(
            str(variant["name"]),
            (float(variant["latency_ms"]), accuracy),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
            color=color,
        )
        size_axis.scatter(
            float(variant["size_mb"]), accuracy, s=70, color=color, zorder=3
        )
        size_axis.annotate(
            str(variant["name"]),
            (float(variant["size_mb"]), accuracy),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
            color=color,
        )
    latency_axis.set(
        title="Top-1 Accuracy vs. Latency",
        xlabel="Batch-1 latency (ms)",
        ylabel="Top-1 accuracy (%)",
    )
    size_axis.set(
        title="Top-1 Accuracy vs. Model Size",
        xlabel="Model size (MB)",
        ylabel="Top-1 accuracy (%)",
    )
    for axis in (latency_axis, size_axis):
        axis.grid(alpha=0.25, linestyle="--")
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Deployment accuracy–efficiency Pareto comparison", fontsize=15)
    figure.tight_layout()
    try:
        figure.savefig(output_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(figure)


def run_compression_pipeline(
    checkpoint: str | Path,
    output_dir: str | Path,
    *,
    prune_amount: float = 0.3,
    finetune_epochs: int = 2,
    finetune_lr: float = 1e-4,
    calibration_batches: int = 8,
    max_train_batches: int | None = None,
    max_eval_batches: int | None = None,
    device: str = "auto",
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build and benchmark PyTorch, pruned, ONNX FP32, and ONNX INT8 variants."""
    if max_eval_batches is not None and max_eval_batches < 1:
        raise ValueError("max_eval_batches must be positive or None.")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    original = _load_model_bundle(
        checkpoint, device=device, config_path=config_path
    )
    original.config["device"] = str(original.device)
    _, calibration_loader, test_loader, _ = build_dataloaders(original.config)
    evaluation_loader: Iterable[Any] = (
        test_loader
        if max_eval_batches is None
        else _LimitedLoader(test_loader, max_eval_batches)
    )
    data_config = original.config["dataset"]
    image_size = int(data_config.get("image_size", 32))
    in_channels = int(original.config.get("model", {}).get("in_channels", 3))

    original_metrics = _evaluate_pytorch_model(
        original.model,
        evaluation_loader,
        original.device,
        image_size=image_size,
        in_channels=in_channels,
    )
    original_sparsity = compute_model_sparsity(original.model)
    original_size = _pytorch_model_size_mb(original.model)

    pruned_path = destination / "model_pruned.pt"
    pruning_summary = prune_and_finetune(
        checkpoint,
        pruned_path,
        prune_amount=prune_amount,
        finetune_epochs=finetune_epochs,
        finetune_lr=finetune_lr,
        max_train_batches=max_train_batches,
        device=str(original.device),
        config_path=config_path,
    )

    fp32_path = destination / "model_fp32.onnx"
    export_summary = export_to_onnx(checkpoint, fp32_path, device="cpu")
    int8_path = destination / "model_int8.onnx"
    quantization_summary = quantize_onnx_model(
        fp32_path,
        int8_path,
        calibration_loader,
        calibration_batches=calibration_batches,
    )

    pruned = _load_model_bundle(
        pruned_path, device=original.device, config_path=config_path
    )
    pruned_metrics = _evaluate_pytorch_model(
        pruned.model,
        evaluation_loader,
        pruned.device,
        image_size=image_size,
        in_channels=in_channels,
    )
    pruned_size = _pytorch_model_size_mb(pruned.model)
    pruned_sparsity = compute_model_sparsity(pruned.model)
    fp32_metrics = evaluate_onnx_model(fp32_path, evaluation_loader)
    int8_metrics = evaluate_onnx_model(int8_path, evaluation_loader)

    variants: list[dict[str, Any]] = [
        {
            "name": "PyTorch FP32",
            "backend": "pytorch",
            "sparsity": original_sparsity,
            "size_mb": original_size,
            **original_metrics,
        },
        {
            "name": "PyTorch Pruned + FT",
            "backend": "pytorch",
            "sparsity": pruned_sparsity,
            "size_mb": pruned_size,
            **pruned_metrics,
        },
        {
            "name": "ONNX FP32",
            "backend": "onnxruntime",
            "sparsity": _onnx_sparsity(fp32_path),
            "size_mb": float(export_summary["size_mb"]),
            **fp32_metrics,
        },
        {
            "name": "ONNX INT8",
            "backend": "onnxruntime",
            "sparsity": _onnx_sparsity(int8_path),
            "size_mb": float(quantization_summary["size_mb"]),
            **int8_metrics,
        },
    ]
    baseline_latency = float(variants[0]["latency_ms"])
    baseline_size = float(variants[0]["size_mb"])
    for variant in variants:
        variant["speedup"] = baseline_latency / float(variant["latency_ms"])
        variant["compression_ratio"] = baseline_size / float(variant["size_mb"])

    summary_path = destination / "compression_summary.json"
    markdown_path = destination / "compression_table.md"
    latex_path = destination / "compression_table.tex"
    plot_path = destination / "pareto_frontier.png"
    markdown_path.write_text(_markdown_table(variants), encoding="utf-8")
    latex_path.write_text(_latex_table(variants), encoding="utf-8")
    _save_pareto_plot(variants, plot_path)
    result: dict[str, Any] = {
        "checkpoint": str(checkpoint),
        "output_dir": str(destination),
        "variants": variants,
        "max_abs_diff": float(export_summary["max_abs_diff"]),
        "quant_mode": str(quantization_summary["quant_mode"]),
        "pruning": pruning_summary,
        "artifacts": {
            "summary": str(summary_path),
            "markdown_table": str(markdown_path),
            "latex_table": str(latex_path),
            "pareto_plot": str(plot_path),
            "pruned_checkpoint": str(pruned_path),
            "fp32_onnx": str(fp32_path),
            "fp32_metadata": str(export_summary["meta_path"]),
            "int8_onnx": str(int8_path),
            "int8_metadata": str(quantization_summary["meta_path"]),
        },
    }
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prune, export, quantize, and benchmark deployment variants."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config")
    parser.add_argument("--prune-amount", type=float, default=0.3)
    parser.add_argument("--finetune-epochs", type=int, default=2)
    parser.add_argument("--finetune-lr", type=float, default=1e-4)
    parser.add_argument("--calibration-batches", type=int, default=8)
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-eval-batches", type=int)
    parser.add_argument(
        "--device", choices=("auto", "mps", "cuda", "cpu"), default="auto"
    )
    return parser.parse_args()


def main() -> None:
    """Run the compression pipeline from command-line arguments."""
    args = _parse_args()
    result = run_compression_pipeline(
        args.checkpoint,
        args.output_dir,
        prune_amount=args.prune_amount,
        finetune_epochs=args.finetune_epochs,
        finetune_lr=args.finetune_lr,
        calibration_batches=args.calibration_batches,
        max_train_batches=args.max_train_batches,
        max_eval_batches=args.max_eval_batches,
        device=args.device,
        config_path=args.config,
    )
    print(f"Compression artifacts saved to: {result['output_dir']}")
    print(f"Summary: {result['artifacts']['summary']}")


if __name__ == "__main__":
    main()
