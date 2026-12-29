"""Offline interactive web demo for trained image-classification checkpoints."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib import parse

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from .dataset import build_transforms
from .explain import GradCAM, overlay_gradcam
from .model import build_model
from .utils import get_device, load_checkpoint


def _png_data_uri(image: Image.Image) -> str:
    """Encode a PIL image as a browser-ready PNG data URI."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


class ModelNotFoundError(KeyError):
    """Raised when a requested model ID is not registered."""


class ModelService:
    """Discover PyTorch/ONNX artifacts and cache backend-specific state."""

    def __init__(
        self,
        outputs_dir: str | Path = "outputs",
        checkpoint_paths: list[str | Path] | None = None,
        default_checkpoint: str | Path | None = None,
        device: str = "auto",
    ) -> None:
        self.outputs_dir = Path(outputs_dir)
        self.device = get_device(device)
        self._lock = threading.RLock()
        self._models: dict[str, dict[str, Any]] = {}
        self._cache: dict[str, tuple[Any, ...]] = {}

        explicit_paths = [Path(path) for path in (checkpoint_paths or [])]
        if default_checkpoint is not None:
            explicit_paths.insert(0, Path(default_checkpoint))
        for path in explicit_paths:
            if not path.is_file():
                raise FileNotFoundError(f"Model artifact not found: {path}")

        pytorch_discovered: list[Path] = []
        onnx_discovered: list[Path] = []
        if self.outputs_dir.is_dir():
            pytorch_discovered.extend(self.outputs_dir.rglob("best.pt"))
            pytorch_discovered.extend(self.outputs_dir.rglob("model_pruned.pt"))
            onnx_discovered.extend(
                path
                for path in self.outputs_dir.rglob("*.onnx")
                if Path(f"{path}.meta.json").is_file()
            )

        pytorch_paths = self._unique_paths(
            [*explicit_paths, *sorted(pytorch_discovered)]
        )
        onnx_paths = self._unique_paths(
            [*explicit_paths, *sorted(onnx_discovered)]
        )
        pytorch_paths = [path for path in pytorch_paths if path.suffix.lower() == ".pt"]
        onnx_paths = [path for path in onnx_paths if path.suffix.lower() == ".onnx"]

        for index, path in enumerate(pytorch_paths, start=1):
            self._register_pytorch(f"pytorch-{index:04d}", path)
        for index, path in enumerate(onnx_paths, start=1):
            self._register_onnx(f"onnx-{index:04d}", path)

        self._default_model_id: str | None = None
        if default_checkpoint is not None:
            resolved_default = Path(default_checkpoint).resolve()
            self._default_model_id = next(
                model_id
                for model_id, entry in self._models.items()
                if Path(entry["path"]).resolve() == resolved_default
            )
        elif self._models:
            self._default_model_id = max(
                self._models,
                key=lambda model_id: self._models[model_id]["val_acc"],
            )

    @staticmethod
    def _unique_paths(paths: list[Path]) -> list[Path]:
        """Deduplicate paths while preserving explicit-first discovery order."""
        unique: list[Path] = []
        seen: set[Path] = set()
        for path in paths:
            resolved = path.resolve()
            if resolved not in seen:
                unique.append(resolved)
                seen.add(resolved)
        return unique

    def _register_pytorch(self, model_id: str, path: Path) -> None:
        """Read checkpoint metadata and register one PyTorch backend entry."""
        checkpoint = load_checkpoint(path, torch.device("cpu"))
        config = dict(checkpoint["config"])
        model_name = str(config.get("model", {}).get("name", "res_cnn"))
        class_names = [str(name) for name in checkpoint["class_names"]]
        self._models[model_id] = {
            "id": model_id,
            "label": f"{path.parent.name} · {model_name} · PyTorch",
            "path": str(path),
            "model_name": model_name,
            "backend": "pytorch",
            "format": "pytorch_fp32",
            "supports_gradcam": True,
            "val_acc": float(checkpoint.get("val_acc", 0.0)),
            "num_classes": len(class_names),
            "config": config,
            "class_names": class_names,
        }

    def _register_onnx(self, model_id: str, path: Path) -> None:
        """Read sidecar metadata and register one ONNX Runtime CPU entry."""
        meta_path = Path(f"{path}.meta.json")
        if not meta_path.is_file():
            raise FileNotFoundError(f"ONNX metadata sidecar not found: {meta_path}")
        with meta_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        class_names = [str(name) for name in metadata.get("class_names", [])]
        model_name = str(metadata.get("model_name", path.stem))
        model_format = str(metadata.get("format", "onnx_fp32"))
        self._models[model_id] = {
            "id": model_id,
            "label": f"{path.parent.name} · {model_name} · {model_format.upper()}",
            "path": str(path),
            "model_name": model_name,
            "backend": "onnxruntime",
            "format": model_format,
            "supports_gradcam": False,
            "val_acc": float(metadata.get("val_acc", 0.0)),
            "num_classes": len(class_names),
            "metadata": metadata,
            "class_names": class_names,
        }

    def list_models(self) -> list[dict[str, Any]]:
        """Return JSON-safe backend and deployment metadata for all models."""
        keys = (
            "id",
            "label",
            "path",
            "model_name",
            "backend",
            "format",
            "supports_gradcam",
            "val_acc",
            "num_classes",
        )
        return [
            {key: self._models[model_id][key] for key in keys}
            for model_id in self._models
        ]

    def _loaded_pytorch_model(
        self, model_id: str
    ) -> tuple[torch.nn.Module, list[str], dict[str, Any], Any]:
        """Load and cache a PyTorch model tuple for one checkpoint."""
        if model_id in self._cache:
            return self._cache[model_id]
        entry = self._models[model_id]
        checkpoint = load_checkpoint(entry["path"], self.device)
        class_names = list(entry["class_names"])
        config = dict(entry["config"])
        model = build_model(config, num_classes=len(class_names)).to(self.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        data_config = config["dataset"]
        transform = build_transforms(
            int(data_config.get("image_size", 32)),
            data_config.get("mean", (0.485, 0.456, 0.406)),
            data_config.get("std", (0.229, 0.224, 0.225)),
            is_train=False,
            augmentation=str(data_config.get("augmentation", "basic")),
        )
        loaded = (model, class_names, config, transform)
        self._cache[model_id] = loaded
        return loaded

    def _loaded_onnx_model(
        self, model_id: str
    ) -> tuple[ort.InferenceSession, dict[str, Any], Any]:
        """Load and cache an ONNX Runtime CPU session, metadata, and transform."""
        if model_id in self._cache:
            return self._cache[model_id]
        entry = self._models[model_id]
        metadata = dict(entry["metadata"])
        session = ort.InferenceSession(
            entry["path"], providers=["CPUExecutionProvider"]
        )
        transform = build_transforms(
            int(metadata.get("image_size", 32)),
            metadata.get("mean", (0.485, 0.456, 0.406)),
            metadata.get("std", (0.229, 0.224, 0.225)),
            is_train=False,
            augmentation="basic",
        )
        loaded = (session, metadata, transform)
        self._cache[model_id] = loaded
        return loaded

    @staticmethod
    def _top_predictions(
        probabilities: np.ndarray, class_names: list[str], topk: int
    ) -> list[dict[str, Any]]:
        """Return descending class probabilities as JSON-safe records."""
        effective_topk = min(topk, len(class_names))
        indices = np.argsort(-probabilities)[:effective_topk]
        return [
            {
                "class_name": class_names[int(index)],
                "probability": float(probabilities[int(index)]),
            }
            for index in indices
        ]

    def predict_with_gradcam(
        self,
        image_bytes: bytes,
        model_id: str | None = None,
        topk: int = 5,
        include_gradcam: bool = True,
    ) -> dict[str, Any]:
        """Predict with the selected backend and optionally generate Grad-CAM."""
        if topk < 1:
            raise ValueError("topk must be positive.")
        if not isinstance(include_gradcam, bool):
            raise ValueError("include_gradcam must be a boolean.")
        selected_id = model_id or self._default_model_id
        if selected_id is None:
            raise ModelNotFoundError("No models are registered.")
        if selected_id not in self._models:
            raise ModelNotFoundError(f"Unknown model_id: {selected_id}")
        start = time.perf_counter()
        try:
            with Image.open(io.BytesIO(image_bytes)) as source:
                original_image = source.convert("RGB")
        except (OSError, ValueError) as exc:
            raise ValueError("image_b64 does not contain a valid image.") from exc

        entry = self._models[selected_id]
        with self._lock:
            if entry["backend"] == "onnxruntime":
                session, metadata, transform = self._loaded_onnx_model(selected_id)
                input_array = np.ascontiguousarray(
                    transform(original_image).unsqueeze(0).numpy(),
                    dtype=np.float32,
                )
                logits = session.run(
                    ["logits"], {"input": input_array}
                )[0][0]
                shifted = logits - np.max(logits)
                exponentials = np.exp(shifted)
                probabilities = exponentials / np.sum(exponentials)
                predictions = self._top_predictions(
                    probabilities, entry["class_names"], topk
                )
                latency_ms = (time.perf_counter() - start) * 1000.0
                gradcam_b64: str | None = None
                device_name = "cpu (onnxruntime)"
                del metadata
            else:
                model, class_names, _config, transform = self._loaded_pytorch_model(
                    selected_id
                )
                input_tensor = transform(original_image).unsqueeze(0).to(self.device)
                with torch.inference_mode():
                    logits = model(input_tensor)
                    probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
                predictions = self._top_predictions(
                    probabilities, class_names, topk
                )
                gradcam_b64 = None
                if include_gradcam:
                    with GradCAM(model) as grad_cam:
                        heatmap, _, _ = grad_cam.generate(input_tensor)
                    overlay = overlay_gradcam(original_image, heatmap)
                    gradcam_b64 = _png_data_uri(overlay)
                latency_ms = (time.perf_counter() - start) * 1000.0
                device_name = str(self.device)

        return {
            "model_id": selected_id,
            "model_name": entry["model_name"],
            "backend": entry["backend"],
            "format": entry["format"],
            "supports_gradcam": bool(entry["supports_gradcam"]),
            "device": device_name,
            "latency_ms": float(latency_ms),
            "predictions": predictions,
            "original_image_b64": _png_data_uri(original_image),
            "gradcam_image_b64": gradcam_b64,
        }


_HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Thesis Vision Lab · Image Classification</title>
  <style>
    :root {
      color-scheme: light dark;
      --bg: #f4f7fb;
      --panel: rgba(255, 255, 255, 0.92);
      --panel-soft: #edf3fb;
      --text: #142033;
      --muted: #617087;
      --accent: #4263eb;
      --accent-2: #7048e8;
      --border: rgba(81, 107, 145, 0.2);
      --shadow: 0 18px 50px rgba(39, 58, 89, 0.12);
      --danger: #c92a2a;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #0b1020;
        --panel: rgba(20, 28, 49, 0.94);
        --panel-soft: #18233d;
        --text: #edf3ff;
        --muted: #9eacc4;
        --accent: #7c9cff;
        --accent-2: #b197fc;
        --border: rgba(145, 166, 205, 0.22);
        --shadow: 0 22px 60px rgba(0, 0, 0, 0.35);
        --danger: #ff8787;
      }
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      color: var(--text);
      background:
        radial-gradient(circle at 12% 8%, rgba(66, 99, 235, 0.18), transparent 31rem),
        radial-gradient(circle at 92% 90%, rgba(112, 72, 232, 0.16), transparent 30rem),
        var(--bg);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC",
        "Microsoft YaHei", sans-serif;
    }
    main { width: min(1160px, calc(100% - 32px)); margin: 0 auto; padding: 38px 0 60px; }
    header { display: flex; align-items: flex-end; justify-content: space-between; gap: 20px; margin-bottom: 24px; }
    h1 { margin: 0 0 8px; font-size: clamp(1.8rem, 4vw, 2.8rem); letter-spacing: -0.04em; }
    .subtitle { margin: 0; color: var(--muted); line-height: 1.6; }
    .status-dot { display: inline-block; width: 9px; height: 9px; margin-right: 7px; border-radius: 50%; background: #33c56b; box-shadow: 0 0 0 5px rgba(51, 197, 107, 0.14); }
    .layout { display: grid; grid-template-columns: minmax(280px, 0.86fr) minmax(360px, 1.35fr); gap: 22px; align-items: start; }
    .card { background: var(--panel); border: 1px solid var(--border); border-radius: 22px; box-shadow: var(--shadow); backdrop-filter: blur(12px); }
    .control-card { padding: 22px; }
    .result-card { padding: 22px; min-height: 520px; }
    label { display: block; margin: 0 0 8px; font-size: 0.84rem; font-weight: 700; color: var(--muted); }
    select, input[type="number"] {
      width: 100%; padding: 12px 13px; color: var(--text); background: var(--panel-soft);
      border: 1px solid var(--border); border-radius: 12px; font: inherit; outline: none;
    }
    select:focus, input:focus { border-color: var(--accent); box-shadow: 0 0 0 3px color-mix(in srgb, var(--accent) 18%, transparent); }
    .field-row { display: grid; grid-template-columns: 1fr 95px; gap: 12px; margin-bottom: 18px; }
    .drop-zone {
      display: grid; place-items: center; min-height: 220px; padding: 20px; text-align: center;
      border: 2px dashed color-mix(in srgb, var(--accent) 52%, var(--border)); border-radius: 18px;
      background: color-mix(in srgb, var(--panel-soft) 78%, transparent); cursor: pointer; transition: 160ms ease;
    }
    .drop-zone:hover, .drop-zone.dragging { transform: translateY(-2px); border-color: var(--accent); background: color-mix(in srgb, var(--accent) 10%, var(--panel-soft)); }
    .drop-icon { width: 52px; height: 52px; display: grid; place-items: center; margin: 0 auto 12px; border-radius: 16px; color: white; background: linear-gradient(135deg, var(--accent), var(--accent-2)); font-size: 1.55rem; }
    .drop-title { margin: 0 0 6px; font-weight: 750; }
    .drop-help { margin: 0; color: var(--muted); font-size: 0.84rem; line-height: 1.5; }
    [hidden] { display: none !important; }
    .mode-tabs { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 18px; padding: 5px; border-radius: 14px; background: var(--panel-soft); }
    .tab-button { padding: 10px 12px; color: var(--muted); background: transparent; box-shadow: none; }
    .tab-button.active { color: white; background: linear-gradient(135deg, var(--accent), var(--accent-2)); box-shadow: 0 7px 18px color-mix(in srgb, var(--accent) 24%, transparent); }
    .toggle-row { display: flex; align-items: flex-start; gap: 11px; margin: 0 0 18px; padding: 12px; border: 1px solid var(--border); border-radius: 13px; background: var(--panel-soft); }
    .toggle-row input { width: 19px; height: 19px; margin-top: 1px; accent-color: var(--accent); }
    .toggle-copy { flex: 1; }
    .toggle-copy label { display: inline; margin: 0; color: var(--text); cursor: pointer; }
    .toggle-note { margin: 3px 0 0; color: var(--muted); font-size: 0.76rem; line-height: 1.4; }
    .tab-panel { animation: panel-in 180ms ease; }
    @keyframes panel-in { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: none; } }
    #file-input { display: none; }
    .file-name { min-height: 20px; margin: 10px 0 14px; color: var(--muted); font-size: 0.82rem; overflow-wrap: anywhere; }
    button {
      width: 100%; padding: 13px 18px; border: 0; border-radius: 13px; color: white; cursor: pointer;
      background: linear-gradient(135deg, var(--accent), var(--accent-2)); font: inherit; font-weight: 750;
      box-shadow: 0 10px 24px color-mix(in srgb, var(--accent) 28%, transparent);
    }
    button:disabled { opacity: 0.48; cursor: not-allowed; box-shadow: none; }
    .error { min-height: 22px; margin-top: 12px; color: var(--danger); font-size: 0.86rem; }
    .video-shell { position: relative; overflow: hidden; aspect-ratio: 4 / 3; margin-bottom: 12px; border: 1px solid var(--border); border-radius: 16px; background: #080d18; }
    video { display: block; width: 100%; height: 100%; object-fit: cover; }
    .camera-controls { display: grid; grid-template-columns: 1fr 1fr; gap: 9px; }
    button.secondary { color: var(--text); background: var(--panel-soft); box-shadow: none; }
    .camera-status { min-height: 44px; margin-top: 11px; padding: 10px 12px; border: 1px solid var(--border); border-radius: 11px; color: var(--muted); background: var(--panel-soft); font-size: 0.8rem; line-height: 1.45; }
    .camera-status.error { color: var(--danger); border-color: color-mix(in srgb, var(--danger) 40%, var(--border)); }
    .result-head { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-bottom: 18px; }
    .badge { padding: 8px 13px; border-radius: 999px; color: white; background: linear-gradient(135deg, var(--accent), var(--accent-2)); font-weight: 800; }
    .meta { padding: 7px 10px; border-radius: 9px; color: var(--muted); background: var(--panel-soft); font-size: 0.82rem; }
    .images { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 20px; }
    .images.single { grid-template-columns: 1fr; }
    figure { margin: 0; padding: 12px; border: 1px solid var(--border); border-radius: 16px; background: var(--panel-soft); }
    figcaption { margin-bottom: 9px; color: var(--muted); font-size: 0.8rem; font-weight: 700; }
    figure img { display: block; width: 100%; aspect-ratio: 1; object-fit: contain; border-radius: 11px; background: #101522; image-rendering: pixelated; }
    h2 { margin: 0 0 12px; font-size: 1rem; }
    .prediction { display: grid; grid-template-columns: minmax(90px, 0.8fr) 1fr 58px; gap: 10px; align-items: center; margin: 10px 0; font-size: 0.9rem; }
    .prediction-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .bar-track { height: 10px; overflow: hidden; border-radius: 999px; background: color-mix(in srgb, var(--muted) 18%, transparent); }
    .bar-fill { height: 100%; border-radius: inherit; background: linear-gradient(90deg, var(--accent), var(--accent-2)); transition: width 350ms ease; }
    .probability { color: var(--muted); text-align: right; font-variant-numeric: tabular-nums; }
    .empty-state { display: grid; place-items: center; min-height: 450px; color: var(--muted); text-align: center; line-height: 1.7; }
    @media (max-width: 850px) { .layout { grid-template-columns: 1fr; } header { align-items: flex-start; flex-direction: column; } }
    @media (max-width: 520px) { .field-row, .images { grid-template-columns: 1fr; } main { width: min(100% - 20px, 1160px); padding-top: 22px; } .card { border-radius: 17px; } }
  </style>
</head>
<body>
  <main>
    <header>
      <div>
        <h1>Thesis Vision Lab</h1>
        <p class="subtitle"><span class="status-dot"></span>Image classification &amp; Grad-CAM · 图像分类与可解释性演示</p>
      </div>
      <div class="meta">100% offline · 零外部依赖</div>
    </header>
    <section class="layout">
      <div class="card control-card">
        <div class="field-row">
          <div><label for="model-select">Model / 模型</label><select id="model-select"><option>Loading…</option></select></div>
          <div><label for="topk">Top-K</label><input id="topk" type="number" min="1" max="10" value="5"></div>
        </div>
        <div class="toggle-row" id="gradcam-control-row">
          <input id="gradcam-toggle" type="checkbox" checked>
          <div class="toggle-copy">
            <label for="gradcam-toggle">Grad-CAM / 热力图解释</label>
            <p class="toggle-note" id="gradcam-note">PyTorch models support Grad-CAM. Disable it for maximum webcam FPS.</p>
          </div>
        </div>
        <div class="mode-tabs" role="tablist" aria-label="Input mode">
          <button class="tab-button active" id="upload-tab" type="button" role="tab" aria-selected="true" data-mode="upload">图片上传 / Upload</button>
          <button class="tab-button" id="webcam-tab" type="button" role="tab" aria-selected="false" data-mode="webcam">实时摄像头 / Live Webcam</button>
        </div>
        <div class="tab-panel" id="upload-panel">
          <label for="file-input">Image / 输入图片</label>
          <label class="drop-zone" id="drop-zone" for="file-input">
            <span><span class="drop-icon">↑</span><span class="drop-title">Drop an image here</span><span class="drop-help">拖放图片，或点击选择文件<br>PNG · JPG · WEBP</span></span>
          </label>
          <input id="file-input" type="file" accept="image/*">
          <div class="file-name" id="file-name">No image selected / 尚未选择图片</div>
          <button id="predict-button" type="button" disabled>Analyze Image / 开始分析</button>
          <div class="error" id="error" role="alert"></div>
        </div>
        <div class="tab-panel" id="webcam-panel" hidden>
          <div class="video-shell"><video id="webcam-video" autoplay playsinline muted></video></div>
          <div class="camera-controls">
            <button id="camera-start" type="button">Start Camera / 开启摄像头</button>
            <button class="secondary" id="camera-stop" type="button" disabled>Stop Camera / 关闭摄像头</button>
          </div>
          <div class="camera-status" id="camera-status">Camera is off. Start the camera for sequential real-time inference.<br>摄像头未开启；开启后将逐帧串行推理。</div>
          <canvas id="webcam-canvas" hidden></canvas>
        </div>
      </div>
      <div class="card result-card">
        <div id="empty-state" class="empty-state">Upload an image and run analysis.<br>上传图片后开始分析，结果会显示在这里。</div>
        <div id="results" hidden>
          <div class="result-head"><span class="badge" id="top-badge"></span><span class="meta" id="backend-meta"></span><span class="meta" id="model-meta"></span><span class="meta" id="latency-meta"></span><span class="meta" id="fps-meta">Live FPS: --</span></div>
          <div class="images" id="result-images">
            <figure><figcaption>Original Image / 原始图片</figcaption><img id="original-image" alt="Original input image"></figure>
            <figure id="gradcam-figure"><figcaption>Grad-CAM Heatmap Overlay / 热力叠图</figcaption><img id="gradcam-image" alt="Grad-CAM overlay"></figure>
          </div>
          <h2>Top predictions / 预测概率</h2>
          <div id="predictions"></div>
        </div>
      </div>
    </section>
  </main>
  <script>
    const modelSelect = document.getElementById('model-select');
    const fileInput = document.getElementById('file-input');
    const dropZone = document.getElementById('drop-zone');
    const fileName = document.getElementById('file-name');
    const predictButton = document.getElementById('predict-button');
    const errorBox = document.getElementById('error');
    const results = document.getElementById('results');
    const emptyState = document.getElementById('empty-state');
    const gradcamToggle = document.getElementById('gradcam-toggle');
    const gradcamNote = document.getElementById('gradcam-note');
    const gradcamRow = document.getElementById('gradcam-control-row');
    const uploadTab = document.getElementById('upload-tab');
    const webcamTab = document.getElementById('webcam-tab');
    const uploadPanel = document.getElementById('upload-panel');
    const webcamPanel = document.getElementById('webcam-panel');
    const video = document.getElementById('webcam-video');
    const webcamCanvas = document.getElementById('webcam-canvas');
    const cameraStart = document.getElementById('camera-start');
    const cameraStop = document.getElementById('camera-stop');
    const cameraStatus = document.getElementById('camera-status');
    const modelsById = new Map();
    let selectedImage = null;
    let gradcamPreference = true;
    let activeMode = 'upload';
    let cameraStream = null;
    let cameraRunning = false;
    let cameraLoopToken = 0;
    let frameTimestamps = [];

    function showError(message) { errorBox.textContent = message || ''; }
    function setCameraStatus(message, isError = false) {
      cameraStatus.textContent = message;
      cameraStatus.classList.toggle('error', isError);
    }
    function engineLabel(format) {
      if (format === 'onnx_fp32') return 'ONNX FP32';
      if (format === 'onnx_int8') return 'ONNX INT8';
      return 'PyTorch';
    }
    function updateGradcamAvailability() {
      const model = modelsById.get(modelSelect.value);
      const available = Boolean(model && model.backend === 'pytorch' && model.supports_gradcam);
      gradcamToggle.disabled = !available;
      if (available) {
        gradcamToggle.checked = gradcamPreference;
        gradcamNote.textContent = 'PyTorch supports Grad-CAM. Disable it for maximum webcam FPS. / 可关闭以提高摄像头帧率。';
        gradcamRow.title = '';
      } else {
        gradcamToggle.checked = false;
        gradcamNote.textContent = 'ONNX Runtime models do not provide Grad-CAM in this demo. / ONNX 模型不支持热力图。';
        gradcamRow.title = 'Grad-CAM is available only for PyTorch models / 仅 PyTorch 模型支持 Grad-CAM';
      }
    }
    function setImage(file) {
      if (!file || !file.type.startsWith('image/')) { showError('Please select an image file. / 请选择图片文件。'); return; }
      selectedImage = file;
      fileName.textContent = file.name;
      predictButton.disabled = !modelSelect.value;
      showError('');
    }
    fileInput.addEventListener('change', event => setImage(event.target.files[0]));
    ['dragenter', 'dragover'].forEach(type => dropZone.addEventListener(type, event => { event.preventDefault(); dropZone.classList.add('dragging'); }));
    ['dragleave', 'drop'].forEach(type => dropZone.addEventListener(type, event => { event.preventDefault(); dropZone.classList.remove('dragging'); }));
    dropZone.addEventListener('drop', event => setImage(event.dataTransfer.files[0]));

    async function loadModels() {
      try {
        const response = await fetch('/api/models');
        const data = await response.json();
        modelSelect.replaceChildren();
        modelsById.clear();
        if (!data.models.length) {
          modelSelect.add(new Option('No models found / 未发现模型', ''));
          updateGradcamAvailability();
          return;
        }
        data.models.forEach(model => {
          modelsById.set(model.id, model);
          modelSelect.add(new Option(`${model.label} · ${(model.val_acc * 100).toFixed(1)}%`, model.id));
        });
        predictButton.disabled = !selectedImage;
        updateGradcamAvailability();
      } catch (error) { showError('Failed to load models. / 模型加载失败。'); }
    }

    function renderPredictions(predictions) {
      const container = document.getElementById('predictions');
      container.replaceChildren();
      predictions.forEach((prediction, index) => {
        const row = document.createElement('div'); row.className = 'prediction';
        const name = document.createElement('span'); name.className = 'prediction-name'; name.textContent = `${index + 1}. ${prediction.class_name}`;
        const track = document.createElement('div'); track.className = 'bar-track';
        const fill = document.createElement('div'); fill.className = 'bar-fill'; fill.style.width = `${(prediction.probability * 100).toFixed(2)}%`; track.appendChild(fill);
        const value = document.createElement('span'); value.className = 'probability'; value.textContent = `${(prediction.probability * 100).toFixed(2)}%`;
        row.append(name, track, value); container.appendChild(row);
      });
    }

    function renderResult(data, liveFps = null) {
      document.getElementById('top-badge').textContent = data.predictions[0].class_name;
      document.getElementById('backend-meta').textContent = engineLabel(data.format);
      document.getElementById('model-meta').textContent = data.model_name;
      document.getElementById('latency-meta').textContent = `${data.latency_ms.toFixed(1)} ms`;
      document.getElementById('fps-meta').textContent = `Live FPS: ${liveFps === null ? '--' : liveFps.toFixed(1)}`;
      document.getElementById('original-image').src = data.original_image_b64;
      const hasGradcam = typeof data.gradcam_image_b64 === 'string' && data.gradcam_image_b64.length > 0;
      const gradcamFigure = document.getElementById('gradcam-figure');
      const gradcamImage = document.getElementById('gradcam-image');
      gradcamFigure.hidden = !hasGradcam;
      document.getElementById('result-images').classList.toggle('single', !hasGradcam);
      if (hasGradcam) gradcamImage.src = data.gradcam_image_b64;
      else gradcamImage.removeAttribute('src');
      renderPredictions(data.predictions);
      emptyState.hidden = true;
      results.hidden = false;
    }

    async function predict() {
      if (!selectedImage) return;
      predictButton.disabled = true;
      showError('');
      predictButton.textContent = 'Analyzing… / 分析中…';
      try {
        const imageB64 = await new Promise((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(reader.result);
          reader.onerror = reject;
          reader.readAsDataURL(selectedImage);
        });
        const response = await fetch('/api/predict', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            image_b64: imageB64,
            model_id: modelSelect.value,
            topk: Number(document.getElementById('topk').value),
            include_gradcam: gradcamToggle.checked && !gradcamToggle.disabled
          })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || 'Prediction failed');
        renderResult(data);
      } catch (error) { showError(error.message || 'Prediction failed. / 预测失败。'); }
      finally {
        predictButton.disabled = !selectedImage || !modelSelect.value;
        predictButton.textContent = 'Analyze Image / 开始分析';
      }
    }

    function switchMode(mode) {
      if (mode === 'upload' && activeMode === 'webcam') stopCamera();
      activeMode = mode;
      const isUpload = mode === 'upload';
      uploadTab.classList.toggle('active', isUpload);
      webcamTab.classList.toggle('active', !isUpload);
      uploadTab.setAttribute('aria-selected', String(isUpload));
      webcamTab.setAttribute('aria-selected', String(!isUpload));
      uploadPanel.hidden = !isUpload;
      webcamPanel.hidden = isUpload;
    }

    function updateLiveFps() {
      const now = performance.now();
      frameTimestamps.push(now);
      frameTimestamps = frameTimestamps.filter(timestamp => now - timestamp <= 3000);
      if (frameTimestamps.length < 2) return 0;
      const elapsedSeconds = (frameTimestamps[frameTimestamps.length - 1] - frameTimestamps[0]) / 1000;
      return elapsedSeconds > 0 ? (frameTimestamps.length - 1) / elapsedSeconds : 0;
    }

    function captureCameraFrame() {
      if (!video.videoWidth || !video.videoHeight) return null;
      const maxDimension = 320;
      const scale = Math.min(1, maxDimension / Math.max(video.videoWidth, video.videoHeight));
      webcamCanvas.width = Math.max(1, Math.round(video.videoWidth * scale));
      webcamCanvas.height = Math.max(1, Math.round(video.videoHeight * scale));
      webcamCanvas.getContext('2d').drawImage(video, 0, 0, webcamCanvas.width, webcamCanvas.height);
      return webcamCanvas.toDataURL('image/jpeg', 0.82);
    }

    async function runWebcamLoop(token) {
      if (!cameraRunning || token !== cameraLoopToken) return;
      try {
        const imageB64 = captureCameraFrame();
        if (imageB64) {
          const response = await fetch('/api/predict', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
              image_b64: imageB64,
              model_id: modelSelect.value,
              topk: Number(document.getElementById('topk').value),
              include_gradcam: gradcamToggle.checked && !gradcamToggle.disabled
            })
          });
          const data = await response.json();
          if (!response.ok) throw new Error(data.error || 'Live prediction failed');
          if (cameraRunning && token === cameraLoopToken) {
            const fps = updateLiveFps();
            renderResult(data, fps);
            setCameraStatus(`Live inference active · ${engineLabel(data.format)} · ${data.latency_ms.toFixed(1)} ms / 实时推理中`);
          }
        }
      } catch (error) {
        if (cameraRunning && token === cameraLoopToken) {
          setCameraStatus(`Live inference error. Check the model connection and camera. / 实时推理失败，请检查模型服务和摄像头。 ${error.message || ''}`, true);
        }
      }
      if (cameraRunning && token === cameraLoopToken) requestAnimationFrame(() => runWebcamLoop(token));
    }

    async function startCamera() {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setCameraStatus('Camera access is unavailable in this browser or context. / 当前浏览器或页面环境不支持摄像头。', true);
        return;
      }
      if (!modelSelect.value) {
        setCameraStatus('Select a model before starting the camera. / 请先选择模型。', true);
        return;
      }
      cameraStart.disabled = true;
      const requestToken = ++cameraLoopToken;
      setCameraStatus('Requesting camera permission… / 正在请求摄像头权限…');
      try {
        cameraStream = await navigator.mediaDevices.getUserMedia({ video: true });
        if (requestToken !== cameraLoopToken || activeMode !== 'webcam') {
          cameraStream.getTracks().forEach(track => track.stop());
          cameraStream = null;
          return;
        }
        video.srcObject = cameraStream;
        await video.play();
        cameraRunning = true;
        frameTimestamps = [];
        cameraStop.disabled = false;
        setCameraStatus('Camera ready. Sequential live inference is starting… / 摄像头已就绪，实时推理即将开始…');
        requestAnimationFrame(() => runWebcamLoop(requestToken));
      } catch (error) {
        if (cameraStream) cameraStream.getTracks().forEach(track => track.stop());
        cameraStream = null;
        video.srcObject = null;
        cameraRunning = false;
        cameraStart.disabled = false;
        cameraStop.disabled = true;
        const reason = error && error.name ? `${error.name}: ${error.message || ''}` : '';
        setCameraStatus(`Camera permission was denied or no camera is available. 无法访问摄像头，请检查浏览器权限或设备。 ${reason}`, true);
      }
    }

    function stopCamera() {
      cameraRunning = false;
      cameraLoopToken += 1;
      if (cameraStream) cameraStream.getTracks().forEach(track => track.stop());
      cameraStream = null;
      video.srcObject = null;
      cameraStart.disabled = false;
      cameraStop.disabled = true;
      frameTimestamps = [];
      document.getElementById('fps-meta').textContent = 'Live FPS: --';
      setCameraStatus('Camera stopped. / 摄像头已关闭。');
    }

    uploadTab.addEventListener('click', () => switchMode('upload'));
    webcamTab.addEventListener('click', () => switchMode('webcam'));
    modelSelect.addEventListener('change', updateGradcamAvailability);
    gradcamToggle.addEventListener('change', () => { if (!gradcamToggle.disabled) gradcamPreference = gradcamToggle.checked; });
    predictButton.addEventListener('click', predict);
    cameraStart.addEventListener('click', startCamera);
    cameraStop.addEventListener('click', stopCamera);
    window.addEventListener('beforeunload', () => { if (cameraRunning) stopCamera(); });
    loadModels();
  </script>
</body>
</html>
"""


class _DemoHTTPServer(ThreadingHTTPServer):
    """HTTP server carrying a shared model service for request threads."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], service: ModelService) -> None:
        self.service = service
        super().__init__(address, _RequestHandler)


class _RequestHandler(BaseHTTPRequestHandler):
    """Serve the offline app and its small JSON API."""

    server: _DemoHTTPServer
    max_body_bytes = 16 * 1024 * 1024

    def log_message(self, format: str, *args: Any) -> None:
        """Keep the demo console quiet during normal browser requests."""
        del format, args

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def do_GET(self) -> None:
        """Serve the app page, model registry, or a JSON 404."""
        path = parse.urlsplit(self.path).path
        if path == "/":
            self._send(200, _HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/api/models":
            self._send_json(200, {"models": self.server.service.list_models()})
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        """Decode an image request, predict with Grad-CAM, and return JSON."""
        path = parse.urlsplit(self.path).path
        if path != "/api/predict":
            self._send_json(404, {"error": "Not found"})
            return
        try:
            content_length = int(self.headers.get("Content-Length", ""))
            if content_length <= 0:
                raise ValueError("Request body is required.")
            if content_length > self.max_body_bytes:
                self._send_json(413, {"error": "Request body is too large."})
                return
            payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("JSON body must be an object.")
            image_value = payload.get("image_b64")
            if not isinstance(image_value, str) or not image_value:
                raise ValueError("image_b64 must be a non-empty string.")
            if image_value.startswith("data:"):
                header, separator, encoded = image_value.partition(",")
                if not separator or ";base64" not in header:
                    raise ValueError("image_b64 must contain base64 image data.")
            else:
                encoded = image_value
            compact = "".join(encoded.split())
            try:
                image_bytes = base64.b64decode(compact, validate=True)
            except ValueError as exc:
                raise ValueError("image_b64 is not valid base64.") from exc
            topk = payload.get("topk", 5)
            if isinstance(topk, bool) or not isinstance(topk, int):
                raise ValueError("topk must be an integer.")
            include_gradcam = payload.get("include_gradcam", True)
            if not isinstance(include_gradcam, bool):
                raise ValueError("include_gradcam must be a boolean.")
            model_id = payload.get("model_id")
            if model_id is not None and not isinstance(model_id, str):
                raise ValueError("model_id must be a string or null.")
            result = self.server.service.predict_with_gradcam(
                image_bytes,
                model_id=model_id or None,
                topk=topk,
                include_gradcam=include_gradcam,
            )
            self._send_json(200, result)
        except ModelNotFoundError as exc:
            self._send_json(404, {"error": str(exc.args[0] if exc.args else exc)})
        except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:
            self._send_json(500, {"error": f"Prediction failed: {exc}"})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    outputs_dir: str | Path = "outputs",
    default_checkpoint: str | Path | None = None,
    device: str = "auto",
) -> _DemoHTTPServer:
    """Create a configured threaded HTTP server without starting it."""
    service = ModelService(
        outputs_dir=outputs_dir,
        default_checkpoint=default_checkpoint,
        device=device,
    )
    return _DemoHTTPServer((host, port), service)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the offline thesis web demo.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--checkpoint", help="Additional checkpoint to register and select by default.")
    parser.add_argument(
        "--device", choices=("auto", "mps", "cuda", "cpu"), default="auto"
    )
    return parser.parse_args()


def main() -> None:
    """Launch the web demo until interrupted."""
    args = _parse_args()
    server = create_server(
        host=args.host,
        port=args.port,
        outputs_dir=args.outputs_dir,
        default_checkpoint=args.checkpoint,
        device=args.device,
    )
    host, port = server.server_address[:2]
    print(f"Thesis web demo: http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
