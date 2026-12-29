"""One-shot full-frame foreground matting with RMBG-1.4 ONNX.

This module provides :class:`RMBGSubjectMatter`, a small, thread-safe wrapper
around a RMBG-1.4 ONNX segmentation model. It turns a full-frame RGB image into
a soft foreground alpha map (``predict_alpha``) and then applies that alpha to a
cropped subject region to produce a neutral-background composite plus a
transparent RGBA cutout (``apply_alpha_to_crop``). ``matte_crop`` runs the model
directly on an isolated subject crop so a held toy is not erased by the
dominant person in a full-frame webcam shot.

The ONNX runtime (``onnxruntime``) is imported lazily so importing this module
never loads a native inference library. Tests inject a tiny fake session via the
``_session`` keyword and never touch the real model file.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


DEFAULT_MATTING_MODEL_PATH = Path("data/models/rmbg_1_4.onnx")
NEUTRAL_BG = (245, 245, 245)
INPUT_SIZE = (1024, 1024)
MIN_FG_RATIO = 0.18
MAX_FG_RATIO = 0.92
MIN_BBOX_SPAN_RATIO = 0.35


class RMBGSubjectMatter:
    """Thread-safe, lazily-loaded RMBG-1.4 ONNX foreground matter."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MATTING_MODEL_PATH,
        *,
        providers: list[str] | None = None,
        _session: Any | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self._lock = threading.Lock()
        self._session = _session
        self._input_name: str | None = None
        self.providers = providers or [
            "CoreMLExecutionProvider",
            "CPUExecutionProvider",
        ]

    @property
    def available(self) -> bool:
        """Whether a model file exists on disk or a session was injected."""
        return self._session is not None or self.model_path.is_file()

    def _ensure_session(self) -> Any:
        """Create (once) and return the ONNX inference session.

        Falls back to a pure-CPU session if the preferred provider list (for
        example CoreML) fails to initialize.
        """
        if self._session is not None:
            if self._input_name is None:
                self._input_name = self._session.get_inputs()[0].name
            return self._session

        import onnxruntime as ort

        requested = list(self.providers) or ["CPUExecutionProvider"]
        try:
            session = ort.InferenceSession(
                str(self.model_path), providers=requested
            )
        except Exception:
            if requested == ["CPUExecutionProvider"]:
                raise
            session = ort.InferenceSession(
                str(self.model_path), providers=["CPUExecutionProvider"]
            )
        self._session = session
        self._input_name = session.get_inputs()[0].name
        return session

    def predict_alpha(self, image_rgb: Image.Image) -> np.ndarray:
        """Return a full-frame float32 alpha map in ``[0, 1]``."""
        rgb = image_rgb.convert("RGB")
        orig_w, orig_h = rgb.size

        resized = rgb.resize(INPUT_SIZE, Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.float32) / 255.0 - 0.5
        tensor = np.ascontiguousarray(array.transpose(2, 0, 1)[None], dtype=np.float32)

        with self._lock:
            session = self._ensure_session()
            input_name = self._input_name
            outputs = session.run(None, {input_name: tensor})

        mask = np.asarray(outputs[0], dtype=np.float32)
        mask = np.squeeze(mask)
        if mask.ndim != 2:
            if mask.ndim == 3:
                mask = mask[0]
            else:  # pragma: no cover - defensive
                raise ValueError(
                    f"Unexpected RMBG output shape: {np.asarray(outputs[0]).shape}"
                )

        mask_min = float(mask.min())
        mask_max = float(mask.max())
        normalized = np.clip(
            (mask - mask_min) / (mask_max - mask_min + 1e-8), 0.0, 1.0
        ).astype(np.float32)

        alpha_image = Image.fromarray(normalized, mode="F").resize(
            (orig_w, orig_h), Image.Resampling.BILINEAR
        )
        return np.asarray(alpha_image, dtype=np.float32)

    def matte_crop(
        self,
        crop_rgb: Image.Image,
        *,
        neutral_bg: tuple[int, int, int] = NEUTRAL_BG,
        pad_ratio: float = 0.08,
    ) -> tuple[Image.Image, Image.Image, float, bool]:
        """Matte an isolated subject crop directly with its own alpha map.

        Running RMBG-1.4 on the crop (instead of slicing a full-frame alpha)
        keeps the held toy in frame: in a real webcam shot the person's head
        and torso dominate a full-frame mask and the small toy is either
        suppressed or erased. The crop is already face-free, so a direct
        per-crop prediction is both safer and more accurate.
        """
        alpha = self.predict_alpha(crop_rgb)
        return self.apply_alpha_to_crop(
            crop_rgb, alpha, neutral_bg=neutral_bg, pad_ratio=pad_ratio
        )

    def apply_alpha_to_crop(
        self,
        crop_rgb: Image.Image,
        alpha_crop: np.ndarray,
        *,
        neutral_bg: tuple[int, int, int] = NEUTRAL_BG,
        pad_ratio: float = 0.08,
    ) -> tuple[Image.Image, Image.Image, float, bool]:
        """Apply a crop-local alpha map to produce composite, cutout, and status."""
        crop = crop_rgb.convert("RGB")
        crop_w, crop_h = crop.size

        fg_ratio = float((alpha_crop > 0.35).mean())

        alpha = np.asarray(alpha_crop, dtype=np.float32)
        if alpha.shape[:2] != (crop_h, crop_w):
            alpha_image = Image.fromarray(
                np.clip(alpha, 0.0, 1.0).astype(np.float32), mode="F"
            ).resize((crop_w, crop_h), Image.Resampling.BILINEAR)
            alpha = np.asarray(alpha_image, dtype=np.float32)

        if fg_ratio < MIN_FG_RATIO or fg_ratio > MAX_FG_RATIO:
            return crop, crop.convert("RGBA"), fg_ratio, False

        # Reject stray tiny blobs (for example a matte that only caught a
        # corner highlight): a real subject must span a meaningful part of
        # both crop dimensions.
        ys, xs = np.where(alpha > 0.25)
        if not ys.size or not xs.size:
            return crop, crop.convert("RGBA"), fg_ratio, False
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        if (
            (x1 - x0) < crop_w * MIN_BBOX_SPAN_RATIO
            or (y1 - y0) < crop_h * MIN_BBOX_SPAN_RATIO
        ):
            return crop, crop.convert("RGBA"), fg_ratio, False

        cutout = crop.convert("RGBA")
        alpha_u8 = (np.clip(alpha, 0.0, 1.0) * 255).astype(np.uint8)
        cutout.putalpha(Image.fromarray(alpha_u8, mode="L"))

        canvas = Image.new("RGBA", (crop_w, crop_h), (*neutral_bg, 255))
        comp_rgb = Image.alpha_composite(canvas, cutout).convert("RGB")

        if ys.size and xs.size:
            pad_x = int(round((x1 - x0) * pad_ratio))
            pad_y = int(round((y1 - y0) * pad_ratio))
            left = max(0, x0 - pad_x)
            top = max(0, y0 - pad_y)
            right = min(crop_w, x1 + pad_x)
            bottom = min(crop_h, y1 + pad_y)
            box = (left, top, right, bottom)
            if box[2] > box[0] and box[3] > box[1]:
                comp_rgb = comp_rgb.crop(box)
                cutout = cutout.crop(box)

        return comp_rgb, cutout, fg_ratio, True
