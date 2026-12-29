"""Two-stage multi-subject detection, cropping, classification, and rejection."""

from __future__ import annotations

import base64
import io
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy import ndimage
from torchvision.transforms import functional as vision_functional

from .pokedex_db import PokedexDB
from .webapp import ModelService


CONTAINER_LABELS = {"cell phone", "book", "tv", "laptop"}

# Large furniture surfaces that SSD labels as a single mega-box (e.g. a "bed"
# the size of the whole frame). Such boxes must never suppress the small
# saliency subjects (plushies) that sit on top of them.
FURNITURE_SURFACE_LABELS = {"bed", "couch", "dining table", "bench"}


@dataclass(frozen=True)
class DetectedBox:
    """One candidate subject with an image-space bounding box."""

    bbox: tuple[int, int, int, int]
    score: float
    source: str
    label: str


def compute_iou(
    box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]
) -> float:
    """Compute intersection-over-union for two ``(x1, y1, x2, y2)`` boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    intersection_width = max(0, min(ax2, bx2) - max(ax1, bx1))
    intersection_height = max(0, min(ay2, by2) - max(ay1, by1))
    intersection = intersection_width * intersection_height
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection
    return float(intersection / union) if union > 0 else 0.0


def nms_boxes(
    boxes: list[DetectedBox], iou_threshold: float = 0.45
) -> list[DetectedBox]:
    """Suppress overlapping detections, keeping the highest-scoring boxes."""
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in the range [0, 1].")
    ordered = sorted(boxes, key=lambda box: box.score, reverse=True)
    kept: list[DetectedBox] = []
    for candidate in ordered:
        if all(
            compute_iou(candidate.bbox, existing.bbox) <= iou_threshold
            for existing in kept
        ):
            kept.append(candidate)
    return kept


def pad_and_clamp_box(
    bbox: tuple[int, int, int, int],
    width: int,
    height: int,
    pad_ratio: float = 0.08,
) -> tuple[int, int, int, int]:
    """Expand a box by a light padding ratio and clamp it to image boundaries."""
    if width < 1 or height < 1:
        raise ValueError("width and height must be positive.")
    if pad_ratio < 0.0:
        raise ValueError("pad_ratio cannot be negative.")
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox must satisfy x1 < x2 and y1 < y2.")
    pad_x = int(round((x2 - x1) * pad_ratio))
    pad_y = int(round((y2 - y1) * pad_ratio))
    return (
        max(0, int(x1) - pad_x),
        max(0, int(y1) - pad_y),
        min(width, int(x2) + pad_x),
        min(height, int(y2) + pad_y),
    )


def _intersection_area(
    box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]
) -> int:
    """Return the pixel intersection area of two ``(x1, y1, x2, y2)`` boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    width = max(0, min(ax2, bx2) - max(ax1, bx1))
    height = max(0, min(ay2, by2) - max(ay1, by1))
    return width * height


def _box_containment(
    box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]
) -> float:
    """Return intersection divided by the smaller box area."""
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    smaller = min(area_a, area_b)
    return _intersection_area(box_a, box_b) / smaller if smaller > 0 else 0.0


def _proposal_contained_in(
    proposal: tuple[int, int, int, int], existing: tuple[int, int, int, int]
) -> float:
    """Fraction of ``proposal`` covered by ``existing`` (directional containment).

    Unlike :func:`_box_containment` (which divides by the *smaller* box), this
    divides by the proposal's own area. That means a tiny proposal sitting
    entirely inside a huge foreground subject reports ~1.0 (so it is correctly
    treated as "the larger subject already covers me"), while a huge proposal
    that merely happens to *contain* a tiny existing box reports a small value
    and is therefore never suppressed by the smaller box.
    """
    proposal_area = max(0, proposal[2] - proposal[0]) * max(
        0, proposal[3] - proposal[1]
    )
    if proposal_area <= 0:
        return 0.0
    return _intersection_area(proposal, existing) / float(proposal_area)


def _component_oriented_rect_metrics(
    component_mask: np.ndarray,
) -> tuple[
    float, float, np.ndarray, np.ndarray, float, float, float, float
] | None:
    """Fit a 2D-PCA oriented rectangle and measure how rectangle-like a blob is.

    Returns ``(oriented_rect_fill, corner_fill, center_xy, axes_2x2,
    u_min, u_max, v_min, v_max)`` or ``None`` when the component is too small
    or degenerate to describe. ``axes_2x2`` has rows ``[u_axis, v_axis]`` with
    ``u_axis`` the major (largest-variance) axis.
    """
    ys, xs = np.nonzero(component_mask)
    if xs.size < 16:
        return None
    pts = np.column_stack([xs, ys]).astype(np.float64)
    center = pts.mean(axis=0)
    centered = pts - center
    cov = np.cov(centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    del eigvals
    u_axis = eigvecs[:, -1]
    v_axis = eigvecs[:, 0]
    axes = np.vstack([u_axis, v_axis])
    uv = centered @ axes.T
    u_min, v_min = float(uv[:, 0].min()), float(uv[:, 1].min())
    u_max, v_max = float(uv[:, 0].max()), float(uv[:, 1].max())
    u_span = u_max - u_min + 1.0
    v_span = v_max - v_min + 1.0
    if u_span < 8.0 or v_span < 8.0:
        return None
    oriented_rect_fill = float(len(pts)) / float(u_span * v_span)
    un = (uv[:, 0] - u_min) / max(1.0, u_max - u_min)
    vn = (uv[:, 1] - v_min) / max(1.0, v_max - v_min)
    corner_mask = (np.abs(un - 0.5) >= 0.32) & (np.abs(vn - 0.5) >= 0.32)
    corner_fill = float(corner_mask.sum()) / float(
        max(1.0, 4.0 * 0.18 * 0.18 * u_span * v_span)
    )
    return (
        oriented_rect_fill,
        corner_fill,
        center,
        axes,
        u_min,
        u_max,
        v_min,
        v_max,
    )


def _prepare_screen_workspace(
    image_rgb: Image.Image,
) -> tuple[int, int, float, np.ndarray, np.ndarray, np.ndarray] | None:
    """Resize once and build the shared (small, gray, sat) screen workspace.

    Returned as ``(width, height, scale, small, gray, sat)`` where ``small`` is
    the float32 downscaled RGB array (longest side <= 480), ``gray`` its mean
    channel and ``sat`` its per-pixel channel spread. ``None`` is returned for
    degenerate/empty frames so callers can bail out early.
    """
    image = image_rgb.convert("RGB")
    width, height = image.size
    if width < 1 or height < 1:
        return None
    scale = min(1.0, 480.0 / max(width, height))
    if scale < 1.0:
        small_image = image.resize(
            (
                max(1, int(round(width * scale))),
                max(1, int(round(height * scale))),
            ),
            Image.BILINEAR,
        )
    else:
        small_image = image
    small = np.asarray(small_image, dtype=np.float32)
    small_height, small_width = small.shape[:2]
    if float(small_width * small_height) < 1.0:
        return None
    gray = small.mean(axis=2)
    sat = small.max(axis=2) - small.min(axis=2)
    return width, height, scale, small, gray, sat


def detect_bright_screens(
    image_rgb: Image.Image, *, _workspace: Any | None = None
) -> list[DetectedBox]:
    """Find bright, low-saturation rectangles holding colorful sticker content."""
    workspace = _workspace
    if workspace is None:
        workspace = _prepare_screen_workspace(image_rgb)
    if workspace is None:
        return []
    width, height, scale, small, gray, sat = workspace
    small_height, small_width = small.shape[:2]
    frame_area = float(small_width * small_height)
    if frame_area < 1.0:
        return []
    gray = small.mean(axis=2)
    sat = small.max(axis=2) - small.min(axis=2)
    p75 = float(np.percentile(gray, 75))
    bright_thresh = max(165.0, min(215.0, p75 + 22.0))
    dark_barrier = gray < 90.0
    bright = (gray >= bright_thresh) & (sat <= 55.0) & (~dark_barrier)
    bright_filled = ndimage.binary_fill_holes(bright)
    bright_filled = (
        ndimage.binary_closing(bright_filled, structure=np.ones((5, 5), dtype=bool))
        & (~dark_barrier)
    )
    bright_filled = ndimage.binary_fill_holes(bright_filled)
    bright_filled = ndimage.binary_opening(
        bright_filled, structure=np.ones((5, 5), dtype=bool)
    )
    labels, component_count = ndimage.label(bright_filled)
    if component_count == 0:
        return []
    proposals: list[DetectedBox] = []
    for index, slices in enumerate(ndimage.find_objects(labels), start=1):
        if slices is None:
            continue
        y_slice, x_slice = slices
        sx1, sy1 = int(x_slice.start), int(y_slice.start)
        sx2, sy2 = int(x_slice.stop), int(y_slice.stop)
        box_width, box_height = sx2 - sx1, sy2 - sy1
        if box_width < 45 or box_height < 45:
            continue
        component = labels[y_slice, x_slice] == index
        component_area = float(component.sum())
        area_ratio = component_area / frame_area
        touches = (
            int(sx1 <= 2)
            + int(sy1 <= 2)
            + int(sx2 >= small_width - 2)
            + int(sy2 >= small_height - 2)
        )
        if area_ratio >= 0.65 and touches >= 3:
            # White-canvas cartoon panels (e.g. Garfield) bleed to the frame
            # edge; they are illustrations, not a phone screen.
            continue
        if not 0.08 <= area_ratio <= 0.85:
            continue
        rect_fill = component_area / float(box_width * box_height)
        if rect_fill < 0.40:
            continue
        if max(box_width / box_height, box_height / box_width) > 3.0:
            continue
        sub_rgb = small[y_slice, x_slice][component]
        sub_gray = gray[y_slice, x_slice][component]
        p60 = float(np.percentile(sub_gray, 60))
        background_pixels = sub_rgb[sub_gray >= p60]
        if background_pixels.size == 0:
            background_pixels = sub_rgb
        bg_med = np.median(background_pixels, axis=0)
        content_frac = float(
            (np.linalg.norm(sub_rgb - bg_med, axis=1) > 32.0).mean()
        )
        if not 0.06 <= content_frac <= 0.88:
            continue
        pad_x = box_width * 0.05
        pad_y = box_height * 0.04
        ox1 = int(round((sx1 - pad_x) / scale))
        oy1 = int(round((sy1 - pad_y) / scale))
        ox2 = int(round((sx2 + pad_x) / scale))
        oy2 = int(round((sy2 + pad_y) / scale))
        ox1, ox2 = max(0, min(width, ox1)), max(0, min(width, ox2))
        oy1, oy2 = max(0, min(height, oy1)), max(0, min(height, oy2))
        if ox2 <= ox1 or oy2 <= oy1:
            continue
        proposals.append(
            DetectedBox(
                (ox1, oy1, ox2, oy2),
                float(0.80 + 0.15 * area_ratio),
                "screen",
                "cell phone",
            )
        )
    return nms_boxes(proposals, 0.45)



def detect_dark_screens(
    image_rgb: Image.Image, *, _workspace: Any | None = None
) -> list[DetectedBox]:
    """Find dark, low-saturation screens holding bright colorful icon content."""
    workspace = _workspace
    if workspace is None:
        workspace = _prepare_screen_workspace(image_rgb)
    if workspace is None:
        return []
    width, height, scale, small, gray, sat = workspace
    small_height, small_width = small.shape[:2]
    frame_area = float(small_width * small_height)
    if frame_area < 1.0:
        return []
    gray = small.mean(axis=2)
    sat = small.max(axis=2) - small.min(axis=2)
    dark = (gray <= 72.0) & (sat <= 45.0)
    dark_filled = ndimage.binary_fill_holes(dark)
    dark_filled = ndimage.binary_closing(
        dark_filled, structure=np.ones((5, 5), dtype=bool)
    )
    dark_filled = ndimage.binary_fill_holes(dark_filled)
    dark_filled = ndimage.binary_opening(
        dark_filled, structure=np.ones((5, 5), dtype=bool)
    )
    labels, component_count = ndimage.label(dark_filled)
    if component_count == 0:
        return []
    proposals: list[DetectedBox] = []
    for index, slices in enumerate(ndimage.find_objects(labels), start=1):
        if slices is None:
            continue
        y_slice, x_slice = slices
        sx1, sy1 = int(x_slice.start), int(y_slice.start)
        sx2, sy2 = int(x_slice.stop), int(y_slice.stop)
        box_width, box_height = sx2 - sx1, sy2 - sy1
        if box_width < 45 or box_height < 45:
            continue
        component = labels[y_slice, x_slice] == index
        component_area = float(component.sum())
        area_ratio = component_area / frame_area
        if not 0.08 <= area_ratio <= 0.85:
            continue
        rect_fill = component_area / float(box_width * box_height)
        if rect_fill < 0.45:
            continue
        if max(box_width / box_height, box_height / box_width) > 3.0:
            continue
        sub_gray = gray[y_slice, x_slice].reshape(-1)
        sub_sat = sat[y_slice, x_slice].reshape(-1)
        sub_rgb = small[y_slice, x_slice].reshape(-1, 3)
        dark_bg_mask = (sub_gray <= 72.0) & (sub_sat <= 45.0)
        dark_bg_frac = float(dark_bg_mask.mean())
        if dark_bg_frac < 0.30:
            continue
        dark_pixels = sub_rgb[dark_bg_mask]
        if dark_pixels.size == 0:
            continue
        bg_med = np.median(dark_pixels, axis=0)
        bright_content = float(
            (
                (np.linalg.norm(sub_rgb - bg_med, axis=1) > 50.0)
                & (sub_sat > 25.0)
            ).mean()
        )
        if not 0.04 <= bright_content <= 0.65:
            continue
        ox1 = int(round(sx1 / scale))
        oy1 = int(round(sy1 / scale))
        ox2 = int(round(sx2 / scale))
        oy2 = int(round(sy2 / scale))
        ox1, ox2 = max(0, min(width, ox1)), max(0, min(width, ox2))
        oy1, oy2 = max(0, min(height, oy1)), max(0, min(height, oy2))
        if ox2 <= ox1 or oy2 <= oy1:
            continue
        proposals.append(
            DetectedBox(
                (ox1, oy1, ox2, oy2),
                float(0.80 + 0.15 * area_ratio),
                "screen",
                "cell phone",
            )
        )
    return nms_boxes(proposals, 0.45)



def _find_bezel_enclosed_components(
    gray: np.ndarray,
    sat: np.ndarray,
    *,
    min_area_ratio: float,
    max_area_ratio: float,
    min_rect_fill: float,
    min_corner_fill: float,
    max_touches: int,
    min_box_side: int = 16,
    allow_stage2: bool = True,
) -> tuple[
    list[tuple[np.ndarray, tuple[int, int, int, int], float, tuple[Any, ...]]],
    int,
]:
    """Find rectangular screen interiors enclosed by a dark bezel ring.

    Stage 1 reproduces the intact-bezel probe exactly. Only when Stage 1 yields
    nothing does Stage 2 run: it strips solid dark objects (hair/clothes) to
    isolate the thin bezel rails, bridges thumb/finger gaps up to ~54px along
    those rails, and applies a strict perimeter-support guard so circles and
    cartoon characters (Pokéballs, Kirby, Doraemon, Stitch) stay rejected.

    Returns ``(candidates, stage)`` where each candidate is
    ``(component_mask, (sx1, sy1, sx2, sy2), area_ratio, metrics)`` and
    ``stage`` is ``1`` (intact bezel), ``2`` (thumb-bridged bezel), or ``0``.
    """
    height, width = gray.shape[:2]
    frame_area = float(width * height)
    if frame_area < 1.0:
        return [], 0

    bezel = (gray <= 82.0) & (sat <= 48.0)

    def _passes_basic(
        component_slice: np.ndarray,
        sx1: int,
        sy1: int,
        sx2: int,
        sy2: int,
    ) -> float | None:
        box_width = sx2 - sx1
        box_height = sy2 - sy1
        if box_width < min_box_side or box_height < min_box_side:
            return None
        component_area = float(component_slice.sum())
        area_ratio = component_area / frame_area
        if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
            return None
        rect_fill = component_area / float(box_width * box_height)
        if rect_fill < 0.45:
            return None
        if max(box_width / box_height, box_height / box_width) > 3.0:
            return None
        touches = (
            int(sx1 <= 2)
            + int(sy1 <= 2)
            + int(sx2 >= width - 2)
            + int(sy2 >= height - 2)
        )
        if touches > max_touches:
            return None
        return area_ratio

    def _metrics_with_absolute_center(
        component_slice: np.ndarray, sx1: int, sy1: int
    ) -> tuple[Any, ...] | None:
        metrics = _component_oriented_rect_metrics(component_slice)
        if metrics is None:
            return None
        return (
            metrics[0],
            metrics[1],
            metrics[2] + np.array([sx1, sy1], dtype=np.float64),
            metrics[3],
            metrics[4],
            metrics[5],
            metrics[6],
            metrics[7],
        )

    # ----- Stage 1: intact bezel (exact legacy logic) -----
    bezel_closed = ndimage.binary_closing(
        bezel, structure=np.ones((5, 5), dtype=bool)
    )
    enclosed = ndimage.binary_fill_holes(bezel_closed) & (~bezel_closed)
    enclosed = ndimage.binary_opening(
        enclosed, structure=np.ones((5, 5), dtype=bool)
    )
    labels, component_count = ndimage.label(enclosed)
    stage1: list[
        tuple[np.ndarray, tuple[int, int, int, int], float, tuple[Any, ...]]
    ] = []
    if component_count > 0:
        for index, slices in enumerate(ndimage.find_objects(labels), start=1):
            if slices is None:
                continue
            y_slice, x_slice = slices
            sx1, sy1 = int(x_slice.start), int(y_slice.start)
            sx2, sy2 = int(x_slice.stop), int(y_slice.stop)
            component = labels[y_slice, x_slice] == index
            area_ratio = _passes_basic(component, sx1, sy1, sx2, sy2)
            if area_ratio is None:
                continue
            metrics = _metrics_with_absolute_center(component, sx1, sy1)
            if metrics is None:
                continue
            if metrics[0] < min_rect_fill or metrics[1] < min_corner_fill:
                # Mathematically rejects circles (Pokéballs, Kirby, Doraemon,
                # Stitch, backlit Gengar) while keeping tilted phone screens.
                continue
            stage1.append((component, (sx1, sy1, sx2, sy2), area_ratio, metrics))
    if stage1:
        return stage1, 1

    # Callers that already found a bright/dark screen can skip the (expensive)
    # Stage-2 thumb-bridging fallback since it cannot add value there.
    if not allow_stage2:
        return [], 0

    # ----- Stage 2: thumb-bridged bezel (only when Stage 1 is empty) -----
    if float(bezel.sum()) < 0.008 * frame_area:
        return [], 0
    bezel_half = bezel[::2, ::2]
    kernel_scale = min(1.0, max(gray.shape[:2]) / 480.0)
    erode_side = max(7, int(round(9 * max(kernel_scale, 0.85))))
    thin_half = bezel_half & (
        ~ndimage.binary_erosion(
            bezel_half, structure=np.ones((erode_side, erode_side), dtype=bool)
        )
    )
    short_half = max(5, int(round(7 * max(kernel_scale, 0.85))))
    long_v_half = max(15, int(round(36 * max(kernel_scale, 0.85))))
    long_h_half = max(13, int(round(28 * max(kernel_scale, 0.85))))
    bridged_half = ndimage.binary_closing(
        thin_half, structure=np.ones((long_v_half, short_half), dtype=bool)
    ) | ndimage.binary_closing(
        thin_half, structure=np.ones((short_half, long_h_half), dtype=bool)
    )
    filled_half = ndimage.binary_fill_holes(bridged_half)
    filled = np.repeat(np.repeat(filled_half, 2, axis=0), 2, axis=1)[
        :height, :width
    ]
    enc2 = ndimage.binary_opening(
        filled & (~bezel),
        structure=np.ones((5, 5), dtype=bool),
    )
    labels2, component_count2 = ndimage.label(enc2)
    stage2: list[
        tuple[np.ndarray, tuple[int, int, int, int], float, tuple[Any, ...]]
    ] = []
    if component_count2 > 0:
        for index, slices in enumerate(ndimage.find_objects(labels2), start=1):
            if slices is None:
                continue
            y_slice, x_slice = slices
            sx1, sy1 = int(x_slice.start), int(y_slice.start)
            sx2, sy2 = int(x_slice.stop), int(y_slice.stop)
            component = labels2[y_slice, x_slice] == index
            area_ratio = _passes_basic(component, sx1, sy1, sx2, sy2)
            if area_ratio is None:
                continue
            # Strict OOD perimeter-support guard: the ring immediately around
            # the interior must be mostly real dark-bezel pixels. Computed on a
            # small padded slice (for speed) instead of the whole frame.
            pad = 6
            py1 = max(0, sy1 - pad)
            py2 = min(height, sy2 + pad)
            px1 = max(0, sx1 - pad)
            px2 = min(width, sx2 + pad)
            full_comp_mask = np.zeros((py2 - py1, px2 - px1), dtype=bool)
            full_comp_mask[
                sy1 - py1 : sy1 - py1 + (sy2 - sy1),
                sx1 - px1 : sx1 - px1 + (sx2 - sx1),
            ] = component
            ring = ndimage.binary_dilation(
                full_comp_mask, structure=np.ones((7, 7), dtype=bool)
            ) & (~full_comp_mask)
            bezel_slice = bezel[py1:py2, px1:px2]
            ring_total = float(ring.sum())
            support = (
                float((ring & bezel_slice).sum()) / ring_total
                if ring_total > 0.0
                else 0.0
            )
            if support < 0.55:
                continue
            metrics = _metrics_with_absolute_center(component, sx1, sy1)
            if metrics is None:
                continue
            if metrics[0] < min(min_rect_fill, 0.80):
                continue
            if metrics[1] < max(min_corner_fill, 0.45):
                continue
            stage2.append((component, (sx1, sy1, sx2, sy2), area_ratio, metrics))
    if stage2:
        return stage2, 2
    return [], 0


def detect_bezel_framed_screens(
    image_rgb: Image.Image,
    *,
    _workspace: Any | None = None,
    allow_stage2: bool = True,
) -> list[DetectedBox]:
    """Find phone/tablet screens enclosed by a dark bezel ring regardless of wallpaper color."""
    workspace = _workspace
    if workspace is None:
        workspace = _prepare_screen_workspace(image_rgb)
    if workspace is None:
        return []
    width, height, scale, small, gray, sat = workspace
    small_height, small_width = small.shape[:2]
    frame_area = float(small_width * small_height)
    if frame_area < 1.0:
        return []
    candidates, _stage = _find_bezel_enclosed_components(
        gray,
        sat,
        min_area_ratio=0.06,
        max_area_ratio=0.85,
        min_rect_fill=0.85,
        min_corner_fill=0.45,
        max_touches=2,
        min_box_side=45,
        allow_stage2=allow_stage2,
    )
    proposals: list[DetectedBox] = []
    for component, (sx1, sy1, sx2, sy2), area_ratio, _metrics in candidates:
        box_width, box_height = sx2 - sx1, sy2 - sy1
        if float(small[sy1:sy2, sx1:sx2][component].std()) < 18.0:
            continue
        pad_x = box_width * 0.03
        pad_y = box_height * 0.03
        ox1 = int(round((sx1 - pad_x) / scale))
        oy1 = int(round((sy1 - pad_y) / scale))
        ox2 = int(round((sx2 + pad_x) / scale))
        oy2 = int(round((sy2 + pad_y) / scale))
        ox1, ox2 = max(0, min(width, ox1)), max(0, min(width, ox2))
        oy1, oy2 = max(0, min(height, oy1)), max(0, min(height, oy2))
        if ox2 <= ox1 or oy2 <= oy1:
            continue
        proposals.append(
            DetectedBox(
                (ox1, oy1, ox2, oy2),
                float(0.82 + 0.14 * area_ratio),
                "screen",
                "cell phone",
            )
        )
    return nms_boxes(proposals, 0.45)


def _detect_all_screens(image_rgb: Image.Image) -> list[DetectedBox]:
    """Run bright, dark and bezel screen detectors on one shared workspace.

    Building the downscaled/gray/saturation workspace once eliminates the
    duplicated image resizes across the three detectors. Stage-2 bezel
    thumb-bridging is only attempted when bright/dark already found nothing,
    since it cannot add a better box when a phone screen is already detected.
    """
    ws = _prepare_screen_workspace(image_rgb)
    if ws is None:
        return []
    try:
        bright = detect_bright_screens(image_rgb, _workspace=ws)
    except TypeError:
        bright = detect_bright_screens(image_rgb)
    try:
        dark = detect_dark_screens(image_rgb, _workspace=ws)
    except TypeError:
        dark = detect_dark_screens(image_rgb)
    try:
        bezel = detect_bezel_framed_screens(
            image_rgb, _workspace=ws, allow_stage2=not bool(bright or dark)
        )
    except TypeError:
        bezel = detect_bezel_framed_screens(image_rgb)
    return nms_boxes([*bright, *dark, *bezel], 0.45)


def _split_touching_component(
    mask: np.ndarray, x_off: int, y_off: int, screen_area: float, depth: int = 0
) -> list[tuple[int, int, int, int]]:
    """Recursively cut a merged sticker blob at its thinnest 1D projection waist."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return []
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    box_width, box_height = x2 - x1, y2 - y1
    if box_width <= 0 or box_height <= 0:
        return []
    area_ratio = float(mask.sum()) / screen_area if screen_area > 0 else 0.0
    elongated = box_width / box_height > 1.55 or box_height / box_width > 1.55
    if depth < 2 and area_ratio > 0.025 and elongated:
        horizontal = box_width >= box_height
        sub_mask = mask[y1:y2, x1:x2]
        if horizontal:
            projection = sub_mask.sum(axis=0).astype(np.float32)
        else:
            projection = sub_mask.sum(axis=1).astype(np.float32)
        extent = box_width if horizontal else box_height
        low, high = int(extent * 0.25), int(extent * 0.75)
        window = projection[low:high]
        if window.size and float(window.min()) < 0.42 * float(window.max()):
            cut = low + int(np.argmin(window))
            first = mask.copy()
            second = mask.copy()
            if horizontal:
                cut += x1
                first[:, cut:] = False
                second[:, :cut] = False
            else:
                cut += y1
                first[cut:, :] = False
                second[:cut, :] = False
            pieces = _split_touching_component(
                first, x_off, y_off, screen_area, depth + 1
            ) + _split_touching_component(second, x_off, y_off, screen_area, depth + 1)
            if pieces:
                return pieces
    return [(x1 + x_off, y1 + y_off, x2 + x_off, y2 + y_off)]


def _oriented_screen_split_core(
    crop: np.ndarray,
    origin: tuple[int, int],
    label: str,
    max_sub_boxes: int,
    *,
    scale: float = 1.0,
) -> list[DetectedBox]:
    """Extract stickers from a PCA-oriented bright screen interior."""
    crop_height, crop_width = crop.shape[:2]
    if crop_height < 8 or crop_width < 8:
        return []
    gray = crop.mean(axis=2)
    sat = crop.max(axis=2) - crop.min(axis=2)
    p70 = float(np.percentile(gray, 70))
    bg_lum = max(155.0, min(215.0, p70 - 20.0))
    dark_bezel = gray < 85.0
    screen_seed = (gray >= bg_lum) & (sat <= 58.0) & (~dark_bezel)
    screen_seed = ndimage.binary_fill_holes(screen_seed)
    screen_seed = (
        ndimage.binary_closing(screen_seed, structure=np.ones((5, 5), dtype=bool))
        & (~dark_bezel)
    )
    screen_seed = ndimage.binary_fill_holes(screen_seed)
    labels, component_count = ndimage.label(screen_seed)
    if component_count == 0:
        return []
    sizes = ndimage.sum(screen_seed, labels, index=np.arange(1, component_count + 1))
    screen_mask = labels == (int(np.argmax(sizes)) + 1)
    screen_area = float(screen_mask.sum())
    if screen_area < 0.18 * crop_width * crop_height:
        return []
    ys_m, xs_m = np.nonzero(screen_mask)
    points = np.column_stack((xs_m, ys_m)).astype(np.float32)
    center = points.mean(axis=0)
    centered = points - center
    covariance = centered.T @ centered / max(1.0, float(points.shape[0]))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    u_axis = eigenvectors[:, int(np.argmax(eigenvalues))]
    v_axis = np.array([-u_axis[1], u_axis[0]], dtype=np.float32)
    proj_u = centered @ u_axis
    proj_v = centered @ v_axis
    u_min, u_max = (float(value) for value in np.percentile(proj_u, [0.5, 99.5]))
    v_min, v_max = (float(value) for value in np.percentile(proj_v, [0.5, 99.5]))
    u_pad = (u_max - u_min) * 0.015
    v_pad = (v_max - v_min) * 0.015
    u_min, u_max = u_min + u_pad, u_max - u_pad
    v_min, v_max = v_min + v_pad, v_max - v_pad
    ys_all, xs_all = np.mgrid[0:crop_height, 0:crop_width]
    rel_x = xs_all.astype(np.float32) - center[0]
    rel_y = ys_all.astype(np.float32) - center[1]
    proj_u_all = rel_x * u_axis[0] + rel_y * u_axis[1]
    proj_v_all = rel_x * v_axis[0] + rel_y * v_axis[1]
    oriented_rect = (
        (proj_u_all >= u_min)
        & (proj_u_all <= u_max)
        & (proj_v_all >= v_min)
        & (proj_v_all <= v_max)
    )
    # Only exclude dark neutral pixels near the *outer rim* of the oriented
    # rectangle (the phone bezel). Dark Pokémon inside a white screen (e.g.
    # Umbreon) sit in the inner core and must be preserved.
    rim_px = max(3, int(round(min(crop_width, crop_height) * 0.045)))
    inner_core = ndimage.binary_erosion(
        oriented_rect,
        structure=np.ones((rim_px * 2 + 1, rim_px * 2 + 1), dtype=bool),
    )
    if not inner_core.any():
        inner_core = oriented_rect
    screen_interior = oriented_rect & (
        ~(dark_bezel & (sat < 25.0) & (~inner_core))
    )
    # Percentile the oriented rectangle, not the crop: a tilted phone leaves
    # plenty of dark desk/background around it that would drag p50 downwards
    # and let sticker pixels leak into the local-background estimate.
    p50 = float(
        np.percentile(gray[oriented_rect], 50)
        if oriented_rect.any()
        else np.percentile(gray, 50)
    )
    backdrop = screen_mask & oriented_rect & (gray >= p50)
    bg_pixels = crop[backdrop]
    if bg_pixels.size == 0:
        fallback_pixels = crop[screen_interior] if screen_interior.any() else crop
        bg_pixels = fallback_pixels.reshape(-1, 3)
    bg_med = np.median(bg_pixels, axis=0)
    local_bg = crop.copy()
    # Keep only the bright screen backdrop and overwrite stickers/bezel with
    # the background median: the subsequent wide blur then yields a smooth
    # local screen background instead of smearing icons into their neighbours.
    local_bg[~backdrop] = bg_med
    sigma = max(10.0, min(crop_width, crop_height) * 0.08)
    for channel in range(3):
        local_bg[:, :, channel] = ndimage.gaussian_filter(
            local_bg[:, :, channel], sigma=sigma
        )
    foreground = screen_interior & (
        np.linalg.norm(crop - local_bg, axis=2) > 34.0
    )
    foreground = ndimage.binary_opening(
        foreground, structure=np.ones((3, 3), dtype=bool)
    )
    foreground = ndimage.binary_closing(
        foreground, structure=np.ones((5, 5), dtype=bool)
    )
    foreground = ndimage.binary_fill_holes(foreground)
    component_labels, _ = ndimage.label(foreground)
    origin_x, origin_y = origin
    proposals: list[DetectedBox] = []
    for index, slices in enumerate(ndimage.find_objects(component_labels), start=1):
        if slices is None:
            continue
        y_slice, x_slice = slices
        sx1, sy1 = int(x_slice.start), int(y_slice.start)
        sx2, sy2 = int(x_slice.stop), int(y_slice.stop)
        box_width, box_height = sx2 - sx1, sy2 - sy1
        if box_width < 14 or box_height < 14:
            continue
        component = component_labels[y_slice, x_slice] == index
        component_area = float(component.sum())
        area_ratio = component_area / screen_area
        if not 0.006 <= area_ratio <= 0.38:
            continue
        if max(box_width / box_height, box_height / box_width) > 3.2:
            continue
        mean_gray = float(gray[y_slice, x_slice][component].mean())
        mean_sat = float(sat[y_slice, x_slice][component].mean())
        if sy1 < crop_height * 0.14 and mean_gray < 55.0 and mean_sat < 20.0:
            continue
        for px1, py1, px2, py2 in _split_touching_component(
            component, sx1, sy1, screen_area
        ):
            if px2 - px1 < 10 or py2 - py1 < 10:
                continue
            proposals.append(
                DetectedBox(
                    (origin_x + px1, origin_y + py1, origin_x + px2, origin_y + py2),
                    float(0.85 + area_ratio),
                    "sub_split",
                    f"{label}:item",
                )
            )
    return nms_boxes(proposals, 0.40)[:max_sub_boxes]



def _dark_screen_split_core(
    crop: np.ndarray,
    origin: tuple[int, int],
    label: str,
    max_sub_boxes: int,
    *,
    scale: float = 1.0,
) -> list[DetectedBox]:
    """Extract bright icons from a dark, low-saturation screen interior."""
    crop_height, crop_width = crop.shape[:2]
    if crop_height < 8 or crop_width < 8:
        return []
    gray = crop.mean(axis=2)
    sat = crop.max(axis=2) - crop.min(axis=2)
    dark_seed = (gray <= 72.0) & (sat <= 45.0)
    screen_seed = ndimage.binary_fill_holes(dark_seed)
    screen_seed = ndimage.binary_closing(
        screen_seed, structure=np.ones((5, 5), dtype=bool)
    )
    screen_seed = ndimage.binary_fill_holes(screen_seed)
    labels, component_count = ndimage.label(screen_seed)
    if component_count == 0:
        return []
    sizes = ndimage.sum(
        screen_seed, labels, index=np.arange(1, component_count + 1)
    )
    screen_mask = labels == (int(np.argmax(sizes)) + 1)
    screen_area = float(screen_mask.sum())
    if screen_area < 0.20 * crop_width * crop_height:
        return []
    erode_size = max(2, int(round(min(crop_width, crop_height) * 0.025)))
    interior = ndimage.binary_erosion(
        screen_mask, structure=np.ones((erode_size, erode_size), dtype=bool)
    )
    if float(interior.sum()) < 0.15 * crop_width * crop_height:
        interior = screen_mask
    bg_pix = crop[interior & dark_seed]
    if bg_pix.size == 0:
        return []
    bg_med = np.median(bg_pix, axis=0)
    fg = interior & (np.linalg.norm(crop - bg_med, axis=2) > 42.0)
    fg = ndimage.binary_opening(fg, structure=np.ones((3, 3), dtype=bool))
    fg = ndimage.binary_closing(fg, structure=np.ones((5, 5), dtype=bool))
    fg = ndimage.binary_fill_holes(fg)
    component_labels, _ = ndimage.label(fg)
    origin_x, origin_y = origin
    proposals: list[DetectedBox] = []
    for index, slices in enumerate(ndimage.find_objects(component_labels), start=1):
        if slices is None:
            continue
        y_slice, x_slice = slices
        sx1, sy1 = int(x_slice.start), int(y_slice.start)
        sx2, sy2 = int(x_slice.stop), int(y_slice.stop)
        box_width, box_height = sx2 - sx1, sy2 - sy1
        if box_width < 14 or box_height < 14:
            continue
        component = component_labels[y_slice, x_slice] == index
        component_area = float(component.sum())
        area_ratio = component_area / screen_area
        if not 0.005 <= area_ratio <= 0.35:
            continue
        if max(box_width / box_height, box_height / box_width) > 3.2:
            continue
        for px1, py1, px2, py2 in _split_touching_component(
            component, sx1, sy1, screen_area
        ):
            if px2 - px1 < 10 or py2 - py1 < 10:
                continue
            proposals.append(
                DetectedBox(
                    (origin_x + px1, origin_y + py1, origin_x + px2, origin_y + py2),
                    float(0.85 + area_ratio),
                    "sub_split",
                    f"{label}:item",
                )
            )
    return nms_boxes(proposals, 0.40)[:max_sub_boxes]

def _edge_collage_split_core(
    crop: np.ndarray,
    origin: tuple[int, int],
    label: str,
    max_sub_boxes: int,
    *,
    scale: float = 1.0,
) -> list[DetectedBox]:
    """Split a colored/gradient/illustrated multi-Pokémon phone screen.

    Two regimes: (a) a *verified* dark-bezel interior where a PCA-oriented
    rectangle is probed and the pattern-resistant interior thresholds plus a
    PCA-aligned tile grid are used; (b) a bezel-less crop where the classic
    5%-inset local-background + Sobel pass runs with **no** blind grid fallback
    so TCG cards / white-canvas cartoons stay intact as one subject.
    """
    crop_height, crop_width = crop.shape[:2]
    if crop_height < 8 or crop_width < 8:
        return []
    origin_x, origin_y = origin
    crop_area = float(crop_height * crop_width)
    crop_rgb = crop[:, :, :3].astype(np.float32)

    # Probe for a verified dark-bezel interior on the whole crop. This now also
    # bridges skin-coloured thumb gaps along the bezel rails (Stage 2), so a
    # thumb-broken tilted pastel phone still yields a clean PCA-aligned grid.
    full_gray = crop_rgb.mean(axis=2)
    full_sat = crop_rgb.max(axis=2) - crop_rgb.min(axis=2)
    bezel_candidates, _bezel_stage = _find_bezel_enclosed_components(
        full_gray,
        full_sat,
        min_area_ratio=0.28,
        max_area_ratio=0.98,
        min_rect_fill=0.84,
        min_corner_fill=0.42,
        max_touches=4,
        min_box_side=24,
    )
    has_verified_bezel = False
    metrics = None
    largest_comp = np.zeros_like(full_gray, dtype=bool)
    if bezel_candidates:
        best_comp, best_bbox, _best_ratio, best_metrics = max(
            bezel_candidates, key=lambda candidate: candidate[2]
        )
        bcx1, bcy1, bcx2, bcy2 = best_bbox
        largest_comp[bcy1:bcy2, bcx1:bcx2] = best_comp
        metrics = best_metrics
        has_verified_bezel = True

    if has_verified_bezel:
        erode_px = max(2, int(round(min(crop_height, crop_width) * 0.03)))
        erode_struct = np.ones(
            (2 * erode_px + 1, 2 * erode_px + 1), dtype=bool
        )
        eroded_interior = ndimage.binary_erosion(
            largest_comp, structure=erode_struct
        )
        if float(eroded_interior.sum()) < 0.15 * crop_area:
            eroded_interior = largest_comp
        sigma = max(12.0, min(crop_width, crop_height) * 0.12)
        local_bg = np.empty_like(crop_rgb)
        for channel in range(3):
            local_bg[:, :, channel] = ndimage.gaussian_filter(
                crop_rgb[:, :, channel], sigma=sigma
            )
        color_dev = np.linalg.norm(crop_rgb - local_bg, axis=2)
        gray = crop_rgb.mean(axis=2)
        sobel_x = ndimage.sobel(gray, axis=1)
        sobel_y = ndimage.sobel(gray, axis=0)
        edge_mag = ndimage.gaussian_filter(np.hypot(sobel_x, sobel_y), sigma=1.6)
        int_color = color_dev[eroded_interior]
        int_edge = edge_mag[eroded_interior]
        if int_color.size == 0 or int_edge.size == 0:
            return []
        color_thresh = max(22.0, float(np.percentile(int_color, 64)))
        edge_thresh = float(int_edge.mean() + 0.65 * int_edge.std())
        fg = eroded_interior & (
            (color_dev > color_thresh) | (edge_mag > edge_thresh)
        )
        fg = ndimage.binary_opening(fg, structure=np.ones((3, 3), dtype=bool))
        fg = ndimage.binary_closing(fg, structure=np.ones((5, 5), dtype=bool))
        fg = ndimage.binary_fill_holes(fg)
        component_labels, _ = ndimage.label(fg)
        int_ys, int_xs = np.nonzero(eroded_interior)
        interior_w = int(int_xs.max() - int_xs.min() + 1)
        interior_h = int(int_ys.max() - int_ys.min() + 1)
        interior_area = float(eroded_interior.sum())
        proposals: list[DetectedBox] = []
        for index, slices in enumerate(
            ndimage.find_objects(component_labels), start=1
        ):
            if slices is None:
                continue
            y_slice, x_slice = slices
            sx1, sy1 = int(x_slice.start), int(y_slice.start)
            sx2, sy2 = int(x_slice.stop), int(y_slice.stop)
            bw, bh = sx2 - sx1, sy2 - sy1
            if bw < 16 or bh < 16:
                continue
            if max(bw / bh, bh / bw) > 2.6:
                continue
            if bw > 0.72 * interior_w or bh > 0.72 * interior_h:
                continue
            component = component_labels[y_slice, x_slice] == index
            comp_area = float(component.sum())
            area_ratio = (
                comp_area / interior_area if interior_area > 0 else 0.0
            )
            if area_ratio > 0.26 or area_ratio < 0.012:
                continue
            for px1, py1, px2, py2 in _split_touching_component(
                component, sx1, sy1, interior_area
            ):
                pw, ph = px2 - px1, py2 - py1
                if pw < 10 or ph < 10:
                    continue
                if max(pw / ph, ph / pw) > 2.6:
                    continue
                if pw > 0.72 * interior_w or ph > 0.72 * interior_h:
                    continue
                proposals.append(
                    DetectedBox(
                        (
                            origin_x + px1,
                            origin_y + py1,
                            origin_x + px2,
                            origin_y + py2,
                        ),
                        float(0.86),
                        "sub_split",
                        f"{label}:item",
                    )
                )
        proposals = nms_boxes(proposals, 0.40)
        if len(proposals) < 7:
            center = metrics[2]
            axes = metrics[3]
            u_axis = axes[0]
            v_axis = axes[1]
            u_min, u_max = metrics[4], metrics[5]
            v_min, v_max = metrics[6], metrics[7]
            u_span = u_max - u_min
            v_span = v_max - v_min
            if min(u_span, v_span) >= 160.0 * scale:
                rows, cols = 3, 3
            else:
                rows, cols = 2, 2
            pad_u = 0.03 * u_span
            pad_v = 0.03 * v_span
            u_lo, u_hi = u_min + pad_u, u_max - pad_u
            v_lo, v_hi = v_min + pad_v, v_max - pad_v
            # cols must span the more-horizontal axis, rows the more-vertical.
            if abs(u_axis[1]) >= abs(v_axis[1]):
                row_axis, row_lo, row_hi = u_axis, u_lo, u_hi
                col_axis, col_lo, col_hi = v_axis, v_lo, v_hi
            else:
                row_axis, row_lo, row_hi = v_axis, v_lo, v_hi
                col_axis, col_lo, col_hi = u_axis, u_lo, u_hi
            grid: list[DetectedBox] = []
            for row in range(rows):
                r0 = row_lo + (row_hi - row_lo) * row / rows
                r1 = row_lo + (row_hi - row_lo) * (row + 1) / rows
                for col in range(cols):
                    c0 = col_lo + (col_hi - col_lo) * col / cols
                    c1 = col_lo + (col_hi - col_lo) * (col + 1) / cols
                    xs_pt = []
                    ys_pt = []
                    for r_val, c_val in ((r0, c0), (r0, c1), (r1, c0), (r1, c1)):
                        pt = center + r_val * row_axis + c_val * col_axis
                        xs_pt.append(float(pt[0]))
                        ys_pt.append(float(pt[1]))
                    gx1 = int(np.clip(np.floor(min(xs_pt)), 0, crop_width))
                    gx2 = int(np.clip(np.ceil(max(xs_pt)), 0, crop_width))
                    gy1 = int(np.clip(np.floor(min(ys_pt)), 0, crop_height))
                    gy2 = int(np.clip(np.ceil(max(ys_pt)), 0, crop_height))
                    if gx2 - gx1 < 10 or gy2 - gy1 < 10:
                        continue
                    grid.append(
                        DetectedBox(
                            (
                                origin_x + gx1,
                                origin_y + gy1,
                                origin_x + gx2,
                                origin_y + gy2,
                            ),
                            0.84,
                            "sub_split",
                            f"{label}:item",
                        )
                    )
            if grid:
                return nms_boxes(grid, 0.40)[:max_sub_boxes]
        return nms_boxes(proposals, 0.40)[:max_sub_boxes]

    # No verified dark bezel: classic 5%-inset local-background + Sobel pass.
    inset_x = max(1, int(round(crop_width * 0.05)))
    inset_y = max(1, int(round(crop_height * 0.05)))
    ix1 = min(crop_width - 1, inset_x)
    iy1 = min(crop_height - 1, inset_y)
    ix2 = max(ix1 + 1, crop_width - inset_x)
    iy2 = max(iy1 + 1, crop_height - inset_y)
    arr = crop[iy1:iy2, ix1:ix2, :3].astype(np.float32)
    rh, rw = arr.shape[:2]
    if rh < 16 or rw < 16:
        return []
    region_area = float(rw * rh)
    sigma = max(12.0, min(rw, rh) * 0.12)
    local_bg = np.empty_like(arr)
    for channel in range(3):
        local_bg[:, :, channel] = ndimage.gaussian_filter(
            arr[:, :, channel], sigma=sigma
        )
    color_dev = np.linalg.norm(arr - local_bg, axis=2)
    gray = arr.mean(axis=2)
    sobel_x = ndimage.sobel(gray, axis=1)
    sobel_y = ndimage.sobel(gray, axis=0)
    edge_mag = ndimage.gaussian_filter(np.hypot(sobel_x, sobel_y), sigma=1.6)
    color_thresh = max(22.0, float(np.percentile(color_dev, 64)))
    edge_thresh = float(edge_mag.mean() + 0.65 * edge_mag.std())
    fg = (color_dev > color_thresh) | (edge_mag > edge_thresh)
    fg = ndimage.binary_opening(fg, structure=np.ones((3, 3), dtype=bool))
    fg = ndimage.binary_closing(fg, structure=np.ones((5, 5), dtype=bool))
    fg = ndimage.binary_fill_holes(fg)
    component_labels, _ = ndimage.label(fg)
    proposals = []
    for index, slices in enumerate(
        ndimage.find_objects(component_labels), start=1
    ):
        if slices is None:
            continue
        y_slice, x_slice = slices
        sx1, sy1 = int(x_slice.start), int(y_slice.start)
        sx2, sy2 = int(x_slice.stop), int(y_slice.stop)
        box_width, box_height = sx2 - sx1, sy2 - sy1
        if box_width < 16 or box_height < 16:
            continue
        component = component_labels[y_slice, x_slice] == index
        component_area = float(component.sum())
        area_ratio = component_area / region_area
        if area_ratio < 0.010 or area_ratio > 0.28:
            continue
        if max(box_width / box_height, box_height / box_width) > 2.6:
            continue
        for px1, py1, px2, py2 in _split_touching_component(
            component, sx1, sy1, region_area
        ):
            if px2 - px1 < 10 or py2 - py1 < 10:
                continue
            proposals.append(
                DetectedBox(
                    (
                        origin_x + ix1 + px1,
                        origin_y + iy1 + py1,
                        origin_x + ix1 + px2,
                        origin_y + iy1 + py2,
                    ),
                    float(0.84 + area_ratio),
                    "sub_split",
                    f"{label}:item",
                )
            )
    if len(proposals) < 2:
        return []
    return nms_boxes(proposals, 0.40)[:max_sub_boxes]



def _run_split_at_scale(
    split_fn: Any,
    crop: np.ndarray,
    origin: tuple[int, int],
    label: str,
    max_sub_boxes: int,
    **kwargs: Any,
) -> list[DetectedBox]:
    """Run a screen-split pass at <=360px, then map sub-boxes back to the crop.

    Large crops are bilinearly downscaled to a 360px longest side (a ~4x
    speedup for high-resolution uploads/webcam frames), the split algorithm
    runs at origin ``(0, 0)``, and every emitted sub-box is projected back to
    the original crop coordinate system and clamped to the crop bounds.
    """
    crop_height, crop_width = crop.shape[:2]
    longest = max(crop_height, crop_width)
    if longest <= 360:
        return split_fn(crop, origin, label, max_sub_boxes, scale=1.0, **kwargs)
    scale = 360.0 / float(longest)
    new_w = max(1, int(round(crop_width * scale)))
    new_h = max(1, int(round(crop_height * scale)))
    resized = np.asarray(
        Image.fromarray(np.clip(crop, 0, 255).astype(np.uint8)).resize(
            (new_w, new_h), Image.BILINEAR
        ),
        dtype=np.float32,
    )
    origin_x, origin_y = origin
    inner = split_fn(resized, (0, 0), label, max_sub_boxes, scale=scale, **kwargs)
    scaled: list[DetectedBox] = []
    for box in inner:
        bx1, by1, bx2, by2 = box.bbox
        ox1 = origin_x + int(round(bx1 / scale))
        oy1 = origin_y + int(round(by1 / scale))
        ox2 = origin_x + int(round(bx2 / scale))
        oy2 = origin_y + int(round(by2 / scale))
        ox1 = max(origin_x, min(origin_x + crop_width, ox1))
        ox2 = max(origin_x, min(origin_x + crop_width, ox2))
        oy1 = max(origin_y, min(origin_y + crop_height, oy1))
        oy2 = max(origin_y, min(origin_y + crop_height, oy2))
        if ox2 <= ox1 or oy2 <= oy1:
            continue
        scaled.append(
            DetectedBox((ox1, oy1, ox2, oy2), box.score, box.source, box.label)
        )
    return scaled


def _oriented_screen_split(
    crop: np.ndarray,
    origin: tuple[int, int],
    label: str,
    max_sub_boxes: int,
) -> list[DetectedBox]:
    """PCA-oriented bright-screen sticker split at <=360px for speed."""
    return _run_split_at_scale(
        _oriented_screen_split_core, crop, origin, label, max_sub_boxes
    )


def _dark_screen_split(
    crop: np.ndarray,
    origin: tuple[int, int],
    label: str,
    max_sub_boxes: int,
) -> list[DetectedBox]:
    """Dark-mode screen icon split at <=360px for speed."""
    return _run_split_at_scale(
        _dark_screen_split_core, crop, origin, label, max_sub_boxes
    )


def _edge_collage_split(
    crop: np.ndarray,
    origin: tuple[int, int],
    label: str,
    max_sub_boxes: int,
) -> list[DetectedBox]:
    """Colored/gradient/illustrated screen split at <=360px for speed."""
    return _run_split_at_scale(
        _edge_collage_split_core, crop, origin, label, max_sub_boxes
    )


def split_container_subjects(
    image_rgb: Image.Image,
    container_box: DetectedBox,
    *,
    max_sub_boxes: int = 16,
) -> list[DetectedBox]:
    """Split a phone-screen, book, TV, or laptop container into tight icon boxes."""
    if max_sub_boxes < 1:
        raise ValueError("max_sub_boxes must be positive.")
    image = image_rgb.convert("RGB")
    x1, y1, x2, y2 = container_box.bbox
    x1, x2 = max(0, min(image.width, x1)), max(0, min(image.width, x2))
    y1, y2 = max(0, min(image.height, y1)), max(0, min(image.height, y2))
    container_width = x2 - x1
    container_height = y2 - y1
    if container_width < 3 or container_height < 3:
        return []
    # Prefer the PCA-oriented screen interior: it tolerates tilted phones and
    # stickers that touch the dark bezel, where the axis-aligned pass fails.
    crop = np.asarray(image.crop((x1, y1, x2, y2)), dtype=np.float32)
    if crop.ndim == 3 and crop.shape[2] >= 3:
        crop = crop[:, :, :3]
        oriented_boxes = _oriented_screen_split(
            crop, (x1, y1), container_box.label, max_sub_boxes
        )
        container_area = float(max(1, container_width * container_height))
        oriented_clean = bool(oriented_boxes) and all(
            (b.bbox[2] - b.bbox[0]) <= 0.65 * container_width
            and (b.bbox[3] - b.bbox[1]) <= 0.65 * container_height
            and ((b.bbox[2] - b.bbox[0]) * (b.bbox[3] - b.bbox[1])) / container_area <= 0.28
            for b in oriented_boxes
        )
        if len(oriented_boxes) >= 2 and oriented_clean:
            return nms_boxes(oriented_boxes, 0.40)[:max_sub_boxes]
        dark_boxes = _dark_screen_split(
            crop, (x1, y1), container_box.label, max_sub_boxes
        )
        if len(dark_boxes) >= 2:
            return nms_boxes(dark_boxes, 0.40)[:max_sub_boxes]
        edge_boxes = _edge_collage_split(
            crop, (x1, y1), container_box.label, max_sub_boxes
        )
        if len(edge_boxes) < 4:
            edge_pad = max(14, int(round(min(container_width, container_height) * 0.05)))
            ex1 = max(0, x1 - edge_pad)
            ey1 = max(0, y1 - edge_pad)
            ex2 = min(image.width, x2 + edge_pad)
            ey2 = min(image.height, y2 + edge_pad)
            edge_crop = np.asarray(image.crop((ex1, ey1, ex2, ey2)), dtype=np.float32)[:, :, :3]
            padded_edge_boxes = _edge_collage_split(
                edge_crop, (ex1, ey1), container_box.label, max_sub_boxes
            )
            if len(padded_edge_boxes) > len(edge_boxes):
                edge_boxes = padded_edge_boxes
        if len(edge_boxes) >= 2:
            return nms_boxes(edge_boxes, 0.40)[:max_sub_boxes]
        if len(oriented_boxes) >= 2:
            return nms_boxes(oriented_boxes, 0.40)[:max_sub_boxes]
    inset_x = max(1, int(round(container_width * 0.03)))
    inset_y = max(1, int(round(container_height * 0.03)))
    ix1 = min(x2 - 1, x1 + inset_x)
    iy1 = min(y2 - 1, y1 + inset_y)
    ix2 = max(ix1 + 1, x2 - inset_x)
    iy2 = max(iy1 + 1, y2 - inset_y)
    ix2, iy2 = min(image.width, ix2), min(image.height, iy2)
    if ix2 <= ix1 or iy2 <= iy1:
        return []

    region = np.asarray(image.crop((ix1, iy1, ix2, iy2)), dtype=np.float32)
    if region.ndim != 3 or region.shape[2] < 3:
        return []
    red = region[:, :, 0]
    green = region[:, :, 1]
    blue = region[:, :, 2]
    gray = region.mean(axis=2)
    bright_threshold = float(np.percentile(gray, 70))
    background_pixels = region[gray >= bright_threshold]
    if background_pixels.size == 0:
        background_pixels = region.reshape(-1, 3)
    background_color = np.median(background_pixels, axis=0)
    color_distance = np.linalg.norm(region[:, :, :3] - background_color, axis=2)
    foreground = color_distance > 36.0
    foreground = ndimage.binary_opening(
        foreground, structure=np.ones((3, 3), dtype=bool)
    )
    foreground = ndimage.binary_closing(
        foreground, structure=np.ones((5, 5), dtype=bool)
    )
    labels, _component_count = ndimage.label(foreground)
    region_area = float(region.shape[0] * region.shape[1])
    region_height, region_width = region.shape[:2]
    border_margin = 4
    proposals: list[DetectedBox] = []
    for component_index, slices in enumerate(ndimage.find_objects(labels), start=1):
        if slices is None:
            continue
        y_slice, x_slice = slices
        sx1, sy1 = int(x_slice.start), int(y_slice.start)
        sx2, sy2 = int(x_slice.stop), int(y_slice.stop)
        box_width, box_height = sx2 - sx1, sy2 - sy1
        if box_width <= 0 or box_height <= 0:
            continue
        component_mask = labels[y_slice, x_slice] == component_index
        component_area = int(component_mask.sum())
        area_ratio = component_area / region_area
        aspect_ratio = max(box_width / box_height, box_height / box_width)
        touches_border = (
            sx1 <= border_margin
            or sy1 <= border_margin
            or sx2 >= region_width - border_margin
            or sy2 >= region_height - border_margin
        )
        component_gray = gray[y_slice, x_slice][component_mask]
        mean_gray = float(component_gray.mean())
        component_red = red[y_slice, x_slice][component_mask]
        component_green = green[y_slice, x_slice][component_mask]
        component_blue = blue[y_slice, x_slice][component_mask]
        component_max = np.maximum(
            np.maximum(component_red, component_green), component_blue
        )
        component_min = np.minimum(
            np.minimum(component_red, component_green), component_blue
        )
        mean_saturation = float((component_max - component_min).mean())
        if touches_border:
            edge_area_valid = 0.010 <= area_ratio <= 0.36
            edge_not_bezel = mean_gray >= 75.0 or mean_saturation > 25.0
            if not edge_area_valid or aspect_ratio > 3.2 or not edge_not_bezel:
                continue
        elif area_ratio < 0.012 or area_ratio > 0.38 or aspect_ratio > 3.2:
            continue
        proposals.append(
            DetectedBox(
                (ix1 + sx1, iy1 + sy1, ix1 + sx2, iy1 + sy2),
                float(area_ratio),
                "sub_split",
                f"{container_box.label}:item",
            )
        )
    return nms_boxes(proposals, 0.40)[:max_sub_boxes]


class SubjectDetector:
    """Detect candidate subjects using SSD-Lite, saliency, or simple modes."""

    def __init__(
        self,
        detect_mode: str = "auto",
        *,
        pretrained: bool = True,
        device: str = "auto",
        max_subjects: int = 12,
        ssd_score_threshold: float = 0.22,
        exclude_person: bool = True,
        iou_threshold: float = 0.45,
    ) -> None:
        detect_mode = detect_mode.lower()
        if detect_mode not in {"auto", "saliency", "center_box", "full_frame"}:
            raise ValueError(
                "detect_mode must be 'auto', 'saliency', 'center_box', or 'full_frame'."
            )
        if max_subjects < 1:
            raise ValueError("max_subjects must be positive.")
        if not 0.0 <= ssd_score_threshold <= 1.0:
            raise ValueError("ssd_score_threshold must be in the range [0, 1].")
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be in the range [0, 1].")
        self.detect_mode = detect_mode
        self.pretrained = bool(pretrained)
        self.device = self._resolve_device(device)
        self.max_subjects = int(max_subjects)
        self.ssd_score_threshold = float(ssd_score_threshold)
        self.exclude_person = bool(exclude_person)
        self.iou_threshold = float(iou_threshold)
        self._ssd_model: torch.nn.Module | None = None
        self._ssd_weights: Any = None
        self._ssd_attempted = False
        self._ssd_lock = threading.Lock()

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        """Resolve auto as MPS, CUDA, then CPU without downloading anything."""
        normalized = device.lower()
        if normalized == "auto":
            if torch.backends.mps.is_available():
                return torch.device("mps")
            if torch.cuda.is_available():
                return torch.device("cuda")
            return torch.device("cpu")
        resolved = torch.device(device)
        if resolved.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available.")
        if resolved.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return resolved

    def detect(
        self,
        image: Image.Image,
        *,
        mode: str | None = None,
        max_subjects: int | None = None,
    ) -> list[DetectedBox]:
        """Return candidate subject boxes using the requested detection mode."""
        resolved_mode = (mode or self.detect_mode).lower()
        subject_limit = self.max_subjects if max_subjects is None else int(max_subjects)
        if subject_limit < 1:
            raise ValueError("max_subjects must be positive.")
        rgb = image.convert("RGB")
        width, height = rgb.size
        if resolved_mode == "center_box":
            return [self._center_box(width, height)]
        if resolved_mode == "full_frame":
            return [DetectedBox((0, 0, width, height), 1.0, "full_frame", "frame")]
        if resolved_mode == "saliency":
            return self._saliency_boxes(rgb, subject_limit, fallback=True)
        if resolved_mode == "auto":
            return self._auto_boxes(rgb, subject_limit)
        raise ValueError(f"Unsupported detect mode: {resolved_mode!r}.")

    @staticmethod
    def _center_box(width: int, height: int) -> DetectedBox:
        """Create a centered square covering 64% of the shorter image side."""
        side = max(1, int(round(0.64 * min(width, height))))
        left = (width - side) // 2
        top = (height - side) // 2
        return DetectedBox((left, top, left + side, top + side), 1.0, "center_box", "center")

    def _saliency_boxes(
        self, image: Image.Image, max_subjects: int, *, fallback: bool
    ) -> list[DetectedBox]:
        """Find salient foreground components using gradient + chromatic cues."""
        rgb_image = image.convert("RGB")
        original_width, original_height = rgb_image.size
        scale = 1.0
        if max(original_width, original_height) > 512:
            scale = 512.0 / max(original_width, original_height)
            work_image = rgb_image.resize(
                (
                    max(1, int(round(original_width * scale))),
                    max(1, int(round(original_height * scale))),
                ),
                Image.BILINEAR,
            )
        else:
            work_image = rgb_image
        work_width, work_height = work_image.size
        rgb_pixels = np.asarray(work_image, dtype=np.float32)
        frame_area = float(work_width * work_height)
        grayscale = np.asarray(work_image.convert("L"), dtype=np.float32) / 255.0

        # Cue 1: Sobel gradient edge mask (high-frequency foreground edges).
        gx = ndimage.sobel(grayscale, axis=1)
        gy = ndimage.sobel(grayscale, axis=0)
        magnitude = ndimage.gaussian_filter(np.hypot(gx, gy), sigma=2.0)
        threshold = float(magnitude.mean() + 0.7 * magnitude.std())
        fg_edge = magnitude > threshold
        fg_edge = ndimage.binary_closing(
            fg_edge, structure=np.ones((5, 5), dtype=bool), iterations=2
        )
        fg_edge = ndimage.binary_fill_holes(fg_edge)

        # Cue 2: Chromatic pop-out mask relative to the scene's median hue.
        sat = rgb_pixels.max(axis=2) - rgb_pixels.min(axis=2)
        bg_med = np.median(rgb_pixels.reshape(-1, 3), axis=0)
        pixel_chroma = rgb_pixels - rgb_pixels.mean(axis=2, keepdims=True)
        scene_chroma = bg_med - bg_med.mean()
        chroma_dist = np.linalg.norm(
            pixel_chroma - scene_chroma[None, None, :], axis=2
        )
        chroma_smooth = ndimage.gaussian_filter(chroma_dist, sigma=2.5)
        # Tightened chromatic cue: still finds small colorful toys next to
        # B&W window blinds, but cuts random bedroom wall clutter ~3x.
        chroma_thresh = max(32.0, float(np.percentile(chroma_smooth, 87)))
        fg_color = (chroma_smooth > chroma_thresh) & (sat >= 30.0)
        fg_color = ndimage.binary_closing(
            fg_color, structure=np.ones((5, 5), dtype=bool), iterations=2
        )
        fg_color = ndimage.binary_fill_holes(fg_color)
        fg_color = ndimage.binary_opening(
            fg_color, structure=np.ones((3, 3), dtype=bool)
        )

        # Cue 3: Weber-Fechner dark-region relative contrast. A dark subject on
        # a dark navy tile has weak absolute edge energy but strong contrast
        # relative to its local luminance, while a uniform dark monitor/bezel
        # produces no internal texture at all.
        local_luma = ndimage.gaussian_filter(grayscale, sigma=18.0)
        weber = magnitude / (local_luma + 0.14)
        dark_region = grayscale < 0.42
        weber_thresh = float(weber.mean() + 1.15 * weber.std())
        fg_weber = dark_region & (weber > weber_thresh)
        fg_weber = ndimage.binary_closing(
            fg_weber, structure=np.ones((5, 5), dtype=bool), iterations=2
        )
        fg_weber = ndimage.binary_fill_holes(fg_weber)
        fg_weber = ndimage.binary_opening(
            fg_weber, structure=np.ones((3, 3), dtype=bool)
        )

        def to_original_box(
            bbox: tuple[int, int, int, int],
        ) -> tuple[int, int, int, int] | None:
            if scale >= 1.0:
                return bbox
            ox1 = int(round(bbox[0] / scale))
            oy1 = int(round(bbox[1] / scale))
            ox2 = int(round(bbox[2] / scale))
            oy2 = int(round(bbox[3] / scale))
            ox1, ox2 = (
                max(0, min(original_width, ox1)),
                max(0, min(original_width, ox2)),
            )
            oy1, oy2 = (
                max(0, min(original_height, oy1)),
                max(0, min(original_height, oy2)),
            )
            if ox2 <= ox1 or oy2 <= oy1:
                return None
            return (ox1, oy1, ox2, oy2)

        proposals: list[tuple[DetectedBox, float]] = []
        for mask, energy_map, min_area in (
            (fg_edge, magnitude, 0.02),
            (fg_color, chroma_smooth, 0.014),
            (fg_weber, weber, 0.03),
        ):
            labels, component_count = ndimage.label(mask)
            if component_count == 0:
                continue
            objects = ndimage.find_objects(labels)
            for component_index, slices in enumerate(objects, start=1):
                if slices is None:
                    continue
                y_slice, x_slice = slices
                x1, y1 = int(x_slice.start), int(y_slice.start)
                x2, y2 = int(x_slice.stop), int(y_slice.stop)
                box_width, box_height = x2 - x1, y2 - y1
                if box_width <= 0 or box_height <= 0:
                    continue
                area = float(box_width * box_height)
                area_ratio = area / frame_area
                if area_ratio < min_area or area_ratio > 0.78:
                    continue
                is_weber_cue = mask is fg_weber
                region_rgb_std = float(rgb_pixels[y1:y2, x1:x2, :].std())
                if is_weber_cue and (area_ratio > 0.35 or region_rgb_std < 16.0):
                    # A dark-on-dark subject must still show internal RGB
                    # texture; a uniform dark monitor/bezel is flat and out.
                    continue
                touches_outer_border = (
                    x1 <= 6
                    or y1 <= 6
                    or x2 >= work_width - 6
                    or y2 >= work_height - 6
                )
                if touches_outer_border:
                    region = rgb_pixels[y1:y2, x1:x2, :]
                    saturation = region.max(axis=2) - region.min(axis=2)
                    if float(saturation.mean()) < 24.0:
                        if not (is_weber_cue and region_rgb_std >= 16.0):
                            continue
                component_mask = labels[y_slice, x_slice] == component_index
                energy = float(
                    energy_map[y_slice, x_slice][component_mask].sum()
                )
                candidates = [(x1, y1, x2, y2)]
                elongated = (
                    (
                        box_width / box_height > 1.85
                        or box_height / box_width > 1.85
                    )
                    and area_ratio > 0.08
                ) or (
                    (
                        box_width / box_height > 1.52
                        or box_height / box_width > 1.52
                    )
                    and area_ratio > 0.14
                )
                if elongated:
                    # Touching multi-plush shelves: cut the merged blob into
                    # individual toys at its thinnest projection waist.
                    pieces = _split_touching_component(
                        component_mask.copy(), x1, y1, frame_area, depth=0
                    )
                    if pieces:
                        candidates = pieces
                for px1, py1, px2, py2 in candidates:
                    if px2 - px1 < 4 or py2 - py1 < 4:
                        continue
                    mapped = to_original_box((px1, py1, px2, py2))
                    if mapped is None:
                        continue
                    piece_area_ratio = (
                        float((px2 - px1) * (py2 - py1)) / frame_area
                    )
                    proposals.append(
                        (
                            DetectedBox(
                                mapped,
                                energy,
                                "saliency",
                                "foreground",
                            ),
                            piece_area_ratio,
                        )
                    )
        if proposals:
            max_energy = max(proposal[0].score for proposal in proposals) or 1.0
            ranked = [
                DetectedBox(
                    box.bbox,
                    float(0.7 * area_ratio + 0.3 * box.score / max_energy),
                    box.source,
                    box.label,
                )
                for box, area_ratio in proposals
            ]
            selected = nms_boxes(ranked, self.iou_threshold)[:max_subjects]
            if selected:
                return selected
        return [self._center_box(image.width, image.height)] if fallback else []

    def _load_ssd_model(self) -> bool:
        """Lazily load pretrained SSD-Lite, returning False after any failure."""
        with self._ssd_lock:
            return self._load_ssd_model_locked()

    def _load_ssd_model_locked(self) -> bool:
        """Lock-held body of :meth:`_load_ssd_model`."""
        if self._ssd_attempted:
            return self._ssd_model is not None
        self._ssd_attempted = True
        if not self.pretrained:
            return False
        try:
            from torchvision.models.detection import (
                SSDLite320_MobileNet_V3_Large_Weights,
                ssdlite320_mobilenet_v3_large,
            )

            weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
            model = ssdlite320_mobilenet_v3_large(weights=weights)
            model.to(self.device).eval()
            self._ssd_model = model
            self._ssd_weights = weights
            return True
        except Exception:
            self._ssd_model = None
            self._ssd_weights = None
            return False

    def _detect_ssd(self, image: Image.Image) -> list[DetectedBox]:
        """Run SSD-Lite and retain acceptable non-person subject boxes."""
        # Torch modules are not safe to call concurrently from ThreadingHTTPServer
        # worker threads, so serialise load + inference behind one lock.
        with self._ssd_lock:
            return self._detect_ssd_locked(image)

    def _detect_ssd_locked(self, image: Image.Image) -> list[DetectedBox]:
        """Lock-held body of :meth:`_detect_ssd`."""
        if not self._load_ssd_model_locked() or self._ssd_model is None:
            return []
        tensor = vision_functional.to_tensor(image).to(self.device)
        try:
            with torch.inference_mode():
                prediction = self._ssd_model([tensor])[0]
        except Exception:
            return []
        frame_area = float(image.width * image.height)
        categories = []
        meta = getattr(self._ssd_weights, "meta", {})
        if isinstance(meta, dict):
            categories = meta.get("categories", [])
        boxes = prediction.get("boxes", torch.empty((0, 4))).detach().cpu().numpy()
        labels = prediction.get("labels", torch.empty((0,), dtype=torch.int64)).detach().cpu().numpy()
        scores = prediction.get("scores", torch.empty((0,))).detach().cpu().numpy()
        accepted: list[DetectedBox] = []
        for values, raw_label, raw_score in zip(boxes, labels, scores, strict=False):
            label = int(raw_label)
            score = float(raw_score)
            if score < self.ssd_score_threshold:
                continue
            if self.exclude_person and label == 1:
                continue
            x1, y1, x2, y2 = (
                int(round(float(value))) for value in values
            )
            x1, x2 = max(0, min(image.width, x1)), max(0, min(image.width, x2))
            y1, y2 = max(0, min(image.height, y1)), max(0, min(image.height, y2))
            if x2 <= x1 or y2 <= y1:
                continue
            area_ratio = (x2 - x1) * (y2 - y1) / frame_area
            if area_ratio < 0.02 or area_ratio > 0.88:
                continue
            label_name = (
                str(categories[label])
                if 0 <= label < len(categories)
                else str(label)
            )
            accepted.append(
                DetectedBox((x1, y1, x2, y2), score, "ssd", label_name)
            )
        return nms_boxes(accepted, self.iou_threshold)

    def _auto_boxes(self, image: Image.Image, max_subjects: int) -> list[DetectedBox]:
        """Merge bright-screen splits, SSD, and saliency proposals."""
        ssd_boxes = self._detect_ssd(image)
        # Single shared workspace + conditional Stage-2 skip: bright/dark/bezel
        # all reuse one downscale and skip wasted thumb-bridging when a phone
        # screen is already found.
        screen_boxes = _detect_all_screens(image)
        frame_area = float(image.width * image.height)
        sub_boxes: list[DetectedBox] = []
        container_fallbacks: list[DetectedBox] = []
        plain_boxes: list[DetectedBox] = []
        split_screens: list[DetectedBox] = []

        def split_subjects(container: DetectedBox) -> list[DetectedBox]:
            proposals = split_container_subjects(
                image, container, max_sub_boxes=max_subjects
            )
            return [box for box in proposals if box.source == "sub_split"]

        for screen_box in screen_boxes:
            splits = split_subjects(screen_box)
            if len(splits) >= 2:
                sub_boxes.extend(splits)
                split_screens.append(screen_box)
                container_fallbacks.append(
                    DetectedBox(
                        screen_box.bbox,
                        0.05,
                        screen_box.source,
                        f"{screen_box.label}:container",
                    )
                )
        for box in ssd_boxes:
            is_container = box.label.lower() in CONTAINER_LABELS
            box_area = (box.bbox[2] - box.bbox[0]) * (box.bbox[3] - box.bbox[1])
            if is_container and box_area / frame_area >= 0.04:
                overlaps_split_screen = any(
                    compute_iou(box.bbox, screen.bbox) >= 0.45
                    for screen in split_screens
                )
                if overlaps_split_screen:
                    # The screen pass already produced children for this parent.
                    continue
                splits = split_subjects(box)
                if len(splits) >= 2:
                    sub_boxes.extend(splits)
                    container_fallbacks.append(
                        DetectedBox(
                            box.bbox,
                            0.05,
                            box.source,
                            f"{box.label}:container",
                        )
                    )
                    continue
            plain_boxes.append(box)
        sub_boxes = nms_boxes(sub_boxes, 0.40)
        selected: list[DetectedBox] = [
            *sub_boxes,
            *container_fallbacks,
            *plain_boxes,
        ]
        center = self._center_box(image.width, image.height)
        if not sub_boxes and (
            not ssd_boxes
            or all(
                compute_iou(box.bbox, center.bbox) < 0.25 for box in ssd_boxes
            )
        ):
            # Close-up centred toys must never be missed because peripheral
            # clutter won the SSD/saliency battle.
            center_score = 0.35 if ssd_boxes else 1.0
            selected.append(
                DetectedBox(center.bbox, center_score, center.source, center.label)
            )
        saliency_boxes = self._saliency_boxes(
            image, max(max_subjects, self.max_subjects), fallback=False
        )
        for proposal in sorted(saliency_boxes, key=lambda box: box.score, reverse=True):
            def _suppresses(existing: DetectedBox) -> bool:
                existing_area = (existing.bbox[2] - existing.bbox[0]) * (
                    existing.bbox[3] - existing.bbox[1]
                )
                is_large_furniture = (
                    existing.source == "ssd"
                    and existing.label.lower() in FURNITURE_SURFACE_LABELS
                    and frame_area > 0.0
                    and existing_area / frame_area > 0.25
                )
                if is_large_furniture:
                    # A giant SSD "bed"/"couch"/"table" surface must never
                    # swallow the plushies sitting on top of it.
                    return False
                return (
                    compute_iou(proposal.bbox, existing.bbox) > 0.30
                    or _proposal_contained_in(proposal.bbox, existing.bbox) > 0.55
                )

            if not any(_suppresses(existing) for existing in selected):
                selected.append(proposal)

        # Residual uncovered-toy pass: when a big saliency blob spans several
        # side-by-side toys and SSD only covered its left portion, recover the
        # uncovered right-side toy that no existing box describes.
        non_furniture_ssd = [
            b
            for b in plain_boxes
            if b.source == "ssd"
            and not (
                b.label.lower() in FURNITURE_SURFACE_LABELS
                and (
                    (b.bbox[2] - b.bbox[0])
                    * (b.bbox[3] - b.bbox[1])
                    / frame_area
                )
                > 0.25
            )
        ]
        for prop in saliency_boxes:
            px1, py1, px2, py2 = prop.bbox
            prop_area = float((px2 - px1) * (py2 - py1))
            if frame_area <= 0 or prop_area / frame_area <= 0.15:
                continue
            covered_intervals: list[tuple[int, int]] = []
            for ssd in non_furniture_ssd:
                if (
                    _proposal_contained_in(ssd.bbox, prop.bbox) >= 0.50
                    or compute_iou(prop.bbox, ssd.bbox) >= 0.15
                ):
                    sx1 = max(px1, ssd.bbox[0])
                    sx2 = min(px2, ssd.bbox[2])
                    if sx2 > sx1:
                        covered_intervals.append((sx1, sx2))
            if not covered_intervals:
                continue
            covered_intervals.sort()
            merged: list[tuple[int, int]] = []
            for start_x, end_x in covered_intervals:
                if merged and start_x <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], end_x))
                else:
                    merged.append((start_x, end_x))
            residuals: list[tuple[int, int]] = []
            cursor = px1
            for start_x, end_x in merged:
                if start_x > cursor:
                    residuals.append((cursor, start_x))
                cursor = max(cursor, end_x)
            if cursor < px2:
                residuals.append((cursor, px2))
            for rx1, rx2 in residuals:
                if (rx2 - rx1) < 0.15 * image.width:
                    continue
                if float((rx2 - rx1) * (py2 - py1)) < 0.04 * frame_area:
                    continue
                cand_bbox = (rx1, py1, rx2, py2)
                if all(
                    compute_iou(cand_bbox, ex.bbox) <= 0.30 for ex in selected
                ):
                    selected.append(
                        DetectedBox(
                            cand_bbox,
                            float(min(0.85, prop.score)),
                            "saliency",
                            "foreground",
                        )
                    )
        if not selected:
            return [self._center_box(image.width, image.height)]
        selected.sort(key=lambda box: box.score, reverse=True)
        return selected[:max_subjects]


def _png_bytes(image: Image.Image, *, compress_level: int = 6) -> bytes:
    """Encode a PIL image as PNG bytes with a configurable zlib level."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=compress_level)
    return buffer.getvalue()


def _png_data_uri(image: Image.Image, *, compress_level: int = 6) -> str:
    """Encode a PIL image as a base64 PNG data URI."""
    encoded = base64.b64encode(_png_bytes(image, compress_level=compress_level)).decode(
        "ascii"
    )
    return f"data:image/png;base64,{encoded}"


def _thumbnail_png_data_uri(
    image: Image.Image, max_side: int = 320, *, compress_level: int = 6
) -> str:
    """Downscale large images before encoding them as base64 PNG data URIs."""
    if max(image.size) > max_side:
        thumbnail = image.copy()
        thumbnail.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
        return _png_data_uri(thumbnail, compress_level=compress_level)
    return _png_data_uri(image, compress_level=compress_level)


def _public_pokemon(entry: dict[str, Any]) -> dict[str, Any]:
    """Copy a database entry and add its safe artwork API URL."""
    public = dict(entry)
    artwork_path = public.pop("artwork_path", None)
    public["artwork_url"] = (
        f"/api/artwork/{public['slug']}"
        if artwork_path and Path(str(artwork_path)).is_file()
        else None
    )
    return public


@lru_cache(maxsize=16)
def _load_annotation_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a native CJK font when available, falling back to Pillow's default."""
    font_paths = (
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Supplemental/Songti.ttc",
    )
    for font_path in font_paths:
        try:
            return ImageFont.truetype(font_path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_annotations(
    image: Image.Image, subjects: list[dict[str, Any]]
) -> Image.Image:
    """Draw crisp, non-overlapping upload annotations onto a copy of the image."""
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    width, height = annotated.size
    font = _load_annotation_font(max(14, int(round(min(width, height) / 36))))
    line_width = max(2, int(round(min(width, height) / 220)))
    recognized_only = [s for s in subjects if s["is_pokemon"]]
    to_draw = recognized_only if recognized_only else subjects
    if not to_draw:
        return annotated

    # --- Display rectangles: gently inset mildly overlapping recognized boxes
    # along the dominant center-separation axis so brackets read as separate
    # subjects. Never shrink a box below 70% of its original width/height. ---
    originals: list[tuple[int, int, int, int]] = [
        (int(s["bbox"][0]), int(s["bbox"][1]), int(s["bbox"][2]), int(s["bbox"][3]))
        for s in to_draw
    ]
    rects = list(originals)
    if len(to_draw) >= 2:
        inset = 6
        half = int(round(inset / 2))
        for i in range(len(to_draw)):
            if not to_draw[i]["is_pokemon"]:
                continue
            for j in range(i + 1, len(to_draw)):
                if not to_draw[j]["is_pokemon"]:
                    continue
                box_a = rects[i]
                box_b = rects[j]
                ax1, ay1, ax2, ay2 = box_a
                bx1, by1, bx2, by2 = box_b
                inter = _intersection_area(box_a, box_b)
                area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
                area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
                smaller = min(area_a, area_b)
                if inter <= 0 or smaller <= 0:
                    continue
                overlap_ratio = inter / float(smaller)
                if not (0.0 < overlap_ratio < 0.40):
                    continue
                dx = (ax1 + ax2) - (bx1 + bx2)
                dy = (ay1 + ay2) - (by1 + by2)
                if abs(dx) >= abs(dy):
                    if dx < 0:
                        rects[i] = (ax1, ay1, max(ax1 + 1, ax2 - half), ay2)
                        rects[j] = (min(bx2 - 1, bx1 + half), by1, bx2, by2)
                    else:
                        rects[i] = (min(ax2 - 1, ax1 + half), ay1, ax2, ay2)
                        rects[j] = (bx1, by1, max(bx1 + 1, bx2 - half), by2)
                else:
                    if dy < 0:
                        rects[i] = (ax1, ay1, ax2, max(ay1 + 1, ay2 - half))
                        rects[j] = (bx1, min(by2 - 1, by1 + half), bx2, by2)
                    else:
                        rects[i] = (ax1, min(ay2 - 1, ay1 + half), ax2, ay2)
                        rects[j] = (bx1, by1, bx2, max(by1 + 1, by2 - half))
        clamped: list[tuple[int, int, int, int]] = []
        for original, rect in zip(originals, rects):
            ox1, oy1, ox2, oy2 = original
            nx1, ny1, nx2, ny2 = rect
            min_w = int(round(0.7 * max(0, ox2 - ox1)))
            min_h = int(round(0.7 * max(0, oy2 - oy1)))
            cx = (ox1 + ox2) / 2.0
            cy = (oy1 + oy2) / 2.0
            if (nx2 - nx1) < min_w:
                nx1 = int(round(cx - min_w / 2.0))
                nx2 = nx1 + min_w
            if (ny2 - ny1) < min_h:
                ny1 = int(round(cy - min_h / 2.0))
                ny2 = ny1 + min_h
            nx1 = max(0, min(nx1, width - 1))
            ny1 = max(0, min(ny1, height - 1))
            nx2 = max(nx1 + 1, min(nx2, width))
            ny2 = max(ny1 + 1, min(ny2, height))
            clamped.append((nx1, ny1, nx2, ny2))
        rects = clamped

    # --- Sleek rounded corner brackets ---
    def _draw_brackets(rect: tuple[int, int, int, int], color: str) -> None:
        x1, y1, x2, y2 = rect
        if x2 - x1 < 3 or y2 - y1 < 3:
            return
        radius = max(4, min(int(round(min(x2 - x1, y2 - y1) * 0.18)), 26))
        radius = max(1, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
        draw.arc(
            (x1, y1, x1 + 2 * radius, y1 + 2 * radius),
            180, 270, fill=color, width=line_width,
        )
        draw.arc(
            (x2 - 2 * radius, y1, x2, y1 + 2 * radius),
            270, 360, fill=color, width=line_width,
        )
        draw.arc(
            (x1, y2 - 2 * radius, x1 + 2 * radius, y2),
            90, 180, fill=color, width=line_width,
        )
        draw.arc(
            (x2 - 2 * radius, y2 - 2 * radius, x2, y2),
            0, 90, fill=color, width=line_width,
        )

    colors: list[str] = []
    for draw_index, subject in enumerate(to_draw):
        recognized = bool(subject["is_pokemon"])
        if recognized and draw_index == 0:
            color = "#E3350D"
        elif recognized:
            color = "#10b981"
        else:
            color = "#94a3b8"
        colors.append(color)
        _draw_brackets(rects[draw_index], color)

    # --- Compact rounded pill labels with 2D non-overlapping placement ---
    def _intersection(a, b) -> int:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        iw = max(0, min(ax2, bx2) - max(ax1, bx1))
        ih = max(0, min(ay2, by2) - max(ay1, by1))
        return iw * ih

    def _gap(a, b) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        dx = max(bx1 - ax2, ax1 - bx2, 0)
        dy = max(by1 - ay2, ay1 - by2, 0)
        return float((dx * dx + dy * dy) ** 0.5)

    placed: list[tuple[int, int, int, int]] = []
    pad_x = max(4, int(round(line_width * 2)))
    pad_y = max(3, int(round(line_width * 1.4)))
    label_gap = 6
    for draw_index, subject in enumerate(to_draw):
        recognized = bool(subject["is_pokemon"])
        top = subject.get("top_pokemon")
        confidence = float(subject["confidence"])
        if len(to_draw) >= 4 and recognized and top is not None:
            text = f"{top['name_zh']} {confidence:.0%}"
        else:
            status = "" if recognized else " rejected"
            text = f"{subject['display_name']} {confidence:.0%}{status}"
        text_box = draw.textbbox((0, 0), text, font=font)
        tw = text_box[2] - text_box[0]
        th = text_box[3] - text_box[1]
        pill_w = tw + 2 * pad_x
        pill_h = th + 2 * pad_y
        x1, y1, x2, y2 = rects[draw_index]
        own_box = (x1, y1, x2, y2)
        cx = (x1 + x2) / 2.0
        nudge = pill_h + 4
        anchors = [
            (cx - pill_w / 2.0, y1 - pill_h - label_gap),
            (cx - pill_w / 2.0, y2 + label_gap),
            (x1 - pill_w - label_gap, y1 - pill_h - label_gap),
            (x2 + label_gap, y1 - pill_h - label_gap),
            (x1 - pill_w - label_gap, y2 + label_gap),
            (x2 + label_gap, y2 + label_gap),
            (cx - pill_w / 2.0, y1 + label_gap),
            (cx - pill_w / 2.0, y2 - pill_h - label_gap),
        ]
        candidates: list[tuple[int, int]] = []
        for anchor_x, anchor_y in anchors:
            for nudge_y in (0.0, float(nudge), -float(nudge)):
                candidates.append((anchor_x, anchor_y + nudge_y))
        best_rect: tuple[int, int, int, int] | None = None
        best_score: float | None = None
        for anchor_x, anchor_y in candidates:
            left = max(2, min(int(round(anchor_x)), width - 2 - pill_w))
            top_px = max(2, min(int(round(anchor_y)), height - 2 - pill_h))
            rect = (left, top_px, left + pill_w, top_px + pill_h)
            score = 0.0
            for other in placed:
                score += 10000.0 * _intersection(rect, other)
            for k, other_box in enumerate(rects):
                if k == draw_index:
                    continue
                score += 12.0 * _intersection(rect, other_box)
            score += 0.5 * _gap(rect, own_box)
            if best_score is None or score < best_score:
                best_score = score
                best_rect = rect
        if best_rect is None:
            best_rect = (2, 2, 2 + pill_w, 2 + pill_h)
        color = colors[draw_index]
        fill_color = "#ffffff" if recognized else "#0f172a"
        # Subtle 1px connector tick when the pill floats far from its box.
        if _gap(best_rect, own_box) > 10.0:
            label_cx = (best_rect[0] + best_rect[2]) / 2.0
            label_cy = (best_rect[1] + best_rect[3]) / 2.0
            box_x = max(x1, min(label_cx, x2))
            box_y = max(y1, min(label_cy, y2))
            draw.line((label_cx, label_cy, box_x, box_y), fill=color, width=1)
        radius = max(3, min(pill_h // 2, pill_w // 2, 10))
        if hasattr(draw, "rounded_rectangle"):
            draw.rounded_rectangle(best_rect, radius=radius, fill=color)
        else:
            draw.rectangle(best_rect, fill=color)
        draw.text(
            (best_rect[0] + pad_x - text_box[0], best_rect[1] + pad_y - text_box[1]),
            text,
            fill=fill_color,
            font=font,
        )
        placed.append(best_rect)
    return annotated


def _dehaze_glare_crop(crop_rgb: Image.Image) -> Image.Image | None:
    """Rescue a washed-out foggy-glare crop by stretching per-channel contrast.

    Returns ``None`` for normal crops so the caller pays zero cost unless heavy
    foggy washout is actually present. Flat solid-colour synthetic crops (span
    ``0``) are deliberately rejected so tests that feed uniform images never
    trigger a dehaze pass.
    """
    arr = np.asarray(crop_rgb.convert("RGB"), dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.size == 0:
        return None
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    p05, p95 = np.percentile(luma, [5, 95])
    span_luma = float(p95 - p05)
    # Heavy foggy glare / washout only: bright floor AND compressed range. The
    # extra ``span_luma >= 12`` guard skips perfectly flat synthetic images.
    if not (float(p05) > 68.0 and span_luma < 165.0 and span_luma >= 12.0):
        return None
    p02_c = np.percentile(arr, 2, axis=(0, 1))
    p98_c = np.percentile(arr, 98, axis=(0, 1))
    span = np.maximum(p98_c - p02_c, 35.0)
    dehazed = np.clip(
        (arr - p02_c * 0.85) / (span + p02_c * 0.15) * 255.0, 0.0, 255.0
    ).astype(np.uint8)
    return Image.fromarray(dehazed)


def _deduplicate_recognized_subjects(
    subjects: list[dict[str, Any]],
    *,
    detect_mode: str,
    image_size: tuple[int, int],
) -> list[dict[str, Any]]:
    """Collapse duplicate / nested recognized subjects into a clean set.

    In non-``auto`` modes this preserves the historical narrow ``sub_split``
    dedup so ``center_box`` / matting flows stay byte-for-byte unchanged. In
    ``auto`` mode it additionally drops outer container / wrapper boxes and
    performs a precision-ordered de-duplication to keep a single, tightest box
    per subject.
    """
    if detect_mode != "auto":
        deduped: list[dict[str, Any]] = []
        for subject in subjects:
            if (
                subject["is_pokemon"]
                and subject.get("top_pokemon") is not None
                and subject.get("detector_source") == "sub_split"
            ):
                slug = subject["top_pokemon"].get("slug")
                bbox = tuple(subject["bbox"])
                duplicate = any(
                    existing["is_pokemon"]
                    and existing.get("top_pokemon") is not None
                    and existing["top_pokemon"].get("slug") == slug
                    and existing.get("detector_source") == "sub_split"
                    and _box_containment(bbox, tuple(existing["bbox"])) >= 0.65
                    for existing in deduped
                )
                if duplicate:
                    continue
            deduped.append(subject)
        return deduped

    width, height = image_size
    frame_area = float(max(1, width * height))
    def _is_recognized(s: dict[str, Any]) -> bool:
        return bool(s["is_pokemon"] and s.get("top_pokemon") is not None)

    rec_list = [s for s in subjects if _is_recognized(s)]
    rej_list = [s for s in subjects if not _is_recognized(s)]

    def _is_fallback(s: dict[str, Any]) -> bool:
        return s.get("detector_source") in {"center_box", "full_frame"} or str(
            s.get("detector_label", "")
        ).endswith(":container")

    def _box_area(s: dict[str, Any]) -> float:
        x1, y1, x2, y2 = s["bbox"]
        return max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))

    def _precision_score(s: dict[str, Any]) -> float:
        return (
            float(s["confidence"])
            - (0.18 if _is_fallback(s) else 0.0)
            - 0.04 * min(1.0, _box_area(s) / frame_area)
        )

    # Pass 1 — drop outer container / wrapper boxes that enclose >= 2 smaller
    # recognized subjects (either a fallback source/label, or a non-sub_split
    # wrapper around multiple sub_split stickers).
    drop_ids: set[int] = set()
    for parent in rec_list:
        parent_box = tuple(parent["bbox"])
        parent_area = _box_area(parent)
        children: list[dict[str, Any]] = []
        for child in rec_list:
            if child is parent:
                continue
            if (
                _box_containment(tuple(child["bbox"]), parent_box) >= 0.65
                and parent_area >= 1.5 * _box_area(child)
            ):
                children.append(child)
        if len(children) < 2:
            continue
        if _is_fallback(parent) or (
            parent.get("detector_source") != "sub_split"
            and sum(
                1 for child in children
                if child.get("detector_source") == "sub_split"
            ) >= 2
        ):
            drop_ids.add(id(parent))
    remaining = [s for s in rec_list if id(s) not in drop_ids]

    # Pass 2 — precision-ordered dedup + heavy-overlap NMS.
    ordered = sorted(remaining, key=_precision_score, reverse=True)
    kept: list[dict[str, Any]] = []
    for cand in ordered:
        cand_slug = cand["top_pokemon"].get("slug")
        cand_box = tuple(cand["bbox"])
        skip = False
        for existing in kept:
            ex_slug = existing["top_pokemon"].get("slug")
            ex_box = tuple(existing["bbox"])
            if cand_slug == ex_slug:
                if (
                    compute_iou(cand_box, ex_box) >= 0.20
                    or _box_containment(cand_box, ex_box) >= 0.50
                    or _is_fallback(cand)
                    or _is_fallback(existing)
                ):
                    skip = True
                    break
            elif compute_iou(cand_box, ex_box) >= 0.55 or (
                cand.get("detector_source") == "full_frame"
                and not _is_fallback(existing)
                and _box_containment(ex_box, cand_box) >= 0.85
                and _box_area(cand) >= 1.8 * _box_area(existing)
            ):
                skip = True
                break
        if not skip:
            kept.append(cand)

    # Pass 3 — single-species precision collapse.
    unique_slugs = {s["top_pokemon"].get("slug") for s in kept}
    if len(unique_slugs) == 1 and len(kept) > 1:
        all_disjoint_sub_split = all(
            s.get("detector_source") == "sub_split" for s in kept
        )
        if all_disjoint_sub_split:
            for i, sub_a in enumerate(kept):
                for sub_b in kept[i + 1:]:
                    if sub_a is sub_b:
                        continue
                    if compute_iou(tuple(sub_a["bbox"]), tuple(sub_b["bbox"])) != 0.0:
                        all_disjoint_sub_split = False
                        break
                    ax1, ay1, ax2, ay2 = sub_a["bbox"]
                    bx1, by1, bx2, by2 = sub_b["bbox"]
                    dx = ((ax1 + ax2) - (bx1 + bx2)) / 2.0 / float(max(1, width))
                    dy = ((ay1 + ay2) - (by1 + by2)) / 2.0 / float(max(1, height))
                    if (dx * dx + dy * dy) ** 0.5 < 0.18:
                        all_disjoint_sub_split = False
                        break
                if not all_disjoint_sub_split:
                    break
        if not all_disjoint_sub_split:
            kept = [kept[0]]

    kept.sort(key=lambda s: (-float(s["confidence"]), int(s["index"])))
    return [*kept, *rej_list]


def detect_and_classify(
    image_bytes: bytes,
    model_service: ModelService,
    pokedex_db: PokedexDB | None = None,
    *,
    detector: SubjectDetector | None = None,
    clip_classifier: Any | None = None,
    model_id: str | None = None,
    detect_mode: str = "auto",
    min_confidence: float = 0.50,
    max_subjects: int = 12,
    topk: int = 3,
    include_gradcam: bool = False,
    include_full_frame: bool = False,
    matter: Any | None = None,
    max_matting_boxes: int = 2,
    matting_conf_ceiling: float = 0.78,
    include_annotated: bool = True,
    max_input_side: int = 1280,
    fast_mode: bool = False,
) -> dict[str, Any]:
    """Detect subjects, classify each crop, enrich matches, and reject non-Pokémon."""
    # Live webcam fast-path budget: cap matting to a single crop and skip the
    # (expensive) rotation rescue for crowded frames. Upload/benchmark runs
    # keep full accuracy because they pass fast_mode=False.
    effective_max_matting = (
        min(max_matting_boxes, 1) if fast_mode else max_matting_boxes
    )
    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError("min_confidence must be in the range [0, 1].")
    if max_subjects < 1:
        raise ValueError("max_subjects must be positive.")
    if topk < 1:
        raise ValueError("topk must be positive.")
    start = time.perf_counter()
    try:
        with Image.open(io.BytesIO(image_bytes)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError) as exc:
        raise ValueError("image_bytes does not contain a valid image.") from exc
    # Input-size guard: downscale oversized uploads (e.g. 12MP phone photos)
    # proportionally so detection never stalls CPU/memory on the LAN server.
    if max_input_side > 0 and max(image.width, image.height) > max_input_side:
        longest_side = max(image.width, image.height)
        scale = max_input_side / float(longest_side)
        new_size = (
            max(1, int(round(image.width * scale))),
            max(1, int(round(image.height * scale))),
        )
        image = image.resize(new_size, Image.Resampling.LANCZOS)
    active_detector = detector or SubjectDetector()
    boxes = active_detector.detect(
        image, mode=detect_mode, max_subjects=max_subjects
    )
    width, height = image.size
    if include_full_frame and detect_mode.lower() != "full_frame":
        full_frame_bbox = (0, 0, width, height)
        already_covered = any(
            compute_iou(box.bbox, full_frame_bbox) >= 0.90 for box in boxes
        )
        if not already_covered:
            boxes.append(
                DetectedBox(full_frame_bbox, 1.0, "full_frame", "frame")
            )
    padded_boxes = [
        pad_and_clamp_box(detected.bbox, width, height) for detected in boxes
    ]
    crops = [image.crop(padded_bbox).convert("RGB") for padded_bbox in padded_boxes]
    has_screen_splits = any(box.source == "sub_split" for box in boxes)
    batched_responses: list[dict[str, Any]] | None = None
    if (
        model_id == "clip_real_toy"
        and clip_classifier is not None
        and hasattr(clip_classifier, "predict_pil_batch")
    ):
        try:
            batched_responses = clip_classifier.predict_pil_batch(
                crops, topk=topk, fast_mode=fast_mode
            )
        except TypeError:
            # Mock/stub classifiers without the fast_mode kwarg still work.
            batched_responses = clip_classifier.predict_pil_batch(crops, topk=topk)
    # Fast-path matting skip: if the initial batched SigLIP-2 pass already
    # recognises a subject with high confidence, the expensive per-crop RMBG
    # rescue cannot help and only adds webcam stutter. Only meaningful when a
    # batched pass actually ran (clip_classifier exposing predict_pil_batch).
    initial_responses = batched_responses
    skip_matting_frame = False
    if initial_responses:
        initial_confident_hits = sum(
            1
            for resp in initial_responses
            if resp is not None
            and not resp.get("is_background", False)
            and resp.get("predictions")
            and float(resp["predictions"][0]["probability"]) >= 0.65
        )
        skip_matting_frame = (
            (fast_mode and initial_confident_hits >= 1)
            or (has_screen_splits and initial_confident_hits >= 2)
        )
    subjects: list[dict[str, Any]] = []
    first_response: dict[str, Any] | None = None
    # Confidence-gated cascade matting: run fast CLIP first; only invoke
    # per-crop RMBG-1.4 when the crop passes the background gate yet remains
    # uncertain (raw_conf < matting_conf_ceiling), and accept the matted score
    # strictly monotonically so matting can never hurt accuracy or create OOD
    # false positives.
    matted_attempts = 0
    glare_attempts = 0
    rotation_attempts = 0
    max_glare_rescues = 2
    max_rotation_rescues = 1
    box_responses: list[dict[str, Any]] = []
    # Webcam fast-path thumbnails: smaller + near-instant PNG compression,
    # still valid ``data:image/png;base64,`` URIs for the UI/tests.
    thumb_max_side = 180 if fast_mode else 320
    thumb_compress = 1 if fast_mode else 6
    for index, detected in enumerate(boxes):
        padded_bbox = padded_boxes[index]
        crop = crops[index]
        cutout_rgba: Image.Image | None = None
        matted_applied = False
        fg_ratio: float | None = None
        if model_id == "clip_real_toy" and clip_classifier is not None:
            if batched_responses is not None:
                response = batched_responses[index]
            else:
                response = clip_classifier.predict_bytes(_png_bytes(crop), topk=topk)
            is_siglip_resp = "siglip" in str(response.get("model_name", "")).lower()
            raw_preds = response["predictions"]
            raw_top_conf = float(raw_preds[0]["probability"]) if raw_preds else 0.0
            raw_is_bg = bool(response.get("is_background", False))
            raw_margin = response.get("text_margin")
            is_rescuable_crop = (
                detected.source != "sub_split"
                and not detected.label.endswith(":container")
            )
            # Gated glare rescue: recover heavy foggy-glare/washout crops that
            # CLIP misreads. ``_dehaze_glare_crop`` returns ``None`` on normal
            # crops, so this costs nothing unless washout is actually present.
            if (
                is_rescuable_crop
                and glare_attempts < max_glare_rescues
                and hasattr(clip_classifier, "predict_pil")
                and (
                    (not raw_is_bg and raw_top_conf < 0.72)
                    or (
                        raw_is_bg
                        and float(response.get("art_max") or 0.0) >= 0.65
                    )
                )
            ):
                dehazed = _dehaze_glare_crop(crop)
                if dehazed is not None:
                    glare_attempts += 1
                    enh_resp = clip_classifier.predict_pil(dehazed, topk=topk)
                    enh_preds = enh_resp.get("predictions", [])
                    enh_conf = (
                        float(enh_preds[0]["probability"]) if enh_preds else 0.0
                    )
                    if (
                        not enh_resp.get("is_background", False)
                        and enh_conf > raw_top_conf
                    ):
                        response = enh_resp
                        raw_preds = enh_resp.get("predictions", [])
                        raw_top_conf = enh_conf
                        raw_is_bg = bool(
                            enh_resp.get("is_background", False)
                        )
                        raw_margin = enh_resp.get("text_margin")
                        if index < len(box_responses):
                            box_responses[index] = response
            # Gated rotation rescue: a single batched 90/180/270 probe for
            # tilted photos that just barely miss the confidence floor. Never
            # rotate an overwhelmingly confident background/OOD crop upside-down.
            raw_bg_prob = float(response.get("background_prob") or 0.0)
            if (
                is_rescuable_crop
                and rotation_attempts < max_rotation_rescues
                and hasattr(clip_classifier, "predict_pil_batch")
                and not has_screen_splits
                and not (fast_mode and len(boxes) >= 4)
                and raw_top_conf < 0.60
                and (
                    not raw_is_bg
                    or (
                        float(response.get("art_max") or 0.0) >= 0.64
                        and raw_bg_prob < 0.70
                        and (raw_margin is None or float(raw_margin) > -0.035)
                    )
                )
            ):
                rotation_attempts += 1
                rot_resps = clip_classifier.predict_pil_batch(
                    [
                        crop.rotate(90, expand=True),
                        crop.rotate(180),
                        crop.rotate(270, expand=True),
                    ],
                    topk=topk,
                    use_tta=False,
                )
                best_rot: dict[str, Any] | None = None
                best_rot_conf = 0.0
                for rot_resp in rot_resps:
                    if rot_resp.get("is_background", False):
                        continue
                    rot_preds = rot_resp.get("predictions", [])
                    rot_conf = (
                        float(rot_preds[0]["probability"]) if rot_preds else 0.0
                    )
                    if rot_conf > best_rot_conf:
                        best_rot_conf = rot_conf
                        best_rot = rot_resp
                if best_rot is not None:
                    decisive_upright = (
                        best_rot_conf >= raw_top_conf + 0.08
                    )
                    bg_recovered = (
                        raw_is_bg
                        and not best_rot.get("is_background", False)
                        and best_rot_conf >= 0.45
                    )
                    if decisive_upright or bg_recovered:
                        response = best_rot
                        raw_preds = best_rot.get("predictions", [])
                        raw_top_conf = best_rot_conf
                        raw_is_bg = bool(
                            best_rot.get("is_background", False)
                        )
                        raw_margin = best_rot.get("text_margin")
                        if index < len(box_responses):
                            box_responses[index] = response
            # SigLIP-2 similarity geometry shifts text_margin down ~0.04 vs
            # OpenAI CLIP, so valid crops (handheld Bulbasaur, cluttered
            # Gengar) still merit an RMBG-1.4 rescue while rejected OOD crops
            # keep their (much more negative) margins and stay skipped.
            cascade_margin_floor = -0.025 if is_siglip_resp else 0.015
            should_try_matting = (
                matter is not None
                and not skip_matting_frame
                and detected.source != "sub_split"
                and not detected.label.endswith(":container")
                and matted_attempts < effective_max_matting
                and not raw_is_bg
                and (
                    raw_margin is None
                    or float(raw_margin) >= cascade_margin_floor
                )
                and raw_top_conf < matting_conf_ceiling
                and hasattr(clip_classifier, "predict_pil")
                and not (
                    has_screen_splits
                    and detected.source in {"full_frame", "saliency"}
                )
            )
            if should_try_matting:
                matted_attempts += 1
                try:
                    if hasattr(matter, "matte_crop"):
                        (
                            matted_rgb,
                            cutout_rgba,
                            fg_ratio,
                            matted_applied,
                        ) = matter.matte_crop(crop)
                    else:
                        alpha_crop = matter.predict_alpha(crop)
                        (
                            matted_rgb,
                            cutout_rgba,
                            fg_ratio,
                            matted_applied,
                        ) = matter.apply_alpha_to_crop(crop, alpha_crop)
                except Exception:
                    matted_rgb = None
                    cutout_rgba = None
                    fg_ratio = None
                    matted_applied = False
                if matted_applied and matted_rgb is not None:
                    matted_response = clip_classifier.predict_pil(
                        crop, topk=topk, matted_rgb=matted_rgb
                    )
                    mat_preds = matted_response["predictions"]
                    mat_top_conf = (
                        float(mat_preds[0]["probability"]) if mat_preds else 0.0
                    )
                    mat_is_bg = bool(matted_response.get("is_background", False))
                    if not mat_is_bg and mat_top_conf >= raw_top_conf:
                        response = matted_response
        else:
            response = model_service.predict_with_gradcam(
                _png_bytes(crop),
                model_id=model_id,
                topk=topk,
                include_gradcam=include_gradcam,
            )
            is_siglip_resp = "siglip" in str(response.get("model_name", "")).lower()
        box_responses.append(response)
        if first_response is None:
            first_response = response
        predictions = response["predictions"]
        for prediction in predictions:
            entry = (
                pokedex_db.get_by_slug(str(prediction["class_name"]))
                if pokedex_db is not None
                else None
            )
            prediction["pokemon"] = None if entry is None else _public_pokemon(entry)
        top_entry = predictions[0].get("pokemon") if predictions else None
        top_confidence = float(predictions[0]["probability"]) if predictions else 0.0
        top2_sum = float(
            sum(float(prediction["probability"]) for prediction in predictions[:2])
        )
        top_class = str(predictions[0]["class_name"]) if predictions else "unknown"
        is_background = bool(response.get("is_background", False))
        text_margin = response.get("text_margin")
        # SigLIP-2's is_background gate already enforces art_max >= 0.675 and
        # text_margin >= -0.032, so the rescue floors can sit lower for it.
        rescue_margin_floor = -0.025 if is_siglip_resp else 0.030
        vote_split_accepted = bool(
            not is_background
            and text_margin is not None
            and float(text_margin) >= rescue_margin_floor
            and top_confidence >= 0.25
            and top2_sum >= 0.52
            and top_entry is not None
        )
        # Single-stage dominance acceptance: rescue tilted/dim real Pokémon
        # (e.g. Snorlax at 30%–40%) that clearly beat the runner-up while
        # still passing the CLIP OOD gate.
        top2_confidence = (
            float(predictions[1]["probability"]) if len(predictions) > 1 else 0.0
        )
        dominance_ratio = (
            top_confidence / max(top2_confidence, 1e-6)
            if top2_confidence > 0.0
            else float("inf")
        )
        dominance_accepted = bool(
            not is_background
            and text_margin is not None
            and float(text_margin) >= rescue_margin_floor
            and top_confidence >= 0.28
            and dominance_ratio >= 2.2
            and top_entry is not None
        )
        # Gen 7/8/9 multi-way family softmax rescue: Paradox/evolution-split
        # classifiers spread probability across many near-identical species,
        # dragging top_confidence below min_confidence even when the artwork
        # match is unambiguous. A very high art_max + positive text_margin +
        # near-zero background_prob proves a real Pokémon without weakening
        # OOD rejection (the art/text/bg floors still gate true backgrounds).
        visual_certain_accepted = bool(
            not is_background
            and top_entry is not None
            and float(response.get("art_max") or 0.0) >= 0.82
            and text_margin is not None
            and float(text_margin) >= 0.06
            and float(response.get("background_prob") or 0.0) <= 0.02
            and top_confidence >= 0.14
        )
        is_pokemon = bool(
            not is_background
            and top_entry is not None
            and (
                top_confidence >= min_confidence
                or vote_split_accepted
                or dominance_accepted
                or visual_certain_accepted
            )
        )
        ambiguous_pair = bool(
            vote_split_accepted and top_confidence < min_confidence
        )
        if is_pokemon and top_entry is not None:
            display_name = f"{top_entry['name_zh']} / {top_entry['name_en']}"
        else:
            display_name = top_class
        best_guess_name = (
            f"{top_entry['name_zh']} / {top_entry['name_en']}"
            if top_entry is not None
            else top_class
        )
        reject_reason = (
            None
            if is_pokemon
            else ("background" if is_background else "low_confidence")
        )
        x1, y1, x2, y2 = padded_bbox
        subjects.append(
            {
                "index": index,
                "bbox": [x1, y1, x2, y2],
                "box_norm": [
                    x1 / width,
                    y1 / height,
                    x2 / width,
                    y2 / height,
                ],
                "detector_source": detected.source,
                "detector_label": detected.label,
                "confidence": top_confidence,
                "is_pokemon": is_pokemon,
                "ambiguous_pair": ambiguous_pair,
                "dominance_accepted": dominance_accepted,
                "display_name": display_name,
                "best_guess_name": best_guess_name,
                "reject_reason": reject_reason,
                "crop_image_b64": _thumbnail_png_data_uri(
                    crop, max_side=thumb_max_side, compress_level=thumb_compress
                ),
                "gradcam_image_b64": response.get("gradcam_image_b64"),
                "predictions": predictions,
                "top_pokemon": top_entry if is_pokemon else None,
                "matted_used": bool(matted_applied),
                "fg_ratio": float(fg_ratio) if fg_ratio is not None else None,
                "cutout_image_b64": (
                    _thumbnail_png_data_uri(
                        cutout_rgba,
                        max_side=thumb_max_side,
                        compress_level=thumb_compress,
                    )
                    if matted_applied
                    else None
                ),
            }
        )
    # Context-Aware Saliency OOD Coherence Guard: when a full-frame view is
    # confidently background yet every tiny saliency sliver looks only weakly
    # foreground, demote those slivers so corner texture never causes a false
    # positive on a genuine background photo.
    full_frame_background = any(
        boxes[i].source == "full_frame"
        and box_responses[i] is not None
        and box_responses[i].get("is_background") is True
        and float(box_responses[i].get("background_prob", 0.0)) >= 0.90
        and box_responses[i].get("text_margin") is not None
        and float(box_responses[i]["text_margin"]) <= -0.04
        for i in range(len(box_responses))
    )
    if full_frame_background:
        frame_area = float(width * height) if width and height else 1.0
        for subject in subjects:
            source = subject.get("detector_source")
            resp = box_responses[int(subject["index"])]
            if resp is None:
                continue
            art_max = float(resp.get("art_max", 0.0))
            if source == "saliency":
                x1, y1, x2, y2 = subject["bbox"]
                area_fraction = (
                    (x2 - x1) * (y2 - y1) / frame_area
                    if frame_area > 0
                    else 1.0
                )
                if area_fraction >= 0.08:
                    continue
                resp_margin = resp.get("text_margin")
                weak_margin = (
                    resp_margin is not None and float(resp_margin) < 0.015
                )
                weak_confidence = float(subject["confidence"]) < 0.65
                if art_max < 0.78 and (weak_margin or weak_confidence):
                    subject["is_pokemon"] = False
                    subject["top_pokemon"] = None
                    subject["reject_reason"] = "background"
            elif source == "center_box":
                if (
                    float(subject["confidence"]) < min_confidence
                    and art_max < 0.78
                ):
                    subject["is_pokemon"] = False
                    subject["top_pokemon"] = None
                    subject["reject_reason"] = "background"
    subjects.sort(
        key=lambda subject: (
            not bool(subject["is_pokemon"]),
            -float(subject["confidence"]),
            int(subject["index"]),
        )
    )
    subjects = _deduplicate_recognized_subjects(
        subjects, detect_mode=detect_mode, image_size=(width, height)
    )
    recognized = [subject for subject in subjects if subject["is_pokemon"]]
    top_subject = recognized[0] if recognized else (subjects[0] if subjects else None)
    top_pokemon = (
        top_subject["top_pokemon"]
        if top_subject is not None and top_subject["is_pokemon"]
        else None
    )
    annotated = _draw_annotations(image, subjects) if include_annotated else None
    latency_ms = (time.perf_counter() - start) * 1000.0
    default_backend = {
        "backend": None,
        "format": None,
        "model_id": model_id,
        "model_name": None,
        "device": None,
    }
    identity = (
        {key: first_response.get(key) for key in default_backend}
        if first_response is not None
        else default_backend
    )
    return {
        "detect_mode": detect_mode,
        "image_size": [width, height],
        "num_subjects": len(subjects),
        "num_recognized": len(recognized),
        "latency_ms": float(latency_ms),
        **identity,
        "annotated_image_b64": (
            _png_data_uri(annotated) if annotated is not None else None
        ),
        "subjects": subjects,
        "top_subject": top_subject,
        "top_pokemon": top_pokemon,
    }
