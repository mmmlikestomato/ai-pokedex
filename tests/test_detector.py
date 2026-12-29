"""Offline tests for subject detection, cropping, classification, and rejection."""

from __future__ import annotations

import base64
import io
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src import train
import src.detector as detector_module
from src.detector import (
    DetectedBox,
    _edge_collage_split,
    _oriented_screen_split,
    _split_touching_component,
    SubjectDetector,
    compute_iou,
    detect_and_classify,
    detect_bezel_framed_screens,
    detect_bright_screens,
    detect_dark_screens,
    nms_boxes,
    pad_and_clamp_box,
    split_container_subjects,
)
from src.pokedex_db import PokedexDB, generate_pokedex_imagefolder
from src.webapp import ModelService


def _two_subject_image() -> Image.Image:
    """Create a light image with two well-separated high-contrast subjects."""
    image = Image.new("RGB", (320, 240), (238, 238, 232))
    draw = ImageDraw.Draw(image)
    draw.rectangle((34, 46, 120, 194), fill=(205, 48, 42))
    draw.ellipse((198, 48, 294, 174), fill=(34, 94, 185))
    return image


def _decode_data_uri(value: str) -> Image.Image:
    """Decode a base64 image data URI in memory."""
    assert value.startswith("data:image/png;base64,")
    payload = base64.b64decode(value.split(",", 1)[1], validate=True)
    return Image.open(io.BytesIO(payload)).convert("RGB")


def test_box_utilities_and_nms() -> None:
    box = (10, 20, 50, 70)
    assert compute_iou(box, box) == 1.0
    assert pad_and_clamp_box(box, 60, 80, pad_ratio=0.1) == (6, 15, 54, 75)
    boxes = [
        DetectedBox((10, 10, 60, 60), 0.95, "ssd", "object"),
        DetectedBox((12, 12, 58, 58), 0.80, "saliency", "foreground"),
        DetectedBox((150, 150, 190, 190), 0.70, "saliency", "foreground"),
    ]
    kept = nms_boxes(boxes, iou_threshold=0.45)
    assert kept == [boxes[0], boxes[2]]


def test_saliency_extracts_multiple_subjects() -> None:
    image = _two_subject_image()
    detector = SubjectDetector(detect_mode="saliency", pretrained=False)
    boxes = detector.detect(image, mode="saliency", max_subjects=5)

    assert len(boxes) == 2
    left, right = sorted(boxes, key=lambda box: box.bbox[0])
    assert compute_iou(left.bbox, right.bbox) < 0.05
    assert compute_iou(left.bbox, (34, 46, 120, 194)) > 0.75
    assert compute_iou(right.bbox, (198, 48, 294, 174)) > 0.75
    assert all(box.source == "saliency" for box in boxes)


def test_saliency_filters_desaturated_outer_border_clutter() -> None:
    image = Image.new("RGB", (320, 240), (226, 226, 221))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 105, 239), fill=(176, 176, 176))
    draw.rectangle((150, 65, 265, 175), fill=(215, 55, 45))

    detector = SubjectDetector(detect_mode="saliency", pretrained=False)
    boxes = detector.detect(image, mode="saliency", max_subjects=5)

    assert len(boxes) == 1
    assert compute_iou(boxes[0].bbox, (150, 65, 265, 175)) > 0.75


def test_center_box_mode() -> None:
    image = Image.new("RGB", (320, 240), color=(220, 225, 230))
    detector = SubjectDetector(detect_mode="center_box", pretrained=False)
    boxes = detector.detect(image, mode="center_box")
    assert len(boxes) == 1
    box = boxes[0]
    x1, y1, x2, y2 = box.bbox
    expected_side = int(round(0.64 * min(image.size)))
    assert box.source == "center_box"
    assert x2 - x1 == expected_side
    assert y2 - y1 == expected_side
    assert abs((x1 + x2) / 2 - 160) <= 1.0
    assert abs((y1 + y2) / 2 - 120) <= 1.0


def test_split_container_subjects_extracts_grid_of_icons() -> None:
    frame = Image.new("RGB", (400, 600), (22, 25, 30))
    draw = ImageDraw.Draw(frame)
    draw.rounded_rectangle((50, 25, 350, 575), radius=28, fill=(8, 10, 15))
    draw.rectangle((68, 65, 332, 535), fill=(250, 250, 248))
    colors = (
        (220, 45, 45),
        (36, 170, 80),
        (40, 95, 220),
        (235, 190, 30),
        (145, 65, 210),
        (30, 185, 200),
    )
    centers = ((120, 180), (200, 180), (280, 180), (120, 410), (200, 410), (280, 410))
    for index, ((center_x, center_y), color) in enumerate(zip(centers, colors, strict=True)):
        box = (center_x - 31, center_y - 31, center_x + 31, center_y + 31)
        if index % 2 == 0:
            draw.ellipse(box, fill=color)
        else:
            draw.rectangle(box, fill=color)

    phone_box = DetectedBox((50, 25, 350, 575), 0.9, "ssd", "cell phone")
    subjects = split_container_subjects(frame, phone_box, max_sub_boxes=12)

    assert len(subjects) == 6
    assert all(subject.source == "sub_split" for subject in subjects)
    assert all(subject.label == "cell phone:item" for subject in subjects)
    for first_index, first in enumerate(subjects):
        for second in subjects[first_index + 1 :]:
            assert compute_iou(first.bbox, second.bbox) < 0.40


def test_oriented_screen_split_preserves_dark_icon_inside_white_screen() -> None:
    # Dark phone bezel surrounding a bright white screen with an Umbreon-like
    # black icon in the interior. The old rim-agnostic dark filter deleted the
    # icon; the new rim-only exclusion must keep it.
    crop = np.full((400, 300, 3), 20.0, dtype=np.float32)
    crop[18:382, 16:284] = 248.0
    crop[180:260, 110:190] = 8.0
    icon_bbox = (110, 180, 190, 260)

    boxes = _oriented_screen_split(crop, (0, 0), "cell phone", 12)

    assert boxes, "dark icon inside a white screen must be detected"
    assert all(box.source == "sub_split" for box in boxes)
    assert any(compute_iou(box.bbox, icon_bbox) > 0.50 for box in boxes)


def _pastel_gradient_phone_scene() -> (
    tuple[Image.Image, DetectedBox, list[tuple[int, int]]]
):
    """Phone screen with a high-saturation pink-blue gradient and six icons.

    The gradient saturation stays above 58 everywhere, so the bright PCA and
    dark-mode screen splits both fail and only ``_edge_collage_split`` applies.
    Icons are spaced far enough apart that the local-background color-deviation
    halo never bridges neighbours, so each icon yields its own component.
    """
    frame = Image.new("RGB", (400, 600), (18, 20, 24))
    screen = (60, 60, 340, 540)
    sw = screen[2] - screen[0]
    sh = screen[3] - screen[1]
    top = np.array([245.0, 145.0, 200.0], dtype=np.float32)
    bottom = np.array([170.0, 145.0, 245.0], dtype=np.float32)
    gradient = np.zeros((sh, sw, 3), dtype=np.uint8)
    for row in range(sh):
        t = row / max(1, sh - 1)
        gradient[row, :, :] = np.round(top * (1.0 - t) + bottom * t).astype(
            np.uint8
        )
    frame.paste(Image.fromarray(gradient), (screen[0], screen[1]))
    draw = ImageDraw.Draw(frame)
    colors = (
        (210, 40, 50),
        (40, 150, 60),
        (40, 70, 200),
        (235, 190, 30),
        (120, 50, 170),
        (30, 160, 175),
    )
    centers = (
        (140, 140),
        (260, 140),
        (140, 290),
        (260, 290),
        (140, 440),
        (260, 440),
    )
    half = 24
    for (center_x, center_y), color in zip(centers, colors, strict=True):
        draw.rounded_rectangle(
            (center_x - half, center_y - half, center_x + half, center_y + half),
            radius=8,
            fill=color,
        )
    phone_box = DetectedBox(screen, 0.9, "ssd", "cell phone")
    return frame, phone_box, list(centers)


def test_split_container_subjects_uses_edge_collage_for_pastel_gradient_screen() -> None:
    frame, phone_box, centers = _pastel_gradient_phone_scene()

    subjects = split_container_subjects(frame, phone_box, max_sub_boxes=12)

    assert len(subjects) == len(centers)
    assert all(subject.source == "sub_split" for subject in subjects)
    assert all(subject.label == "cell phone:item" for subject in subjects)
    # The local-background halo inflates each box, so verify each detected box
    # lands on a *distinct* icon center instead of a tight-bbox IoU check.
    matched: list[int] = []
    for subject in subjects:
        x1, y1, x2, y2 = subject.bbox
        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0
        distances = [
            math.hypot(center_x - cx, center_y - cy) for cx, cy in centers
        ]
        best = min(range(len(centers)), key=distances.__getitem__)
        assert distances[best] < 15.0
        matched.append(best)
    assert sorted(matched) == list(range(len(centers)))


def test_detect_and_classify_crops_and_rejects_low_confidence(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "pokedex.db"
    database = PokedexDB(db_path)
    assets_dir = tmp_path / "assets"
    for pokemon_id, slug, name_zh, name_en, color in (
        (1, "001_bulbasaur", "妙蛙种子", "Bulbasaur", (64, 180, 110)),
        (4, "007_charmander", "小火龙", "Charmander", (235, 105, 58)),
        (7, "025_pikachu", "皮卡丘", "Pikachu", (235, 190, 45)),
    ):
        artwork_path = assets_dir / slug / "official_artwork.png"
        artwork_path.parent.mkdir(parents=True, exist_ok=True)
        artwork = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
        ImageDraw.Draw(artwork).ellipse((15, 15, 113, 113), fill=(*color, 255))
        artwork.save(artwork_path)
        database.upsert_pokemon(
            {
                "id": pokemon_id,
                "slug": slug,
                "name_zh": name_zh,
                "name_en": name_en,
                "types": ["electric"],
                "flavor_text_zh": f"{name_zh}的描述。",
                "artwork_path": str(artwork_path),
            }
        )

    dataset_dir = tmp_path / "pokemon_dataset"
    generate_pokedex_imagefolder(
        db_path,
        dataset_dir,
        image_size=32,
        train_per_class=2,
        val_per_class=1,
        test_per_class=1,
        seed=17,
    )
    outputs_dir = tmp_path / "outputs"
    training_config = {
        "seed": 17,
        "device": "cpu",
        "output_dir": str(outputs_dir / "pokemon_gen1"),
        "model": {
            "name": "res_cnn",
            "base_channels": 4,
            "dropout": 0.0,
            "in_channels": 3,
        },
        "dataset": {
            "type": "imagefolder",
            "data_dir": str(dataset_dir),
            "image_size": 32,
            "batch_size": 2,
            "num_workers": 0,
            "augmentation": "none",
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
        },
        "training": {
            "epochs": 1,
            "lr": 0.001,
            "weight_decay": 0.0,
            "label_smoothing": 0.0,
            "mixup_alpha": 0.0,
            "early_stopping_patience": 4,
        },
    }
    train.run_training(training_config, max_train_batches=1)
    service = ModelService(outputs_dir=outputs_dir, device="cpu")
    detector = SubjectDetector(pretrained=False, device="cpu")
    image = _two_subject_image()
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    image_bytes = buffer.getvalue()

    accepted = detect_and_classify(
        image_bytes,
        service,
        database,
        detector=detector,
        detect_mode="saliency",
        min_confidence=0.0,
        max_subjects=5,
        topk=3,
        include_gradcam=False,
    )
    assert accepted["num_subjects"] == 2
    assert accepted["num_recognized"] == 2
    assert accepted["top_pokemon"] is not None
    annotated = _decode_data_uri(accepted["annotated_image_b64"])
    assert annotated.size == image.size
    for subject in accepted["subjects"]:
        assert len(subject["bbox"]) == 4
        assert len(subject["box_norm"]) == 4
        assert all(0.0 <= value <= 1.0 for value in subject["box_norm"])
        crop = _decode_data_uri(subject["crop_image_b64"])
        assert crop.width > 0 and crop.height > 0
        assert subject["is_pokemon"] is True
        assert subject["top_pokemon"] is not None
        assert subject["best_guess_name"]
        assert subject["reject_reason"] is None

    rejected = detect_and_classify(
        image_bytes,
        service,
        database,
        detector=detector,
        detect_mode="saliency",
        min_confidence=0.999,
        max_subjects=5,
        topk=3,
        include_gradcam=False,
    )
    assert rejected["num_subjects"] == 2
    assert rejected["num_recognized"] == 0
    assert rejected["top_pokemon"] is None
    assert all(
        subject["is_pokemon"] is False and subject["top_pokemon"] is None
        for subject in rejected["subjects"]
    )
    assert all(subject["reject_reason"] == "low_confidence" for subject in rejected["subjects"])
    assert all(subject["best_guess_name"] for subject in rejected["subjects"])
    assert _decode_data_uri(rejected["annotated_image_b64"]).size == image.size

    with_full_frame = detect_and_classify(
        image_bytes,
        service,
        database,
        detector=detector,
        detect_mode="saliency",
        min_confidence=0.999,
        max_subjects=5,
        topk=3,
        include_gradcam=False,
        include_full_frame=True,
    )
    assert any(
        subject["detector_source"] == "full_frame"
        for subject in with_full_frame["subjects"]
    )
    assert with_full_frame["top_pokemon"] is None


class _SingleBoxDetector:
    def detect(self, image: Image.Image, *, mode=None, max_subjects=None):
        del mode, max_subjects
        return [DetectedBox((8, 8, 56, 56), 1.0, "center_box", "center")]


class _VoteSplitCLIP:
    model_id = "clip_real_toy"
    model_name = "CLIP vote test"
    backend = "open_clip"
    format = "clip_vit_b16"
    device = "cpu"

    def predict_bytes(self, image_bytes: bytes, *, topk: int = 3):
        del image_bytes
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "backend": self.backend,
            "format": self.format,
            "device": "cpu",
            "supports_gradcam": False,
            "latency_ms": 1.0,
            "is_background": False,
            "text_margin": 0.040,
            "gradcam_image_b64": None,
            "predictions": [
                {"class_name": "001_bulbasaur", "probability": 0.32},
                {"class_name": "002_ivysaur", "probability": 0.24},
                {"class_name": "003_venusaur", "probability": 0.20},
            ][:topk],
        }


def test_evolution_family_vote_split_is_accepted_with_diagnostic(
    tmp_path: Path,
) -> None:
    database = PokedexDB(tmp_path / "vote.db")
    for pokemon_id, slug, name_zh, name_en in (
        (1, "001_bulbasaur", "妙蛙种子", "Bulbasaur"),
        (2, "002_ivysaur", "妙蛙草", "Ivysaur"),
        (3, "003_venusaur", "妙蛙花", "Venusaur"),
    ):
        database.upsert_pokemon(
            {
                "id": pokemon_id,
                "slug": slug,
                "name_zh": name_zh,
                "name_en": name_en,
                "types": ["grass", "poison"],
            }
        )
    image = Image.new("RGB", (64, 64), (70, 180, 100))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    result = detect_and_classify(
        buffer.getvalue(),
        None,
        database,
        detector=_SingleBoxDetector(),
        clip_classifier=_VoteSplitCLIP(),
        model_id="clip_real_toy",
        detect_mode="center_box",
        min_confidence=0.45,
        topk=3,
    )

    subject = result["subjects"][0]
    assert subject["confidence"] == pytest.approx(0.32)
    assert subject["is_pokemon"] is True
    assert subject["ambiguous_pair"] is True
    assert subject["reject_reason"] is None
    assert subject["top_pokemon"]["slug"] == "001_bulbasaur"


class _DominanceCLIP:
    model_id = "clip_real_toy"
    model_name = "CLIP dominance test"
    backend = "open_clip"
    format = "clip_vit_b16"
    device = "cpu"

    def __init__(self, *, is_background: bool = False, text_margin: float = 0.045) -> None:
        self._is_background = is_background
        self._text_margin = text_margin

    def predict_bytes(self, image_bytes: bytes, *, topk: int = 3):
        del image_bytes
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "backend": self.backend,
            "format": self.format,
            "device": "cpu",
            "supports_gradcam": False,
            "latency_ms": 1.0,
            "is_background": self._is_background,
            "text_margin": self._text_margin,
            "gradcam_image_b64": None,
            "predictions": [
                {"class_name": "143_snorlax", "probability": 0.32},
                {"class_name": "001_bulbasaur", "probability": 0.10},
                {"class_name": "025_pikachu", "probability": 0.05},
            ][:topk],
        }


def test_single_stage_dominance_acceptance_rescues_clear_winner_without_weakening_ood(
    tmp_path: Path,
) -> None:
    database = PokedexDB(tmp_path / "dom.db")
    for pokemon_id, slug, name_zh, name_en in (
        (143, "143_snorlax", "卡比兽", "Snorlax"),
        (1, "001_bulbasaur", "妙蛙种子", "Bulbasaur"),
        (25, "025_pikachu", "皮卡丘", "Pikachu"),
    ):
        database.upsert_pokemon(
            {
                "id": pokemon_id,
                "slug": slug,
                "name_zh": name_zh,
                "name_en": name_en,
                "types": ["normal"],
            }
        )
    image = Image.new("RGB", (64, 64), (70, 100, 120))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    accepted = detect_and_classify(
        buffer.getvalue(),
        None,
        database,
        detector=_SingleBoxDetector(),
        clip_classifier=_DominanceCLIP(is_background=False, text_margin=0.045),
        model_id="clip_real_toy",
        detect_mode="center_box",
        min_confidence=0.45,
        topk=3,
    )["subjects"][0]
    assert accepted["is_pokemon"] is True
    assert accepted["dominance_accepted"] is True
    assert accepted["top_pokemon"]["slug"] == "143_snorlax"

    rejected_bg = detect_and_classify(
        buffer.getvalue(),
        None,
        database,
        detector=_SingleBoxDetector(),
        clip_classifier=_DominanceCLIP(is_background=True, text_margin=0.045),
        model_id="clip_real_toy",
        detect_mode="center_box",
        min_confidence=0.45,
        topk=3,
    )["subjects"][0]
    assert rejected_bg["is_pokemon"] is False
    assert rejected_bg["dominance_accepted"] is False

    rejected_margin = detect_and_classify(
        buffer.getvalue(),
        None,
        database,
        detector=_SingleBoxDetector(),
        clip_classifier=_DominanceCLIP(is_background=False, text_margin=0.010),
        model_id="clip_real_toy",
        detect_mode="center_box",
        min_confidence=0.45,
        topk=3,
    )["subjects"][0]
    assert rejected_margin["is_pokemon"] is False
    assert rejected_margin["dominance_accepted"] is False


def _tilted_phone_scene() -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Warm room with a blank white window and a tilted phone full of stickers."""
    frame = Image.new("RGB", (720, 540), (64, 48, 40))
    draw = ImageDraw.Draw(frame)
    draw.rectangle((38, 30, 250, 250), fill=(243, 242, 238))
    draw.rectangle((38, 30, 250, 250), outline=(150, 148, 142), width=4)
    phone = Image.new("RGBA", (250, 390), (0, 0, 0, 0))
    phone_draw = ImageDraw.Draw(phone)
    phone_draw.rounded_rectangle((0, 0, 249, 389), radius=26, fill=(16, 17, 20, 255))
    phone_draw.rectangle((13, 20, 236, 369), fill=(250, 249, 246, 255))
    colors = (
        (222, 54, 48),
        (36, 168, 84),
        (42, 92, 214),
        (238, 188, 32),
        (146, 62, 210),
        (26, 184, 198),
    )
    centers = ((70, 110), (180, 110), (70, 200), (180, 200), (70, 290), (180, 290))
    for (center_x, center_y), color in zip(centers, colors, strict=True):
        phone_draw.rounded_rectangle(
            (center_x - 26, center_y - 26, center_x + 26, center_y + 26),
            radius=12,
            fill=(*color, 255),
        )
    rotated = phone.rotate(16.0, resample=Image.BICUBIC, expand=True)
    left = 470 - rotated.width // 2
    top = 280 - rotated.height // 2
    frame.paste(rotated, (left, top), rotated)
    return frame, (left, top, left + rotated.width, top + rotated.height)


def test_detect_bright_screens_finds_tilted_screen_and_ignores_blank_window() -> None:
    frame, phone_bbox = _tilted_phone_scene()
    window_bbox = (38, 30, 250, 250)

    boxes = detect_bright_screens(frame)

    assert len(boxes) == 1
    box = boxes[0]
    assert box.source == "screen"
    assert box.label == "cell phone"
    assert compute_iou(box.bbox, phone_bbox) > 0.70
    assert compute_iou(box.bbox, window_bbox) < 0.10
    assert 0.80 <= box.score <= 0.95


def _tilted_icon_grid(
    angle: float = 15.0,
) -> tuple[Image.Image, list[tuple[int, int, int, int]], DetectedBox]:
    """Tilted phone whose 3x2 sticker grid touches the dark bezel on both sides."""
    frame = Image.new("RGB", (560, 680), (52, 42, 36))
    phone = Image.new("RGBA", (250, 410), (0, 0, 0, 0))
    phone_draw = ImageDraw.Draw(phone)
    phone_draw.rounded_rectangle((0, 0, 249, 409), radius=26, fill=(14, 15, 18, 255))
    phone_draw.rectangle((14, 22, 235, 387), fill=(250, 249, 245, 255))
    colors = (
        (224, 52, 48),
        (34, 168, 82),
        (40, 92, 214),
        (238, 188, 32),
        (146, 62, 210),
        (26, 184, 198),
    )
    centers = ((42, 140), (125, 140), (208, 140), (42, 300), (125, 300), (208, 300))
    half = 28
    for (center_x, center_y), color in zip(centers, colors, strict=True):
        phone_draw.ellipse(
            (center_x - half, center_y - half, center_x + half, center_y + half),
            fill=(*color, 255),
        )
    rotated = phone.rotate(angle, resample=Image.BICUBIC, expand=True)
    left = (frame.width - rotated.width) // 2
    top = (frame.height - rotated.height) // 2
    frame.paste(rotated, (left, top), rotated)
    radians = math.radians(angle)
    cos_a, sin_a = math.cos(radians), math.sin(radians)
    truths: list[tuple[int, int, int, int]] = []
    for center_x, center_y in centers:
        dx = center_x - phone.width / 2
        dy = center_y - phone.height / 2
        rotated_x = dx * cos_a + dy * sin_a
        rotated_y = -dx * sin_a + dy * cos_a
        global_x = left + rotated.width / 2 + rotated_x
        global_y = top + rotated.height / 2 + rotated_y
        truths.append(
            (
                int(round(global_x - half)),
                int(round(global_y - half)),
                int(round(global_x + half)),
                int(round(global_y + half)),
            )
        )
    phone_box = DetectedBox(
        (left, top, left + rotated.width, top + rotated.height),
        0.9,
        "ssd",
        "cell phone",
    )
    return frame, truths, phone_box


def test_split_container_subjects_extracts_tilted_grid_through_pca_screen() -> None:
    frame, truths, phone_box = _tilted_icon_grid()

    subjects = split_container_subjects(frame, phone_box, max_sub_boxes=12)

    assert len(subjects) == 6
    assert all(subject.source == "sub_split" for subject in subjects)
    assert all(subject.label == "cell phone:item" for subject in subjects)
    # Only the PCA screen path scores 0.85 + area_ratio; the generic pass would
    # report the raw (much smaller) area ratio.
    assert all(subject.score >= 0.85 for subject in subjects)
    matched: list[int] = []
    for subject in subjects:
        overlaps = [compute_iou(subject.bbox, truth) for truth in truths]
        best = max(range(len(truths)), key=overlaps.__getitem__)
        assert overlaps[best] > 0.75
        matched.append(best)
    assert sorted(matched) == list(range(6))


def test_split_container_subjects_cuts_touching_stickers_apart() -> None:
    frame = Image.new("RGB", (400, 480), (24, 26, 30))
    draw = ImageDraw.Draw(frame)
    draw.rounded_rectangle((48, 24, 352, 456), radius=26, fill=(9, 11, 16))
    draw.rectangle((64, 60, 336, 420), fill=(249, 249, 246))
    draw.rounded_rectangle((100, 140, 160, 200), radius=10, fill=(220, 48, 44))
    draw.rounded_rectangle((174, 140, 234, 200), radius=10, fill=(38, 96, 220))
    draw.rectangle((158, 162, 176, 178), fill=(220, 120, 40))
    phone_box = DetectedBox((48, 24, 352, 456), 0.9, "ssd", "cell phone")
    truths = ((100, 140, 160, 200), (174, 140, 234, 200))

    subjects = split_container_subjects(frame, phone_box, max_sub_boxes=12)

    assert len(subjects) == 2
    matched: list[int] = []
    for subject in subjects:
        overlaps = [compute_iou(subject.bbox, truth) for truth in truths]
        best = max(range(len(truths)), key=overlaps.__getitem__)
        assert overlaps[best] > 0.70
        matched.append(best)
    assert sorted(matched) == [0, 1]


def test_auto_boxes_splits_screen_into_items_with_container_fallback() -> None:
    frame = Image.new("RGB", (400, 600), (22, 25, 30))
    draw = ImageDraw.Draw(frame)
    draw.rounded_rectangle((50, 25, 350, 575), radius=28, fill=(8, 10, 15))
    draw.rectangle((68, 65, 332, 535), fill=(250, 250, 248))
    colors = (
        (220, 45, 45),
        (36, 170, 80),
        (40, 95, 220),
        (235, 190, 30),
        (145, 65, 210),
        (30, 185, 200),
    )
    centers = ((120, 180), (200, 180), (280, 180), (120, 410), (200, 410), (280, 410))
    for index, ((center_x, center_y), color) in enumerate(
        zip(centers, colors, strict=True)
    ):
        box = (center_x - 31, center_y - 31, center_x + 31, center_y + 31)
        if index % 2 == 0:
            draw.ellipse(box, fill=color)
        else:
            draw.rectangle(box, fill=color)

    detector = SubjectDetector(pretrained=False, device="cpu")
    boxes = detector.detect(frame, mode="auto", max_subjects=12)

    sub_boxes = [box for box in boxes if box.source == "sub_split"]
    containers = [box for box in boxes if box.label.endswith(":container")]
    assert len(sub_boxes) == 6
    assert len(containers) == 1
    assert containers[0].score == pytest.approx(0.05)
    assert containers[0].label == "cell phone:container"
    assert all(box.source != "center_box" for box in boxes)


class _NearFullFrameDetector:
    def detect(self, image: Image.Image, *, mode=None, max_subjects=None):
        del image, mode, max_subjects
        return [DetectedBox((1, 1, 63, 63), 1.0, "center_box", "center")]


class _StaticBackgroundCLIP:
    model_id = "clip_real_toy"
    model_name = "static background"
    backend = "open_clip"
    format = "clip_vit_b16"
    device = "cpu"

    def predict_bytes(self, image_bytes: bytes, *, topk: int = 3):
        del image_bytes
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "backend": self.backend,
            "format": self.format,
            "device": "cpu",
            "supports_gradcam": False,
            "latency_ms": 1.0,
            "is_background": True,
            "text_margin": -0.5,
            "gradcam_image_b64": None,
            "predictions": [
                {"class_name": "001_bulbasaur", "probability": 0.10},
            ][:topk],
        }


def test_detect_and_classify_skips_annotations_and_dedupes_full_frame() -> None:
    image = Image.new("RGB", (64, 64), (90, 140, 190))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    image_bytes = buffer.getvalue()

    deduped = detect_and_classify(
        image_bytes,
        None,
        None,
        detector=_NearFullFrameDetector(),
        clip_classifier=_StaticBackgroundCLIP(),
        model_id="clip_real_toy",
        detect_mode="auto",
        include_full_frame=True,
        include_annotated=False,
    )
    assert deduped["annotated_image_b64"] is None
    assert len(deduped["subjects"]) == 1
    assert deduped["subjects"][0]["detector_source"] == "center_box"

    padded = detect_and_classify(
        image_bytes,
        None,
        None,
        detector=_SingleBoxDetector(),
        clip_classifier=_StaticBackgroundCLIP(),
        model_id="clip_real_toy",
        detect_mode="auto",
        include_full_frame=True,
        include_annotated=False,
    )
    assert padded["annotated_image_b64"] is None
    assert len(padded["subjects"]) == 2
    assert sum(
        1
        for subject in padded["subjects"]
        if subject["detector_source"] == "full_frame"
    ) == 1

def test_split_touching_component_splits_three_sticker_row() -> None:
    mask = np.zeros((100, 300), dtype=bool)
    truths = []
    for start_x in (20, 100, 180):
        mask[15:85, start_x : start_x + 60] = True
        truths.append((start_x, 15, start_x + 60, 85))

    pieces = _split_touching_component(mask, 0, 0, float(mask.size))

    assert len(pieces) == 3
    matched: list[int] = []
    for piece in pieces:
        overlaps = [compute_iou(piece, truth) for truth in truths]
        best = max(range(len(truths)), key=overlaps.__getitem__)
        assert overlaps[best] > 0.90
        matched.append(best)
    assert sorted(matched) == [0, 1, 2]


class _ThreeBoxDetector:
    def detect(self, image: Image.Image, *, mode=None, max_subjects=None):
        del image, mode, max_subjects
        return [
            DetectedBox((4, 4, 24, 24), 1.0, "center_box", "center"),
            DetectedBox((28, 4, 48, 24), 1.0, "center_box", "center"),
            DetectedBox((52, 4, 72, 24), 1.0, "center_box", "center"),
        ]


class _BatchedCLIP:
    model_id = "clip_real_toy"
    model_name = "batched clip"
    backend = "open_clip"
    format = "clip_vit_b16"
    device = "cpu"

    def __init__(self) -> None:
        self.batch_calls = 0
        self.batch_sizes: list[int] = []
        self.predict_bytes_calls = 0

    def _response(self) -> dict[str, object]:
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "backend": self.backend,
            "format": self.format,
            "device": "cpu",
            "supports_gradcam": False,
            "latency_ms": 1.0,
            "is_background": True,
            "background_prob": 0.95,
            "text_margin": -0.5,
            "gradcam_image_b64": None,
            "predictions": [
                {"class_name": "001_bulbasaur", "probability": 0.10},
            ],
        }

    def predict_pil_batch(self, images, *, topk: int = 3):
        del topk
        self.batch_calls += 1
        self.batch_sizes.append(len(images))
        return [self._response() for _ in images]

    def predict_bytes(self, image_bytes: bytes, *, topk: int = 3):
        del image_bytes, topk
        self.predict_bytes_calls += 1
        return self._response()


def test_detect_and_classify_calls_predict_pil_batch_once() -> None:
    image = Image.new("RGB", (80, 80), (120, 160, 200))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    clip = _BatchedCLIP()

    result = detect_and_classify(
        buffer.getvalue(),
        None,
        None,
        detector=_ThreeBoxDetector(),
        clip_classifier=clip,
        model_id="clip_real_toy",
        detect_mode="auto",
        include_annotated=False,
    )

    assert clip.batch_calls == 1
    assert clip.batch_sizes == [3]
    assert clip.predict_bytes_calls == 0
    assert len(result["subjects"]) == 3


def _tilted_dark_phone_scene() -> (
    tuple[Image.Image, tuple[int, int, int, int], tuple[int, int, int, int]]
):
    """Warm room with a solid black monitor and a tilted dark-mode phone grid."""
    frame = Image.new("RGB", (640, 480), (150, 120, 90))
    draw = ImageDraw.Draw(frame)
    monitor_bbox = (40, 40, 210, 190)
    draw.rectangle(monitor_bbox, fill=(6, 6, 8))
    phone = Image.new("RGBA", (200, 340), (0, 0, 0, 0))
    phone_draw = ImageDraw.Draw(phone)
    phone_draw.rounded_rectangle(
        (0, 0, 199, 339), radius=22, fill=(0x16, 0x1A, 0x26, 255)
    )
    colors = (
        (224, 52, 48),
        (34, 168, 82),
        (40, 92, 214),
        (238, 188, 32),
        (146, 62, 210),
        (26, 184, 198),
    )
    centers = ((45, 90), (100, 90), (155, 90), (45, 250), (100, 250), (155, 250))
    half = 22
    for (center_x, center_y), color in zip(centers, colors, strict=True):
        phone_draw.rounded_rectangle(
            (
                center_x - half,
                center_y - half,
                center_x + half,
                center_y + half,
            ),
            radius=8,
            fill=(*color, 255),
        )
    rotated = phone.rotate(12.0, resample=Image.BICUBIC, expand=True)
    left = 430 - rotated.width // 2
    top = 250 - rotated.height // 2
    frame.paste(rotated, (left, top), rotated)
    phone_bbox = (left, top, left + rotated.width, top + rotated.height)
    return frame, phone_bbox, monitor_bbox


def test_detect_dark_screens_and_split_dark_mode_grid() -> None:
    frame, phone_bbox, monitor_bbox = _tilted_dark_phone_scene()

    screens = detect_dark_screens(frame)
    assert len(screens) == 1
    box = screens[0]
    assert box.source == "screen"
    assert box.label == "cell phone"
    assert compute_iou(box.bbox, phone_bbox) > 0.70
    assert compute_iou(box.bbox, monitor_bbox) < 0.10

    subjects = split_container_subjects(
        frame,
        DetectedBox(box.bbox, box.score, "ssd", "cell phone"),
        max_sub_boxes=12,
    )
    assert len(subjects) == 6
    assert all(subject.source == "sub_split" for subject in subjects)
    assert all(subject.label == "cell phone:item" for subject in subjects)
    for first_index, first in enumerate(subjects):
        for second in subjects[first_index + 1 :]:
            assert compute_iou(first.bbox, second.bbox) < 0.40


def test_dual_cue_saliency_finds_small_colorful_toy_next_to_blinds() -> None:
    frame = Image.new("RGB", (960, 720), (176, 176, 170))
    draw = ImageDraw.Draw(frame)
    # High-contrast neutral window blinds covering the left edge.
    draw.rectangle((0, 0, 320, 719), fill=(236, 236, 236))
    for y in range(0, 720, 36):
        draw.rectangle((0, y, 320, y + 18), fill=(18, 18, 18))
    draw.rectangle((0, 0, 320, 719), outline=(70, 70, 70), width=6)
    # Dark, low-saturation monitor face that must not feed the color cue.
    draw.rectangle((600, 300, 900, 560), fill=(30, 32, 44))
    draw.rectangle((620, 320, 880, 540), fill=(24, 26, 38))
    # Small (~4% of the frame) purple/green plush toy.
    toy_truth = (350, 330, 520, 500)
    draw.rounded_rectangle((360, 340, 510, 490), radius=30, fill=(142, 58, 182))
    draw.ellipse((432, 380, 492, 440), fill=(58, 172, 82))
    draw.ellipse((378, 372, 418, 412), fill=(58, 172, 82))

    detector = SubjectDetector(detect_mode="saliency", pretrained=False)
    boxes = detector.detect(frame, mode="saliency", max_subjects=8)

    assert boxes
    assert all(box.source == "saliency" for box in boxes)
    best_overlap = max(compute_iou(box.bbox, toy_truth) for box in boxes)
    assert best_overlap > 0.45


def test_detect_and_classify_applies_exif_transpose() -> None:
    image = Image.new("RGB", (120, 80), (200, 120, 80))
    ImageDraw.Draw(image).rectangle((30, 20, 90, 60), fill=(40, 160, 90))
    rotated = image.rotate(90, expand=True)
    assert rotated.size == (80, 120)
    exif = Image.Exif()
    exif[274] = 6
    buffer = io.BytesIO()
    rotated.save(buffer, format="JPEG", exif=exif)

    result = detect_and_classify(
        buffer.getvalue(),
        None,
        None,
        detector=_SingleBoxDetector(),
        clip_classifier=_StaticBackgroundCLIP(),
        model_id="clip_real_toy",
        detect_mode="auto",
        include_annotated=False,
    )

    assert result["image_size"] == [120, 80]


def test_large_furniture_ssd_box_does_not_suppress_saliency_subjects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src import detector as detector_module

    image = Image.new("RGB", (400, 300), (236, 232, 224))
    draw = ImageDraw.Draw(image)
    draw.rectangle((30, 60, 150, 250), fill=(205, 48, 42))
    draw.ellipse((250, 60, 370, 230), fill=(34, 94, 185))
    truth_left = (30, 60, 150, 250)
    truth_right = (250, 60, 370, 230)

    # Giant "bed" covers nearly the whole frame: it must not swallow the toys.
    giant_bed = DetectedBox((0, 0, 400, 300), 0.90, "ssd", "bed")
    monkeypatch.setattr(detector_module, "detect_bright_screens", lambda img: [])
    monkeypatch.setattr(detector_module, "detect_dark_screens", lambda img: [])

    detector = SubjectDetector(pretrained=False, device="cpu")
    monkeypatch.setattr(detector, "_detect_ssd", lambda img: [giant_bed])

    boxes = detector.detect(image, mode="auto", max_subjects=12)
    subjects = [box for box in boxes if box.source == "saliency"]
    assert len(subjects) == 2
    overlaps = [
        max(compute_iou(box.bbox, truth_left), compute_iou(box.bbox, truth_right))
        for box in subjects
    ]
    assert all(overlap > 0.45 for overlap in overlaps)
    assert compute_iou(subjects[0].bbox, subjects[1].bbox) < 0.10


def test_dehaze_glare_crop_triggers_only_on_washed_out_glare() -> None:
    from src.detector import _dehaze_glare_crop

    # Foggy, washed-out gradient: bright floor (p05 > 70) with ~90 luma span.
    foggy_gradient = np.tile(
        np.linspace(75, 165, 256, dtype=np.float32).astype(np.uint8), (64, 1)
    )
    foggy = Image.fromarray(np.dstack([foggy_gradient] * 3))
    dehazed = _dehaze_glare_crop(foggy)
    assert dehazed is not None
    before = np.asarray(foggy.convert("L"), dtype=np.float32)
    after = np.asarray(dehazed.convert("L"), dtype=np.float32)
    assert after.std() > before.std() * 1.2
    assert (after.max() - after.min()) > (before.max() - before.min())

    # Normal full-contrast gradient: dark floor, do not touch.
    normal_gradient = np.tile(
        np.linspace(0, 255, 256, dtype=np.float32).astype(np.uint8), (64, 1)
    )
    normal = Image.fromarray(np.dstack([normal_gradient] * 3))
    assert _dehaze_glare_crop(normal) is None

    # Flat solid-color synthetic image (span == 0) must never trigger.
    flat = Image.new("RGB", (64, 64), (120, 140, 160))
    assert _dehaze_glare_crop(flat) is None


class _RotationRescueCLIP:
    model_id = "clip_real_toy"
    model_name = "rotation rescue test"
    backend = "open_clip"
    format = "clip_vit_b16"
    device = "cpu"

    def __init__(self) -> None:
        self.batch_calls = 0
        self.rotation_calls = 0

    def _response(self, probability: float) -> dict[str, object]:
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "backend": self.backend,
            "format": self.format,
            "device": "cpu",
            "supports_gradcam": False,
            "latency_ms": 1.0,
            "is_background": False,
            "text_margin": 0.045,
            "gradcam_image_b64": None,
            "predictions": [
                {"class_name": "001_bulbasaur", "probability": probability},
                {"class_name": "002_ivysaur", "probability": 0.12},
            ],
        }

    def predict_pil_batch(self, images, *, topk: int = 3, use_tta: bool = True):
        del topk
        if use_tta:
            self.batch_calls += 1
            probability = 0.30
        else:
            self.rotation_calls += 1
            probability = 0.62
        return [self._response(probability) for _ in images]


def test_detect_and_classify_rotation_rescue_accepts_decisive_upright_match() -> None:
    image = Image.new("RGB", (64, 64), (70, 180, 100))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    clip = _RotationRescueCLIP()

    result = detect_and_classify(
        buffer.getvalue(),
        None,
        None,
        detector=_SingleBoxDetector(),
        clip_classifier=clip,
        model_id="clip_real_toy",
        detect_mode="center_box",
        min_confidence=0.40,
        topk=2,
    )

    assert clip.batch_calls == 1
    assert clip.rotation_calls == 1
    subject = result["subjects"][0]
    assert subject["confidence"] == pytest.approx(0.62)
    assert subject["display_name"] == "001_bulbasaur"


def test_detect_bezel_framed_screens_catches_pastel_phone_not_glasses() -> None:
    # Warm beige room containing a black-bezel phone with a pastel pink-blue
    # gradient wallpaper and 9 colorful sticker squares inside.
    frame = Image.new("RGB", (480, 640), (185, 168, 145))
    draw = ImageDraw.Draw(frame)
    phone_bbox = (110, 90, 370, 540)
    draw.rounded_rectangle(phone_bbox, radius=28, fill=(20, 20, 22))
    sx1, sy1, sx2, sy2 = 122, 102, 358, 528
    sw, sh = sx2 - sx1, sy2 - sy1
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    t = 0.5 * (xx / max(1, sw - 1)) + 0.5 * (yy / max(1, sh - 1))
    grad = np.zeros((sh, sw, 3), dtype=np.uint8)
    grad[..., 0] = np.clip(236 * (1 - t) + 170 * t, 0, 255).astype(np.uint8)
    grad[..., 1] = np.clip(188 * (1 - t) + 210 * t, 0, 255).astype(np.uint8)
    grad[..., 2] = np.clip(212 * (1 - t) + 240 * t, 0, 255).astype(np.uint8)
    frame.paste(Image.fromarray(grad), (sx1, sy1))
    sticker_colors = (
        (228, 74, 72),
        (244, 196, 60),
        (78, 164, 228),
        (168, 98, 212),
        (82, 196, 128),
        (242, 142, 68),
        (92, 108, 204),
        (232, 122, 168),
        (76, 188, 196),
    )
    for row in range(3):
        for col in range(3):
            cx = sx1 + int((col + 0.5) * sw / 3)
            cy = sy1 + int((row + 0.5) * sh / 3)
            color = sticker_colors[row * 3 + col]
            draw.rounded_rectangle(
                (cx - 24, cy - 28, cx + 24, cy + 28), radius=10, fill=color
            )

    boxes = detect_bezel_framed_screens(frame)
    assert len(boxes) == 1
    assert boxes[0].source == "screen"
    assert boxes[0].label == "cell phone"
    assert compute_iou(boxes[0].bbox, phone_bbox) >= 0.65

    # Skin-colored scene with two eyeglasses rings: flat interior and thin frames.
    glasses = Image.new("RGB", (480, 640), (212, 178, 154))
    gdraw = ImageDraw.Draw(glasses)
    gdraw.ellipse((110, 270, 220, 350), outline=(22, 22, 24), width=8)
    gdraw.ellipse((260, 270, 370, 350), outline=(22, 22, 24), width=8)
    gdraw.line((220, 305, 260, 305), fill=(22, 22, 24), width=6)

    assert detect_bezel_framed_screens(glasses) == []


class _ColorKeyedCLIP:
    """Offline CLIP stub that labels a crop by its center-pixel colour."""

    model_id = "clip_real_toy"
    model_name = "colour keyed stub"
    backend = "open_clip"
    format = "clip_vit_b16"
    device = "cpu"

    def __init__(self, color_map: dict[tuple[int, int, int], tuple[str, float]]) -> None:
        self._color_map = {tuple(color): value for color, value in color_map.items()}

    def _response(self, slug: str, probability: float) -> dict[str, object]:
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "backend": self.backend,
            "format": self.format,
            "device": "cpu",
            "supports_gradcam": False,
            "latency_ms": 1.0,
            "is_background": False,
            "background_prob": 0.01,
            "text_margin": 0.05,
            "gradcam_image_b64": None,
            "predictions": [
                {"class_name": slug, "probability": probability},
                {"class_name": "001_bulbasaur", "probability": 0.02},
            ],
        }

    def predict_bytes(self, image_bytes: bytes, *, topk: int = 3) -> dict[str, object]:
        del topk
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        pixel = image.getpixel((image.width // 2, image.height // 2))
        best_color = None
        best_dist = None
        for color in self._color_map:
            dist = sum((int(a) - int(b)) ** 2 for a, b in zip(pixel, color))
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_color = color
        slug, probability = self._color_map[best_color]
        return self._response(slug, probability)


class _DedupSingleSpeciesDetector:
    """Returns overlapping ssd / saliency / center_box boxes for one Snorlax."""

    def detect(self, image: Image.Image, *, mode=None, max_subjects=None):
        del image, mode, max_subjects
        return [
            DetectedBox((6, 6, 394, 394), 0.99, "center_box", "center"),
            DetectedBox((20, 220, 380, 390), 0.97, "saliency", "foreground"),
            DetectedBox((300, 40, 340, 80), 0.95, "ssd", "object"),
        ]


def test_dedup_single_species_collapses_duplicate_boxes_to_tightest(
    tmp_path: Path,
) -> None:
    database = PokedexDB(tmp_path / "dedup_single.db")
    for pokemon_id, slug, name_zh, name_en in (
        (143, "143_snorlax", "卡比兽", "Snorlax"),
        (25, "025_pikachu", "皮卡丘", "Pikachu"),
        (1, "001_bulbasaur", "妙蛙种子", "Bulbasaur"),
    ):
        database.upsert_pokemon(
            {
                "id": pokemon_id,
                "slug": slug,
                "name_zh": name_zh,
                "name_en": name_en,
                "types": ["normal"],
            }
        )

    # Base colour -> center_box crop; saliency + ssd crops painted distinctly.
    base_color = (60, 70, 80)
    saliency_color = (150, 40, 40)
    ssd_color = (30, 120, 60)
    image = Image.new("RGB", (400, 400), base_color)
    draw = ImageDraw.Draw(image)
    draw.rectangle((20, 220, 380, 390), fill=saliency_color)
    draw.rectangle((300, 40, 340, 80), fill=ssd_color)

    clip = _ColorKeyedCLIP(
        {
            base_color: ("143_snorlax", 0.90),
            saliency_color: ("143_snorlax", 0.89),
            ssd_color: ("143_snorlax", 0.88),
        }
    )
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    result = detect_and_classify(
        buffer.getvalue(),
        None,
        database,
        detector=_DedupSingleSpeciesDetector(),
        clip_classifier=clip,
        model_id="clip_real_toy",
        detect_mode="auto",
        min_confidence=0.5,
        topk=2,
        include_annotated=False,
    )

    assert result["num_recognized"] == 1
    recognized = [s for s in result["subjects"] if s["is_pokemon"]]
    assert len(recognized) == 1
    survivor = recognized[0]
    assert survivor["top_pokemon"]["slug"] == "143_snorlax"
    # The tight ssd box wins; the large fallback center_box is dropped.
    assert survivor["detector_source"] == "ssd"
    assert tuple(survivor["bbox"]) == pad_and_clamp_box((300, 40, 340, 80), 400, 400)


class _DedupMultiSpeciesDetector:
    """Returns one outer screen container enclosing 3 stickers + 1 duplicate."""

    def detect(self, image: Image.Image, *, mode=None, max_subjects=None):
        del image, mode, max_subjects
        return [
            DetectedBox((20, 20, 380, 380), 0.30, "screen", "cell phone:container"),
            DetectedBox((60, 60, 140, 140), 0.95, "sub_split", "cell phone:item"),
            DetectedBox((240, 60, 320, 140), 0.95, "sub_split", "cell phone:item"),
            DetectedBox((60, 240, 140, 320), 0.95, "sub_split", "cell phone:item"),
            # Duplicate overlapping the first Vaporeon sticker.
            DetectedBox((70, 70, 150, 150), 0.95, "sub_split", "cell phone:item"),
        ]


def test_dedup_multi_species_drops_outer_container_and_keeps_distinct_stickers(
    tmp_path: Path,
) -> None:
    database = PokedexDB(tmp_path / "dedup_multi.db")
    for pokemon_id, slug, name_zh, name_en in (
        (133, "133_eevee", "伊布", "Eevee"),
        (134, "134_vaporeon", "水伊布", "Vaporeon"),
        (135, "135_jolteon", "雷伊布", "Jolteon"),
        (136, "136_flareon", "火伊布", "Flareon"),
        (1, "001_bulbasaur", "妙蛙种子", "Bulbasaur"),
    ):
        database.upsert_pokemon(
            {
                "id": pokemon_id,
                "slug": slug,
                "name_zh": name_zh,
                "name_en": name_en,
                "types": ["normal"],
            }
        )

    eevee_color = (45, 45, 48)
    vaporeon_color = (200, 60, 60)
    jolteon_color = (60, 150, 70)
    flareon_color = (220, 180, 40)
    image = Image.new("RGB", (400, 400), eevee_color)
    draw = ImageDraw.Draw(image)
    draw.rectangle((60, 60, 140, 140), fill=vaporeon_color)
    draw.rectangle((240, 60, 320, 140), fill=jolteon_color)
    draw.rectangle((60, 240, 140, 320), fill=flareon_color)

    clip = _ColorKeyedCLIP(
        {
            eevee_color: ("133_eevee", 0.90),
            vaporeon_color: ("134_vaporeon", 0.90),
            jolteon_color: ("135_jolteon", 0.90),
            flareon_color: ("136_flareon", 0.90),
        }
    )
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    result = detect_and_classify(
        buffer.getvalue(),
        None,
        database,
        detector=_DedupMultiSpeciesDetector(),
        clip_classifier=clip,
        model_id="clip_real_toy",
        detect_mode="auto",
        min_confidence=0.5,
        topk=2,
        include_annotated=False,
    )

    assert result["num_recognized"] == 3
    recognized = [s for s in result["subjects"] if s["is_pokemon"]]
    assert len(recognized) == 3
    assert {s["top_pokemon"]["slug"] for s in recognized} == {
        "134_vaporeon",
        "135_jolteon",
        "136_flareon",
    }
    assert all(s["detector_source"] == "sub_split" for s in recognized)


def _circle_disc_rgb(
    size: int,
    radius: int,
    top_rgb: tuple[float, float, float],
    bottom_rgb: tuple[float, float, float],
) -> tuple[Image.Image, int, int]:
    """Return a background image with a vertical-gradient disc drawn on it."""
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[:] = (238, 238, 234)
    yy, xx = np.mgrid[0:size, 0:size]
    cx = cy = size // 2
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius
    t = np.clip((yy - (cy - radius)) / (2.0 * radius), 0.0, 1.0)
    top = np.array(top_rgb, dtype=np.float64)
    bottom = np.array(bottom_rgb, dtype=np.float64)
    grad = top[None, None, :] * (1.0 - t[..., None]) + bottom[None, None, :] * t[
        ..., None
    ]
    canvas[mask] = grad[mask].astype(np.uint8)
    return Image.fromarray(canvas), cx, cy


def test_detect_bezel_framed_screens_rejects_circle_pokeball_and_cartoon_outline() -> None:
    # Circular Pokéball-like disc: multicolor gradient interior + dark ring.
    pokeball, pb_cx, pb_cy = _circle_disc_rgb(
        400, 112, (214.0, 44.0, 40.0), (250.0, 250.0, 248.0)
    )
    pb_draw = ImageDraw.Draw(pokeball)
    pb_draw.ellipse(
        (pb_cx - 112, pb_cy - 112, pb_cx + 112, pb_cy + 112),
        outline=(20, 20, 22),
        width=8,
    )
    pb_draw.ellipse(
        (pb_cx - 20, pb_cy - 20, pb_cx + 20, pb_cy + 20),
        outline=(20, 20, 22),
        width=6,
    )
    assert detect_bezel_framed_screens(pokeball) == []

    # Kirby-like circular cartoon: pink gradient body with dark outline.
    kirby, kb_cx, kb_cy = _circle_disc_rgb(
        400, 112, (250.0, 190.0, 216.0), (232.0, 118.0, 176.0)
    )
    kb_draw = ImageDraw.Draw(kirby)
    kb_draw.ellipse(
        (kb_cx - 112, kb_cy - 112, kb_cx + 112, kb_cy + 112),
        outline=(18, 18, 20),
        width=8,
    )
    kb_draw.ellipse((kb_cx - 50, kb_cy - 40, kb_cx - 26, kb_cy - 6), fill=(20, 20, 22))
    kb_draw.ellipse((kb_cx + 26, kb_cy - 40, kb_cx + 50, kb_cy - 6), fill=(20, 20, 22))
    kb_draw.ellipse((kb_cx - 70, kb_cy + 30, kb_cx - 40, kb_cy + 52), fill=(226, 96, 120))
    kb_draw.ellipse((kb_cx + 40, kb_cy + 30, kb_cx + 70, kb_cy + 52), fill=(226, 96, 120))
    assert detect_bezel_framed_screens(kirby) == []

    # Tilted rectangular black-bezel phone with colorful content is still caught.
    frame = Image.new("RGB", (480, 560), (185, 168, 145))
    phone = Image.new("RGBA", (220, 360), (0, 0, 0, 0))
    phone_draw = ImageDraw.Draw(phone)
    phone_draw.rounded_rectangle((0, 0, 219, 359), radius=24, fill=(16, 17, 20, 255))
    phone_draw.rectangle((14, 20, 206, 340), fill=(248, 247, 244, 255))
    blocks = (
        (222, 54, 48),
        (36, 168, 84),
        (42, 92, 214),
        (238, 188, 32),
        (146, 62, 210),
        (26, 184, 198),
        (236, 120, 90),
        (90, 190, 120),
        (120, 120, 230),
    )
    for row in range(3):
        for col in range(3):
            bx = 30 + col * 60
            by = 40 + row * 100
            phone_draw.rounded_rectangle(
                (bx, by, bx + 46, by + 60),
                radius=10,
                fill=(*blocks[row * 3 + col], 255),
            )
    rotated = phone.rotate(14.0, resample=Image.BICUBIC, expand=True)
    left = 240 - rotated.width // 2
    top = 280 - rotated.height // 2
    frame.paste(rotated, (left, top), rotated)
    phone_bbox = (left, top, left + rotated.width, top + rotated.height)

    boxes = detect_bezel_framed_screens(frame)
    assert len(boxes) == 1
    assert boxes[0].source == "screen"
    assert boxes[0].label == "cell phone"
    assert compute_iou(boxes[0].bbox, phone_bbox) >= 0.55


def test_edge_collage_split_tilted_striped_bezel_phone_and_no_grid_on_tcg_card() -> None:
    # A tilted, dark-bezel phone filled with horizontal colour stripes: the
    # stripe-shaped foreground components are all rejected, so the PCA-aligned
    # interior tile grid must emit nine tight sub_split boxes.
    frame = Image.new("RGB", (520, 660), (60, 48, 40))
    phone = Image.new("RGBA", (240, 420), (0, 0, 0, 0))
    phone_draw = ImageDraw.Draw(phone)
    phone_draw.rounded_rectangle((0, 0, 239, 419), radius=24, fill=(15, 16, 19, 255))
    phone_draw.rectangle((16, 22, 224, 398), fill=(250, 250, 248, 255))
    stripe_colors = (
        (220, 50, 60),
        (240, 150, 40),
        (240, 220, 60),
        (60, 170, 90),
        (40, 150, 200),
        (70, 80, 200),
        (150, 70, 190),
    )
    y = 22
    stripe_index = 0
    while y < 398:
        phone_draw.rectangle(
            (16, y, 224, min(398, y + 20)),
            fill=stripe_colors[stripe_index % len(stripe_colors)],
        )
        y += 20
        stripe_index += 1
    rotated = phone.rotate(12.0, resample=Image.BICUBIC, expand=True)
    left = (frame.width - rotated.width) // 2
    top = (frame.height - rotated.height) // 2
    frame.paste(rotated, (left, top), rotated)
    region = np.asarray(
        frame.crop((left, top, left + rotated.width, top + rotated.height)),
        dtype=np.float32,
    )

    boxes = _edge_collage_split(region, (left, top), "phone", 12)

    assert len(boxes) == 9
    assert all(box.source == "sub_split" for box in boxes)
    assert all(box.label == "phone:item" for box in boxes)
    for box in boxes:
        x1, y1, x2, y2 = box.bbox
        assert x2 - x1 < rotated.width * 0.75
        assert y2 - y1 < rotated.height * 0.75
        assert x2 - x1 >= 10 and y2 - y1 >= 10

    # A bezel-less yellow TCG card must stay intact (no blind 3x3 grid slicing).
    card = Image.new("RGB", (400, 560), (210, 208, 202))
    card_draw = ImageDraw.Draw(card)
    card_draw.rectangle((60, 60, 340, 500), fill=(238, 206, 66))
    card_region = np.asarray(card.crop((60, 60, 340, 500)), dtype=np.float32)

    card_boxes = _edge_collage_split(card_region, (60, 60), "card", 12)
    assert len(card_boxes) < 2


def test_auto_boxes_residual_saliency_recovers_uncovered_plush_next_to_ssd(
    monkeypatch,
) -> None:
    monkeypatch.setattr(detector_module, "detect_bright_screens", lambda image: [])
    monkeypatch.setattr(detector_module, "detect_dark_screens", lambda image: [])
    monkeypatch.setattr(
        detector_module, "detect_bezel_framed_screens", lambda image: []
    )

    frame = Image.new("RGB", (500, 260), (232, 230, 224))
    draw = ImageDraw.Draw(frame)
    draw.rectangle((45, 85, 135, 175), fill=(220, 45, 45))
    draw.rectangle((205, 85, 295, 175), fill=(40, 165, 70))
    draw.rectangle((365, 85, 455, 175), fill=(45, 80, 220))
    right_truth = (365, 85, 455, 175)

    detector = SubjectDetector(pretrained=False, device="cpu")
    ssd_boxes = [
        DetectedBox((45, 85, 135, 175), 0.9, "ssd", "teddy bear"),
        DetectedBox((205, 85, 295, 175), 0.9, "ssd", "teddy bear"),
    ]
    monkeypatch.setattr(detector, "_detect_ssd", lambda image: list(ssd_boxes))

    boxes = detector._auto_boxes(frame, max_subjects=12)

    def horizontal_coverage(
        box: tuple[int, int, int, int], truth: tuple[int, int, int, int]
    ) -> float:
        overlap = min(box[2], truth[2]) - max(box[0], truth[0])
        return max(0.0, overlap) / max(1, truth[2] - truth[0])

    saliency = [box for box in boxes if box.source == "saliency"]
    assert any(
        compute_iou(box.bbox, right_truth) > 0.45
        or horizontal_coverage(box.bbox, right_truth) >= 0.70
        for box in saliency
    )


def _thumb_broken_bezel_phone_scene() -> (
    tuple[Image.Image, tuple[int, int, int, int]]
):
    """Tilted black-bezel pastel phone with 9 stickers and two skin thumbs.

    The two warm skin-coloured thumbs break the left *and* right bezel rails,
    so the intact-bezel Stage-1 probe fails and the thumb-bridged Stage-2 pass
    must recover the screen interior.
    """
    frame = Image.new("RGB", (960, 720), (185, 168, 145))
    draw = ImageDraw.Draw(frame)
    phone_bbox = (300, 90, 660, 630)
    draw.rounded_rectangle(phone_bbox, radius=34, fill=(20, 20, 22))
    sx1, sy1, sx2, sy2 = 316, 106, 644, 614
    sw, sh = sx2 - sx1, sy2 - sy1
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    t = 0.5 * (xx / max(1, sw - 1)) + 0.5 * (yy / max(1, sh - 1))
    grad = np.zeros((sh, sw, 3), dtype=np.uint8)
    grad[..., 0] = np.clip(236 * (1 - t) + 170 * t, 0, 255).astype(np.uint8)
    grad[..., 1] = np.clip(188 * (1 - t) + 210 * t, 0, 255).astype(np.uint8)
    grad[..., 2] = np.clip(212 * (1 - t) + 240 * t, 0, 255).astype(np.uint8)
    frame.paste(Image.fromarray(grad), (sx1, sy1))
    sticker_colors = (
        (228, 74, 72),
        (244, 196, 60),
        (78, 164, 228),
        (168, 98, 212),
        (82, 196, 128),
        (242, 142, 68),
        (92, 108, 204),
        (232, 122, 168),
        (76, 188, 196),
    )
    for row in range(3):
        for col in range(3):
            cx = sx1 + int((col + 0.5) * sw / 3)
            cy = sy1 + int((row + 0.5) * sh / 3)
            color = sticker_colors[row * 3 + col]
            draw.rounded_rectangle(
                (cx - 20, cy - 24, cx + 20, cy + 24), radius=8, fill=color
            )
    skin = (224, 172, 140)
    thumb_cy = 360
    draw.ellipse(
        (phone_bbox[0] - 16, thumb_cy - 30, phone_bbox[0] + 26, thumb_cy + 30),
        fill=skin,
    )
    draw.ellipse(
        (phone_bbox[2] - 26, thumb_cy - 30, phone_bbox[2] + 16, thumb_cy + 30),
        fill=skin,
    )
    return frame, phone_bbox


def test_detect_bezel_framed_screens_bridges_thumb_gaps_on_bezel() -> None:
    frame, phone_bbox = _thumb_broken_bezel_phone_scene()

    boxes = detect_bezel_framed_screens(frame)
    assert len(boxes) == 1
    assert boxes[0].source == "screen"
    assert boxes[0].label == "cell phone"
    assert compute_iou(boxes[0].bbox, phone_bbox) >= 0.65

    left, top, right, bottom = phone_bbox
    region = np.asarray(
        frame.crop((left, top, right, bottom)), dtype=np.float32
    )
    sub_boxes = _edge_collage_split(region, (left, top), "phone", 16)
    assert len(sub_boxes) == 9
    assert all(box.source == "sub_split" for box in sub_boxes)


def _dark_tile_with_pattern_and_blank_monitor() -> (
    tuple[Image.Image, tuple[int, int, int, int], tuple[int, int, int, int]]
):
    """Bright grid with a dark navy patterned tile and a blank dark monitor."""
    frame = Image.new("RGB", (720, 720), (238, 238, 234))
    draw = ImageDraw.Draw(frame)
    for x in range(0, 720, 120):
        draw.line((x, 0, x, 720), fill=(226, 226, 222), width=3)
    for y in range(0, 720, 120):
        draw.line((0, y, 720, y), fill=(226, 226, 222), width=3)
    tile = (140, 180, 380, 420)
    draw.rectangle(tile, fill=(48, 56, 78))
    cx = (tile[0] + tile[2]) // 2
    cy = (tile[1] + tile[3]) // 2
    # Umbreon-like dark character: black body + ears + gold rings.
    draw.ellipse((cx - 78, cy - 40, cx + 78, cy + 70), fill=(10, 10, 14))
    draw.polygon(
        [(cx - 70, cy - 30), (cx - 98, cy - 95), (cx - 30, cy - 55)],
        fill=(8, 8, 12),
    )
    draw.polygon(
        [(cx + 70, cy - 30), (cx + 98, cy - 95), (cx + 30, cy - 55)],
        fill=(8, 8, 12),
    )
    for radius in (26, 44, 60):
        draw.ellipse(
            (cx - radius, cy - radius + 14, cx + radius, cy + radius + 14),
            outline=(214, 170, 42),
            width=6,
        )
    draw.ellipse((cx - 16, cy - 46, cx + 16, cy - 14), outline=(214, 170, 42), width=5)
    draw.ellipse((cx - 30, cy - 8, cx - 14, cy + 8), fill=(200, 40, 40))
    draw.ellipse((cx + 14, cy - 8, cx + 30, cy + 8), fill=(200, 40, 40))
    # Uniform solid dark blank monitor flush to the top-right frame edge.
    monitor = (560, 0, 719, 190)
    draw.rectangle(monitor, fill=(22, 24, 28))
    return frame, tile, monitor


def test_saliency_weber_cue_catches_dark_subject_on_dark_tile_not_blank_monitor() -> None:
    frame, tile, monitor = _dark_tile_with_pattern_and_blank_monitor()

    detector = SubjectDetector(detect_mode="saliency", pretrained=False)
    boxes = detector.detect(frame, mode="saliency", max_subjects=20)

    assert boxes
    assert all(box.source == "saliency" for box in boxes)
    # The dark-on-dark patterned character/tile must be found ...
    assert max(compute_iou(box.bbox, tile) for box in boxes) > 0.45
    # ... while the flat uniform dark monitor must never be a standalone hit.
    assert all(compute_iou(box.bbox, monitor) <= 0.60 for box in boxes)


class _TwoBoxDetector:
    def detect(self, image: Image.Image, *, mode=None, max_subjects=None):
        del image, mode, max_subjects
        return [
            DetectedBox((4, 4, 24, 24), 1.0, "center_box", "center"),
            DetectedBox((28, 4, 48, 24), 1.0, "center_box", "center"),
        ]


class _ConfidentBatchCLIP:
    """Batched stub: box 0 confident (0.85), box 1 uncertain (0.35)."""

    model_id = "clip_real_toy"
    model_name = "batched confident clip"
    backend = "open_clip"
    format = "clip_vit_b16"
    device = "cpu"

    def __init__(self) -> None:
        self.batch_calls = 0

    def _response(self, probability: float) -> dict[str, object]:
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "backend": self.backend,
            "format": self.format,
            "device": "cpu",
            "supports_gradcam": False,
            "latency_ms": 1.0,
            "is_background": False,
            "background_prob": 0.02,
            "text_margin": 0.05,
            "art_max": 0.9,
            "gradcam_image_b64": None,
            "predictions": [
                {"class_name": "001_bulbasaur", "probability": probability},
            ],
        }

    def predict_pil_batch(self, images, *, topk: int = 3, use_tta: bool = True):
        del topk, use_tta
        self.batch_calls += 1
        count = len(images)
        if count == 2:
            probabilities = [0.85, 0.35]
        else:
            probabilities = [0.10] * count
        return [self._response(p) for p in probabilities]

    def predict_pil(self, image, *, topk: int = 3, matted_rgb=None):
        raise AssertionError("matting rescue must be skipped in fast mode")

    def predict_bytes(self, image_bytes: bytes, *, topk: int = 3):
        raise AssertionError("batched path expected")


class _CountingMatterStub:
    def __init__(self) -> None:
        self.calls = 0

    def matte_crop(self, crop, **kwargs):  # noqa: ANN001
        self.calls += 1
        raise AssertionError("matting must not run when a subject is confident")


def test_fast_mode_skips_matting_when_subject_already_confident() -> None:
    image = Image.new("RGB", (64, 64), (120, 140, 160))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    clip = _ConfidentBatchCLIP()
    matter = _CountingMatterStub()

    result = detect_and_classify(
        buffer.getvalue(),
        None,
        None,
        detector=_TwoBoxDetector(),
        clip_classifier=clip,
        model_id="clip_real_toy",
        detect_mode="center_box",
        min_confidence=0.4,
        topk=3,
        matter=matter,
        max_matting_boxes=2,
        fast_mode=True,
        include_annotated=False,
    )

    assert matter.calls == 0
    assert len(result["subjects"]) == 2


class _VisualCertainCLIP:
    """Stub CLIP exposing art_max/background_prob for multi-way softmax rescue."""

    model_id = "clip_real_toy"
    model_name = "SigLIP-2 ViT-B-16 (Real Toy)"
    backend = "open_clip"
    format = "clip_vit_b16"
    device = "cpu"

    def __init__(
        self,
        *,
        art_max: float,
        text_margin: float,
        background_prob: float,
        is_background: bool = False,
        top1: float = 0.19,
    ) -> None:
        self._art_max = art_max
        self._text_margin = text_margin
        self._background_prob = background_prob
        self._is_background = is_background
        self._top1 = top1

    def predict_bytes(self, image_bytes: bytes, *, topk: int = 3):
        del image_bytes
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "backend": self.backend,
            "format": self.format,
            "device": "cpu",
            "supports_gradcam": False,
            "latency_ms": 1.0,
            "is_background": self._is_background,
            "background_prob": self._background_prob,
            "art_max": self._art_max,
            "text_margin": self._text_margin,
            "gradcam_image_b64": None,
            "predictions": [
                {"class_name": "143_snorlax", "probability": self._top1},
                {"class_name": "001_bulbasaur", "probability": 0.15},
                {"class_name": "025_pikachu", "probability": 0.05},
            ][:topk],
        }


def test_visual_certain_accepted_rescues_paradox_multiway_softmax(
    tmp_path: Path,
) -> None:
    database = PokedexDB(tmp_path / "visual_certain.db")
    for pokemon_id, slug, name_zh, name_en in (
        (143, "143_snorlax", "卡比兽", "Snorlax"),
        (1, "001_bulbasaur", "妙蛙种子", "Bulbasaur"),
        (25, "025_pikachu", "皮卡丘", "Pikachu"),
    ):
        database.upsert_pokemon(
            {
                "id": pokemon_id,
                "slug": slug,
                "name_zh": name_zh,
                "name_en": name_en,
                "types": ["normal"],
            }
        )
    image = Image.new("RGB", (64, 64), (70, 100, 120))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    # Unambiguous artwork match (high art_max, positive margin, zero bg) with a
    # diluted multi-way softmax top1 -- rescued despite top1 < min_confidence.
    accepted = detect_and_classify(
        buffer.getvalue(),
        None,
        database,
        detector=_SingleBoxDetector(),
        clip_classifier=_VisualCertainCLIP(
            art_max=0.90, text_margin=0.11, background_prob=0.0, top1=0.19
        ),
        model_id="clip_real_toy",
        detect_mode="center_box",
        min_confidence=0.45,
        topk=3,
    )["subjects"][0]
    assert accepted["is_pokemon"] is True
    assert accepted["reject_reason"] is None
    assert accepted["top_pokemon"]["slug"] == "143_snorlax"

    # OOD lookalike (weak art_max, marginal margin, non-trivial bg) must stay
    # rejected even though top1 is identical.
    rejected = detect_and_classify(
        buffer.getvalue(),
        None,
        database,
        detector=_SingleBoxDetector(),
        clip_classifier=_VisualCertainCLIP(
            art_max=0.72, text_margin=0.01, background_prob=0.35, top1=0.19
        ),
        model_id="clip_real_toy",
        detect_mode="center_box",
        min_confidence=0.45,
        topk=3,
    )["subjects"][0]
    assert rejected["is_pokemon"] is False
    assert rejected["reject_reason"] == "low_confidence"


def test_detect_all_screens_skips_stage2_when_bright_screen_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage2_flags: list[bool] = []
    original = detector_module._find_bezel_enclosed_components

    def _spy(gray, sat, **kwargs):
        stage2_flags.append(kwargs.get("allow_stage2", True))
        return original(gray, sat, **kwargs)

    monkeypatch.setattr(
        detector_module, "_find_bezel_enclosed_components", _spy
    )

    # Bright tilted phone: bright detector already finds the screen, so the
    # bezel fallback must be told to skip the expensive Stage-2 thumb-bridging.
    bright_frame, _bright_bbox = _tilted_phone_scene()
    bright_boxes = detector_module._detect_all_screens(bright_frame)
    assert bright_boxes
    assert stage2_flags and stage2_flags[-1] is False

    # Thumb-broken pastel bezel phone: force bright/dark to find nothing (the
    # pastel-wallpaper situation they cannot solve), so the bezel detector is
    # still allowed to run Stage 2 and bridge the thumb gaps.
    monkeypatch.setattr(
        detector_module, "detect_bright_screens", lambda *a, **k: []
    )
    monkeypatch.setattr(
        detector_module, "detect_dark_screens", lambda *a, **k: []
    )
    stage2_flags.clear()
    hard_frame, _hard_bbox = _thumb_broken_bezel_phone_scene()
    hard_boxes = detector_module._detect_all_screens(hard_frame)
    assert hard_boxes
    assert stage2_flags and stage2_flags[-1] is True
