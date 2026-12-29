"""Offline tests for RMBG matting plus dual-stream CLIP and detector wiring."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.clip_engine import CLIPPokedexClassifier
from src.detector import DetectedBox, detect_and_classify
from src.matting import (
    INPUT_SIZE,
    MAX_FG_RATIO,
    MIN_BBOX_SPAN_RATIO,
    MIN_FG_RATIO,
    NEUTRAL_BG,
    RMBGSubjectMatter,
)
from src.pokedex_db import PokedexDB


# ---------------------------------------------------------------------------
# Fake ONNX session
# ---------------------------------------------------------------------------
class _NamedInput:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeSession:
    """Minimal stand-in for an onnxruntime InferenceSession."""

    def __init__(self, mask: np.ndarray, input_name: str = "images") -> None:
        self._mask = mask
        self._input_name = input_name
        self.feeds: dict[str, np.ndarray] = {}

    def get_inputs(self) -> list[_NamedInput]:
        return [_NamedInput(self._input_name)]

    def run(self, output_names, feeds):  # noqa: ANN001 - mimic ORT signature
        del output_names
        self.feeds = {key: np.array(value, copy=True) for key, value in feeds.items()}
        return [self._mask]


def _linear_mask() -> np.ndarray:
    row = np.linspace(0.0, 1.0, INPUT_SIZE[1], dtype=np.float32)
    mask = np.tile(row, (INPUT_SIZE[0], 1))
    return mask[None, None, :, :]


def test_rmbg_subject_matter_preprocess_and_tight_crop() -> None:
    # Black left half / white right half exercises the full [-0.5, 0.5] range.
    image = Image.new("RGB", (100, 80), (0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rectangle((50, 0, 99, 79), fill=(255, 255, 255))

    session = _FakeSession(_linear_mask())
    matter = RMBGSubjectMatter(_session=session)
    assert matter.available is True

    alpha = matter.predict_alpha(image)

    # 1) Preprocess: single NCHW float32 tensor at 1024x1024 in [-0.5, 0.5].
    captured = session.feeds["images"]
    assert captured.shape == (1, 3, 1024, 1024)
    assert captured.dtype == np.float32
    assert np.isclose(captured.min(), -0.5, atol=1e-3)
    assert np.isclose(captured.max(), 0.5, atol=1e-3)

    # 2) Alpha map returns original spatial size in [0, 1] as float32.
    assert alpha.shape == (80, 100)
    assert alpha.dtype == np.float32
    assert float(alpha.min()) >= 0.0 and float(alpha.max()) <= 1.0

    # 2b) Tighter guard constants keep real webcam subjects in range.
    assert MIN_FG_RATIO == 0.18
    assert MAX_FG_RATIO == 0.92
    assert MIN_BBOX_SPAN_RATIO == 0.35

    # 3) Tight crop + neutral-gray composite when fg_ratio is in range.
    alpha_block = np.zeros((80, 100), dtype=np.float32)
    alpha_block[20:60, 20:80] = 1.0
    comp, cutout, fg_ratio, applied = matter.apply_alpha_to_crop(image, alpha_block)
    assert applied is True
    assert MIN_FG_RATIO <= fg_ratio <= MAX_FG_RATIO
    assert comp.size[0] < 100 and comp.size[1] < 80
    assert cutout.size == comp.size
    # Padding area (outside the mask) becomes the neutral background color.
    assert comp.convert("RGB").getpixel((0, 0)) == NEUTRAL_BG
    # The RGBA cutout keeps transparency in that same padding area.
    assert cutout.getpixel((0, 0))[3] == 0

    # 4) Fallback (applied=False) on extreme foreground ratios.
    zero_comp, zero_cutout, zero_ratio, zero_applied = matter.apply_alpha_to_crop(
        image, np.zeros((80, 100), dtype=np.float32)
    )
    assert zero_applied is False
    assert zero_ratio == 0.0
    assert zero_comp.size == (100, 80)
    assert zero_cutout.size == (100, 80)

    one_comp, one_cutout, one_ratio, one_applied = matter.apply_alpha_to_crop(
        image, np.ones((80, 100), dtype=np.float32)
    )
    assert one_applied is False
    assert one_ratio == 1.0
    assert one_comp.size == (100, 80)
    assert one_cutout.size == (100, 80)

    # 5) A stray small corner blob (< 35% span) is rejected even when the
    #    foreground ratio itself is plausible.
    corner_blob = np.zeros((80, 100), dtype=np.float32)
    corner_blob[0:44, 0:34] = 1.0
    blob_ratio = float((corner_blob > 0.35).mean())
    assert MIN_FG_RATIO <= blob_ratio <= MAX_FG_RATIO
    assert 34 < 100 * MIN_BBOX_SPAN_RATIO
    blob_comp, blob_cutout, blob_ratio_out, blob_applied = (
        matter.apply_alpha_to_crop(image, corner_blob)
    )
    assert blob_applied is False
    assert blob_ratio_out == blob_ratio
    assert blob_comp.size == (100, 80)
    assert blob_cutout.size == (100, 80)

    # 6) matte_crop predicts alpha directly on the isolated crop (not the
    #    whole frame), so the held subject keeps its own mask.
    predicted_sizes: list[tuple[int, int]] = []
    original_predict = matter.predict_alpha

    def _recording_predict(crop_rgb: Image.Image) -> np.ndarray:
        predicted_sizes.append(crop_rgb.size)
        return original_predict(crop_rgb)

    matter.predict_alpha = _recording_predict  # type: ignore[method-assign]
    crop = image.crop((10, 10, 70, 60))  # 60x50, smaller than the frame
    crop_comp, crop_cutout, crop_ratio, crop_applied = matter.matte_crop(crop)
    assert predicted_sizes == [(60, 50)]
    assert crop_applied is True
    assert MIN_FG_RATIO <= crop_ratio <= MAX_FG_RATIO
    assert crop_cutout.size == crop_comp.size
    assert crop_comp.size[0] <= crop.size[0] and crop_comp.size[1] <= crop.size[1]

    # 7) matte_crop rejects a blob-only alpha (tiny corner) the same way.
    crop_corner_blob = np.zeros((50, 60), dtype=np.float32)
    crop_corner_blob[0:28, 0:20] = 1.0
    assert MIN_FG_RATIO <= float((crop_corner_blob > 0.35).mean())
    assert 20 < 60 * MIN_BBOX_SPAN_RATIO
    matter.predict_alpha = lambda _crop: crop_corner_blob  # type: ignore[method-assign]
    _bad_comp, _bad_cutout, _bad_ratio, bad_applied = matter.matte_crop(crop)
    assert bad_applied is False


# ---------------------------------------------------------------------------
# Offline CLIP encoder
# ---------------------------------------------------------------------------
class _OfflineCLIPEncoder:
    """Deterministic 8-D encoder that records batched view counts."""

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []
        self.text_calls = 0

    def encode_text(self, prompts: list[str]) -> torch.Tensor:
        self.text_calls += 1
        rows = []
        for prompt in prompts:
            vector = [0.0] * 8
            vector[sum(ord(character) for character in prompt) % 8] = 1.0
            rows.append(vector)
        return torch.tensor(rows, dtype=torch.float32)

    def _encode_one(self, image: Image.Image) -> list[float]:
        red, green, blue = image.convert("RGB").resize((1, 1)).getpixel((0, 0))
        vector = [0.0] * 8
        vector[0] = red / 255.0
        vector[1] = green / 255.0
        vector[2] = blue / 255.0
        if vector[0] + vector[1] + vector[2] == 0.0:
            vector[3] = 1.0
        return vector

    def encode_images(self, images: list[Image.Image]) -> torch.Tensor:
        self.batch_sizes.append(len(images))
        return torch.tensor([self._encode_one(image) for image in images], dtype=torch.float32)

    def encode_image(self, image: Image.Image) -> torch.Tensor:
        self.batch_sizes.append(1)
        return torch.tensor(self._encode_one(image), dtype=torch.float32)


def _three_pokemon_db(tmp_path: Path) -> PokedexDB:
    database = PokedexDB(tmp_path / "pokedex.db")
    for pokemon_id, slug, name_zh, name_en in (
        (1, "001_bulbasaur", "妙蛙种子", "Bulbasaur"),
        (4, "004_charmander", "小火龙", "Charmander"),
        (25, "025_pikachu", "皮卡丘", "Pikachu"),
    ):
        database.upsert_pokemon(
            {
                "id": pokemon_id,
                "slug": slug,
                "name_zh": name_zh,
                "name_en": name_en,
                "types": ["electric"],
            }
        )
    return database


def test_clip_dual_stream_accepts_matted_rgb(tmp_path: Path) -> None:
    database = _three_pokemon_db(tmp_path)
    encoder = _OfflineCLIPEncoder()
    classifier = CLIPPokedexClassifier(
        database,
        tmp_path / "clip_cache.pt",
        device="cpu",
        _encoder=encoder,
    )

    orig = Image.new("RGB", (48, 48), (60, 170, 90))
    matted = Image.new("RGB", (48, 48), (245, 245, 245))
    ImageDraw.Draw(matted).rectangle((12, 12, 36, 36), fill=(60, 170, 90))

    # TTA + matted: five views in a single batch call.
    tta_result = classifier.predict_pil(orig, topk=3, matted_rgb=matted)
    assert encoder.batch_sizes[-1] == 5
    assert tta_result["predictions"]
    assert tta_result["model_id"] == "clip_real_toy"

    # No-TTA + matted: two views (matted, original).
    plain_result = classifier.predict_pil(orig, topk=3, matted_rgb=matted, use_tta=False)
    assert encoder.batch_sizes[-1] == 2
    assert plain_result["predictions"]

    # mattless legacy path keeps three-view TTA.
    classifier.score_pil(orig, use_tta=True)
    assert encoder.batch_sizes[-1] == 3
    # Two matted calls above each appended exactly one batch, so first entry is 5.
    assert encoder.batch_sizes[0] == 5


def test_score_pil_score_floor_falls_back_to_orig_when_matte_hurts(
    tmp_path: Path,
) -> None:
    """Matting must never degrade recognition: a bad cutout is ignored."""
    database = _three_pokemon_db(tmp_path)
    encoder = _OfflineCLIPEncoder()
    classifier = CLIPPokedexClassifier(
        database,
        tmp_path / "clip_cache.pt",
        device="cpu",
        _encoder=encoder,
    )
    # Three single-view prototypes; prototype 0 aligns with a pure red image.
    prototypes = torch.zeros((3, 8), dtype=torch.float32)
    prototypes[0, 0] = 1.0
    prototypes[1, 1] = 1.0
    prototypes[2, 2] = 1.0
    prototypes = prototypes / prototypes.norm(dim=1, keepdim=True)
    classifier._view_prototypes = prototypes
    classifier._view_class_indices = torch.tensor([0, 1, 2], dtype=torch.int64)

    original = Image.new("RGB", (48, 48), (255, 0, 0))
    hurtful_matte = Image.new("RGB", (48, 48), (0, 255, 0))

    matted_scores = classifier.score_pil(original, matted_rgb=hurtful_matte)
    orig_scores = classifier.score_pil(original)

    assert matted_scores["fused_visual_branch"] is True
    # The green cutout drops prototype similarity by far more than the 0.03
    # floor, so the guard reuses the pure original embedding and the scores
    # are identical to the un-matted run.
    assert int(matted_scores["raw_z"].argmax().item()) == 0
    assert torch.allclose(
        matted_scores["raw_z"], orig_scores["raw_z"], atol=1e-6
    )


# ---------------------------------------------------------------------------
# Detector wiring
# ---------------------------------------------------------------------------
class _FourBoxDetector:
    """Three normal subject boxes plus one sub-split child box."""

    def detect(self, image: Image.Image, *, mode=None, max_subjects=None):
        del image, mode, max_subjects
        return [
            DetectedBox((8, 8, 56, 56), 0.95, "center_box", "subject"),
            DetectedBox((2, 2, 30, 30), 0.90, "center_box", "subject"),
            DetectedBox((30, 30, 62, 62), 0.85, "sub_split", "child"),
            DetectedBox((4, 34, 28, 60), 0.80, "center_box", "subject"),
        ]


class _MatteCropMatter:
    """New-style matter exposing matte_crop (per-crop RMBG prediction)."""

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple[int, int]] = []
        self._real = RMBGSubjectMatter()
        self._alpha = np.tile(
            np.linspace(0.0, 1.0, 64, dtype=np.float32), (64, 1)
        )

    def matte_crop(self, crop: Image.Image, **kwargs):  # noqa: ANN001
        self.calls.append(crop.size)
        if self.fail:
            raise RuntimeError("matting exploded")
        return self._real.apply_alpha_to_crop(
            crop, self._alpha, **kwargs
        )


class _CountingMatter:
    """Legacy matter exposing only predict_alpha + apply_alpha_to_crop."""

    def __init__(self, alpha: np.ndarray) -> None:
        self.alpha = alpha
        self.predict_calls = 0
        self.apply_calls = 0
        self.sizes: list[tuple[int, int]] = []
        self._real = RMBGSubjectMatter()

    def predict_alpha(self, image: Image.Image) -> np.ndarray:
        self.predict_calls += 1
        self.sizes.append(image.size)
        return np.asarray(self.alpha, dtype=np.float32)

    def apply_alpha_to_crop(self, crop, alpha_crop, **kwargs):  # noqa: ANN001
        self.apply_calls += 1
        return self._real.apply_alpha_to_crop(crop, alpha_crop, **kwargs)


class _FakeCLIP:
    model_id = "clip_real_toy"
    model_name = "CLIP matting test"
    backend = "open_clip"
    format = "clip_vit_b16"
    device = "cpu"

    def __init__(
        self,
        *,
        raw_prob: float = 0.60,
        matted_prob: float = 0.88,
        is_background: bool = False,
    ) -> None:
        self.pil_calls = 0
        self.bytes_calls = 0
        self.matted_args: list[object] = []
        self.raw_prob = raw_prob
        self.matted_prob = matted_prob
        self.is_background = is_background

    def _response(self, prob: float) -> dict[str, object]:
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "backend": self.backend,
            "format": self.format,
            "device": "cpu",
            "supports_gradcam": False,
            "latency_ms": 1.0,
            "is_background": self.is_background,
            "text_margin": 0.05 if not self.is_background else -0.02,
            "gradcam_image_b64": None,
            "predictions": [{"class_name": "001_bulbasaur", "probability": prob}],
        }

    def predict_pil(self, image, *, topk=3, matted_rgb=None):  # noqa: ANN001
        del image, topk
        self.pil_calls += 1
        self.matted_args.append(matted_rgb)
        return self._response(self.matted_prob)

    def predict_bytes(self, image_bytes, *, topk=3):  # noqa: ANN001
        del image_bytes, topk
        self.bytes_calls += 1
        return self._response(self.raw_prob)


def test_detect_and_classify_runs_per_crop_matting_capped_and_skips_sub_split(
    tmp_path: Path,
) -> None:
    import io

    database = _three_pokemon_db(tmp_path)
    image = Image.new("RGB", (64, 64), (120, 140, 160))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    gradient = np.tile(
        np.linspace(0.0, 1.0, 64, dtype=np.float32), (64, 1)
    )
    matter = _CountingMatter(gradient)
    clip = _FakeCLIP()

    result = detect_and_classify(
        buffer.getvalue(),
        None,
        database,
        detector=_FourBoxDetector(),
        clip_classifier=clip,
        model_id="clip_real_toy",
        detect_mode="center_box",
        min_confidence=0.4,
        topk=3,
        matter=matter,
        max_matting_boxes=2,
    )

    # Cascade matting: fast CLIP runs on all 4 crops first; then per-crop
    # matting runs only on uncertain primary boxes (capped at 2) and skips
    # sub_split boxes.
    assert matter.predict_calls == 2
    assert matter.apply_calls == 2
    assert matter.sizes == [(56, 56), (32, 32)]
    assert clip.pil_calls == 2
    assert clip.bytes_calls == 4
    assert all(arg is not None for arg in clip.matted_args)

    normal = [s for s in result["subjects"] if s["detector_source"] != "sub_split"]
    split = [s for s in result["subjects"] if s["detector_source"] == "sub_split"]
    assert len(normal) == 3 and len(split) == 1

    matted = [s for s in normal if s["matted_used"]]
    unmatted = [s for s in normal if not s["matted_used"]]
    assert len(matted) == 2 and len(unmatted) == 1
    for subject in matted:
        assert subject["cutout_image_b64"] is not None
        assert subject["fg_ratio"] is not None
    for subject in unmatted:
        assert subject["cutout_image_b64"] is None
        assert subject["fg_ratio"] is None
    for subject in split:
        assert subject["matted_used"] is False
        assert subject["cutout_image_b64"] is None
        assert subject["fg_ratio"] is None


def test_detect_and_classify_prefers_matte_crop_and_survives_errors(
    tmp_path: Path,
) -> None:
    import io

    database = _three_pokemon_db(tmp_path)
    image = Image.new("RGB", (64, 64), (120, 140, 160))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    matter = _MatteCropMatter()
    clip = _FakeCLIP()
    result = detect_and_classify(
        buffer.getvalue(),
        None,
        database,
        detector=_FourBoxDetector(),
        clip_classifier=clip,
        model_id="clip_real_toy",
        detect_mode="center_box",
        min_confidence=0.4,
        topk=3,
        matter=matter,
    )

    # matte_crop is used directly on the isolated crops, capped at two boxes.
    assert matter.calls == [(56, 56), (32, 32)]
    assert clip.pil_calls == 2
    assert sum(1 for s in result["subjects"] if s["matted_used"]) == 2

    # A failing matte must never crash detection; CLIP classifies raw crops.
    failing = _MatteCropMatter(fail=True)
    clip_after = _FakeCLIP()
    result_after = detect_and_classify(
        buffer.getvalue(),
        None,
        database,
        detector=_FourBoxDetector(),
        clip_classifier=clip_after,
        model_id="clip_real_toy",
        detect_mode="center_box",
        min_confidence=0.4,
        topk=3,
        matter=failing,
    )
    assert failing.calls == [(56, 56), (32, 32)]
    assert clip_after.pil_calls == 0
    assert clip_after.bytes_calls == 4
    assert all(not s["matted_used"] for s in result_after["subjects"])
    assert all(s["cutout_image_b64"] is None for s in result_after["subjects"])

    # Cascade gate skips matting on already high-confidence OR background boxes.
    confident_matter = _MatteCropMatter()
    confident_clip = _FakeCLIP(raw_prob=0.92, matted_prob=0.50)
    confident_res = detect_and_classify(
        buffer.getvalue(),
        None,
        database,
        detector=_FourBoxDetector(),
        clip_classifier=confident_clip,
        model_id="clip_real_toy",
        detect_mode="center_box",
        min_confidence=0.4,
        topk=3,
        matter=confident_matter,
    )
    assert confident_matter.calls == []
    assert confident_clip.pil_calls == 0
    assert confident_res["subjects"][0]["confidence"] == 0.92

    bg_matter = _MatteCropMatter()
    bg_clip = _FakeCLIP(raw_prob=0.20, is_background=True)
    detect_and_classify(
        buffer.getvalue(),
        None,
        database,
        detector=_FourBoxDetector(),
        clip_classifier=bg_clip,
        model_id="clip_real_toy",
        detect_mode="center_box",
        min_confidence=0.4,
        topk=3,
        matter=bg_matter,
    )
    assert bg_matter.calls == []
