"""Offline tests for CLIP prototype caching, background rejection, and enrollment."""

from __future__ import annotations

import io
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import torch
from PIL import Image, ImageDraw

from src.clip_engine import (
    NON_POKEMON_PROMPTS,
    REAL_TOY_PROMPTS,
    CLIPPokedexClassifier,
)
from src.pokedex_db import PokedexDB


class DeterministicCLIPEncoder:
    """Map synthetic colors and prompt text into a fixed 20D unit-vector space."""

    def __init__(self) -> None:
        self.text_calls = 0
        self.image_calls = 0

    def encode_text(self, prompts: list[str]) -> torch.Tensor:
        """Return one deterministic class direction per prompt."""
        self.text_calls += 1
        rows: list[list[float]] = []
        for prompt in prompts:
            normalized = prompt.lower()
            vector = [0.0] * 20
            if "pikachu" in normalized:
                vector[0] = 1.0
            elif "bulbasaur" in normalized:
                vector[1] = 1.0
            elif "charmander" in normalized:
                vector[2] = 1.0
            else:
                matched = False
                for index, background_prompt in enumerate(NON_POKEMON_PROMPTS):
                    if background_prompt.lower() in normalized:
                        # Fold the prompt index into the 20D space so the
                        # fixture keeps working as the OOD prompt list grows.
                        vector[3 + (index % (len(vector) - 3))] = 1.0
                        matched = True
                        break
                if not matched:
                    vector[3] = 1.0
            rows.append(vector)
        return torch.tensor(rows, dtype=torch.float32)

    def encode_image(self, image: Image.Image) -> torch.Tensor:
        """Map solid synthetic test colors into the same vector space."""
        self.image_calls += 1
        rgb = image.convert("RGB").resize((1, 1)).getpixel((0, 0))
        red, green, blue = rgb
        vector = [0.0] * 20
        if red > 180 and green > 150 and blue < 100:
            vector[0], vector[1] = 0.6, 0.8
        elif red > 200 and green < 100 and blue < 100:
            vector[0] = 1.0
        elif green > 180 and red < 100 and blue < 100:
            vector[1] = 1.0
        elif blue > 180 and red < 100 and green < 150:
            vector[2] = 1.0
        elif red > 230 and green > 230 and blue > 230:
            vector[3] = 1.0
        else:
            vector[4] = 1.0
        return torch.tensor(vector, dtype=torch.float32)


class ModalityGapEncoder:
    """Create high image-to-image overlap despite low text-to-image similarity."""

    def encode_text(self, prompts: list[str]) -> torch.Tensor:
        rows = []
        for prompt in prompts:
            vector = [0.0, 0.0, 0.0, 0.0, 0.0]
            if "pikachu" in prompt.lower():
                vector[0] = 1.0
            elif "bulbasaur" in prompt.lower():
                vector[1] = 1.0
            elif "charmander" in prompt.lower():
                vector[2] = 1.0
            else:
                vector[3] = 1.0
            rows.append(vector)
        return torch.tensor(rows, dtype=torch.float32)

    def encode_image(self, image: Image.Image) -> torch.Tensor:
        del image
        return torch.tensor(
            [0.2, 0.0, 0.0, 0.45, (1.0 - 0.2**2 - 0.45**2) ** 0.5],
            dtype=torch.float32,
        )


class StrongVisualEncoder:
    """Make artwork an extreme visual outlier while text resembles background."""

    def encode_text(self, prompts: list[str]) -> torch.Tensor:
        rows = []
        for prompt in prompts:
            lower = prompt.lower()
            if "poke 1 " in lower or "poke 1," in lower:
                rows.append([1.0, 0.0, 0.0, 0.0])
            elif "poke " in lower:
                rows.append([0.0, 1.0, 0.0, 0.0])
            else:
                rows.append([0.249, 0.968, 0.0, 0.0])
        return torch.tensor(rows, dtype=torch.float32)

    def encode_image(self, image: Image.Image) -> torch.Tensor:
        red, _green, blue = image.convert("RGB").resize((1, 1)).getpixel((0, 0))
        return torch.tensor(
            [0.8, 0.6, 0.0, 0.0] if red > blue else [-0.8, -0.6, 0.0, 0.0],
            dtype=torch.float32,
        )


class MultiViewEncoder:
    """Record composited views and assign orthogonal artwork directions."""

    def __init__(self) -> None:
        self.images: list[Image.Image] = []

    def encode_text(self, prompts: list[str]) -> torch.Tensor:
        return torch.tensor([[1.0, 0.0]], dtype=torch.float32).repeat(
            len(prompts), 1
        )

    def encode_image(self, image: Image.Image) -> torch.Tensor:
        rgb = image.convert("RGB")
        self.images.append(rgb.copy())
        red, _green, blue = rgb.getpixel((rgb.width // 2, rgb.height // 2))
        return torch.tensor([1.0, 0.0] if red > blue else [0.0, 1.0])


class DistinctArtworkEncoder:
    """Map solid artwork/test colors onto distinct directions for art_z checks."""

    IMAGE_VECTORS = {
        (220, 40, 40): [1.0, 0.0, 0.0, 0.0],
        (60, 200, 80): [0.6, 0.8, 0.0, 0.0],
        (60, 80, 220): [0.0, 1.0, 0.0, 0.0],
    }

    def encode_text(self, prompts: list[str]) -> torch.Tensor:
        rows: list[list[float]] = []
        for prompt in prompts:
            lower = prompt.lower()
            if "bulbasaur" in lower:
                rows.append([1.0, 0.0, 0.0, 0.0])
            elif "charmander" in lower:
                rows.append([0.9, 0.4359, 0.0, 0.0])
            elif "pikachu" in lower:
                rows.append([0.8, 0.6, 0.0, 0.0])
            elif "squirtle" in lower:
                rows.append([0.7, 0.7141, 0.0, 0.0])
            else:
                rows.append([0.0, 0.0, 0.0, 1.0])
        return torch.tensor(rows, dtype=torch.float32)

    def encode_image(self, image: Image.Image) -> torch.Tensor:
        rgb = image.convert("RGB").resize((1, 1)).getpixel((0, 0))
        return torch.tensor(
            self.IMAGE_VECTORS.get(rgb, [0.05, 0.9987, 0.0, 0.0]),
            dtype=torch.float32,
        )


class FixedImageEncoder:
    """Encode every test image along the first axis for direct prototype checks."""

    def encode_text(self, prompts: list[str]) -> torch.Tensor:
        return torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32).repeat(
            len(prompts), 1
        )

    def encode_image(self, image: Image.Image) -> torch.Tensor:
        del image
        return torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)


class TTARecorderEncoder:
    """Record batched image encoding for TTA verification."""

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []
        self.single_calls = 0

    def encode_text(self, prompts: list[str]) -> torch.Tensor:
        return torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32).repeat(
            len(prompts), 1
        )

    def encode_images(self, images: list[Image.Image]) -> torch.Tensor:
        self.batch_sizes.append(len(images))
        return torch.tensor([[1.0, 0.0, 0.0, 0.0]] * len(images))

    def encode_image(self, image: Image.Image) -> torch.Tensor:
        del image
        self.single_calls += 1
        return torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)


def _create_three_pokemon_db(tmp_path: Path) -> tuple[Path, PokedexDB]:
    """Create a minimal three-class Pokédex database without artwork files."""
    db_path = tmp_path / "pokedex.db"
    database = PokedexDB(db_path)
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
    return db_path, database


def _solid_png_bytes(color: tuple[int, int, int]) -> bytes:
    """Encode a small solid-color image."""
    buffer = io.BytesIO()
    Image.new("RGB", (24, 24), color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_clip_cache_build_and_reload_without_reencoding(tmp_path: Path) -> None:
    db_path, _database = _create_three_pokemon_db(tmp_path)
    cache_path = tmp_path / "clip_cache.pt"
    first_encoder = DeterministicCLIPEncoder()
    first_engine = CLIPPokedexClassifier(
        db_path,
        cache_path,
        device="cpu",
        _encoder=first_encoder,
    )

    assert len(REAL_TOY_PROMPTS) == 7
    assert "{types_en}" in REAL_TOY_PROMPTS[5]
    assert len(NON_POKEMON_PROMPTS) == 28
    assert all(
        "pokemon" not in prompt.lower()
        and "hand" not in prompt.lower()
        and "smartphone" not in prompt.lower()
        for prompt in NON_POKEMON_PROMPTS
    )
    for real_world_prompt in (
        "a photo of a real cat or dog pet",
        "a photo of a real turtle, tortoise, frog, or rabbit",
        "a photo of a coffee mug, cup, or kitchenware",
        "a photo of a computer keyboard or office electronics",
        "a photo of a dinosaur skeleton or museum exhibit",
    ):
        assert real_world_prompt in NON_POKEMON_PROMPTS
    for mascot_prompt in (
        "a pink round Nintendo Kirby video game character or plush",
        "a chubby grey tabby Pusheen cartoon cat illustration or plush",
        "a blue robot cat Doraemon anime character or toy",
        "a green dinosaur Yoshi or Super Mario Nintendo character",
        "a yellow SpongeBob, Minion, Pac-Man, or Winnie the Pooh cartoon character",
        "a Japanese Studio Ghibli Totoro, blue alien Stitch, or cartoon mascot",
    ):
        assert mascot_prompt in NON_POKEMON_PROMPTS
    assert cache_path.is_file()
    assert first_encoder.text_calls == 2
    assert first_engine.cache_info["num_classes"] == 3
    cached = torch.load(cache_path, map_location="cpu", weights_only=True)
    assert set(cached) == {
        "cache_version",
        "model_tag",
        "slugs",
        "pokemon_ids",
        "text_prototypes",
        "view_prototypes",
        "view_class_indices",
        "background_prototypes",
    }
    assert cached["slugs"] == [
        "001_bulbasaur",
        "004_charmander",
        "025_pikachu",
    ]
    assert cached["pokemon_ids"] == [1, 4, 25]
    assert cached["cache_version"] == 8
    assert cached["text_prototypes"].shape == (3, 20)
    assert cached["view_prototypes"].shape == (0, 20)
    assert cached["view_class_indices"].shape == (0,)
    assert cached["background_prototypes"].shape == (28, 20)
    assert first_engine.model_name == "SigLIP-2 ViT-B-16 (Real Toy)"
    assert first_engine.model_format == "clip_vit_b16"
    assert "ViT-B-16-SigLIP2" in first_engine.model_tag
    assert "multiview-v8" in first_engine.model_tag

    reload_encoder = DeterministicCLIPEncoder()
    reloaded = CLIPPokedexClassifier(
        db_path,
        cache_path,
        device="cpu",
        _encoder=reload_encoder,
    )
    assert reload_encoder.text_calls == 0
    assert reload_encoder.image_calls == 0
    assert reloaded.cache_info["cache_hit"] is True
    assert torch.allclose(reloaded._view_prototypes, first_engine._view_prototypes)


def test_clip_prediction_background_rejection_and_immediate_enrollment(
    tmp_path: Path,
) -> None:
    db_path, database = _create_three_pokemon_db(tmp_path)
    cache_path = tmp_path / "clip_cache.pt"
    encoder = DeterministicCLIPEncoder()
    engine = CLIPPokedexClassifier(
        db_path,
        cache_path,
        device="cpu",
        _encoder=encoder,
    )

    red_prediction = engine.predict_bytes(_solid_png_bytes((240, 30, 30)), topk=3)
    assert len(red_prediction["predictions"]) == 3
    assert red_prediction["predictions"][0]["class_name"] == "025_pikachu"
    assert red_prediction["is_background"] is False
    assert red_prediction["supports_gradcam"] is False
    assert red_prediction["gradcam_image_b64"] is None
    assert red_prediction["original_image_b64"].startswith(
        "data:image/png;base64,"
    )
    assert red_prediction["latency_ms"] > 0.0

    background_prediction = engine.predict_bytes(
        _solid_png_bytes((255, 255, 255)), topk=3
    )
    assert background_prediction["is_background"] is True
    assert background_prediction["background_prob"] >= 0.45

    yellow_image = _solid_png_bytes((220, 190, 30))
    before = engine.predict_bytes(yellow_image, topk=3)
    assert before["predictions"][0]["class_name"] == "001_bulbasaur"
    before_pikachu = next(
        prediction["probability"]
        for prediction in before["predictions"]
        if prediction["class_name"] == "025_pikachu"
    )

    enrolled = engine.enroll_image(
        yellow_image,
        pokemon_id=25,
        source="webcam",
    )
    assert enrolled == {"pokemon_id": 25, "prototype_count": 2}
    stored = database.list_prototypes(model_tag=engine.model_tag)
    assert len(stored) == 2
    assert all(entry["pokemon_id"] == 25 for entry in stored)
    assert all(entry["slug"] == "025_pikachu" for entry in stored)
    assert [entry["source"] for entry in stored] == ["webcam", "webcam_flip"]
    assert all(
        torch.linalg.vector_norm(torch.tensor(entry["embedding"])).item()
        == pytest.approx(1.0)
        for entry in stored
    )
    assert database.count_prototypes_by_pokemon(model_tag=engine.model_tag) == {
        25: 2
    }

    after = engine.predict_bytes(yellow_image, topk=3)
    assert after["predictions"][0]["class_name"] == "025_pikachu"
    after_pikachu = next(
        prediction["probability"]
        for prediction in after["predictions"]
        if prediction["class_name"] == "025_pikachu"
    )
    assert after_pikachu > before_pikachu


def test_three_view_tta_uses_single_batch(tmp_path: Path) -> None:
    db_path, _database = _create_three_pokemon_db(tmp_path)
    encoder = TTARecorderEncoder()
    classifier = CLIPPokedexClassifier(
        db_path,
        tmp_path / "tta_cache.pt",
        device="cpu",
        _encoder=encoder,
    )
    image = Image.new("RGB", (40, 30), (80, 120, 160))

    result = classifier.predict_pil(image, topk=3, use_tta=True)
    assert len(result["predictions"]) == 3
    assert encoder.batch_sizes == [3]
    assert encoder.single_calls == 0

    classifier.predict_pil(image, topk=2, use_tta=False)
    assert encoder.batch_sizes == [3]
    assert encoder.single_calls == 1


def test_background_rejection_uses_pure_text_and_enrollment_can_override(
    tmp_path: Path,
) -> None:
    db_path, database = _create_three_pokemon_db(tmp_path)
    artwork_path = tmp_path / "pikachu_artwork.png"
    Image.new("RGB", (24, 24), (240, 200, 30)).save(artwork_path)
    pikachu = database.get_by_id(25)
    assert pikachu is not None
    pikachu["artwork_path"] = str(artwork_path)
    database.upsert_pokemon(pikachu)

    engine = CLIPPokedexClassifier(
        db_path,
        tmp_path / "modality_gap_cache.pt",
        device="cpu",
        _encoder=ModalityGapEncoder(),
    )
    desk_image_bytes = _solid_png_bytes((180, 180, 180))
    before = engine.predict_bytes(desk_image_bytes, topk=3)
    assert before["is_background"] is True
    assert before["background_prob"] >= 0.45

    engine.enroll_image(desk_image_bytes, pokemon_id=25, source="webcam")
    after = engine.predict_bytes(desk_image_bytes, topk=3)
    assert after["is_background"] is False
    assert after["predictions"][0]["class_name"] == "025_pikachu"


def test_strong_visual_artwork_match_overrides_background_rejection(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "visual_override.db"
    database = PokedexDB(db_path)
    assets_dir = tmp_path / "visual_assets"
    for index in range(12):
        pokemon_id = index + 1
        slug = f"{pokemon_id:03d}_poke{pokemon_id}"
        artwork_path = assets_dir / slug / "official_artwork.png"
        artwork_path.parent.mkdir(parents=True)
        color = (240, 20, 20) if index == 0 else (20, 20, 240)
        Image.new("RGB", (24, 24), color).save(artwork_path)
        database.upsert_pokemon(
            {
                "id": pokemon_id,
                "slug": slug,
                "name_zh": f"宝可梦{index + 1}",
                "name_en": f"Poke {index + 1}",
                "types": ["normal"],
                "artwork_path": str(artwork_path),
            }
        )

    engine = CLIPPokedexClassifier(
        db_path,
        tmp_path / "visual_override_cache.pt",
        device="cpu",
        _encoder=StrongVisualEncoder(),
    )
    prediction = engine.predict_bytes(
        _solid_png_bytes((240, 20, 20)), topk=3
    )
    assert prediction["background_prob"] >= 0.55
    assert prediction["is_background"] is False
    assert prediction["predictions"][0]["class_name"] == "001_poke1"
    assert prediction["predictions"][0]["probability"] > 0.60


def test_multiview_artwork_uses_neutral_alpha_and_consensus_scoring(
    tmp_path: Path,
) -> None:
    db_path, database = _create_three_pokemon_db(tmp_path)
    artwork_folder = tmp_path / "assets" / "025_pikachu"
    artwork_folder.mkdir(parents=True)
    official_path = artwork_folder / "official_artwork.png"
    home_path = artwork_folder / "home.png"
    official = Image.new("RGBA", (24, 24), (0, 0, 0, 0))
    ImageDraw.Draw(official).rectangle((6, 6, 18, 18), fill=(220, 30, 30, 255))
    official.save(official_path)
    home = Image.new("RGBA", (24, 24), (0, 0, 0, 0))
    ImageDraw.Draw(home).rectangle((6, 6, 18, 18), fill=(30, 30, 220, 255))
    home.save(home_path)
    shiny_path = artwork_folder / "official_shiny.png"
    shiny = Image.new("RGBA", (24, 24), (0, 0, 0, 0))
    ImageDraw.Draw(shiny).rectangle((6, 6, 18, 18), fill=(240, 220, 20, 255))
    shiny.save(shiny_path)
    pikachu = database.get_by_id(25)
    assert pikachu is not None
    pikachu["artwork_path"] = str(official_path)
    database.upsert_pokemon(pikachu)

    encoder = MultiViewEncoder()
    engine = CLIPPokedexClassifier(
        db_path,
        tmp_path / "multiview_cache.pt",
        device="cpu",
        _encoder=encoder,
    )
    assert len(encoder.images) == 2
    assert all(image.getpixel((0, 0)) == (245, 245, 245) for image in encoder.images)
    pikachu_index = engine.slugs.index("025_pikachu")
    assert engine._view_prototypes.shape == (2, 2)
    assert engine._view_class_indices.tolist() == [pikachu_index, pikachu_index]
    assert torch.allclose(
        engine._view_prototypes[0], torch.tensor([1.0, 0.0]), atol=1e-6
    )
    assert torch.allclose(
        engine._view_prototypes[1], torch.tensor([0.0, 1.0]), atol=1e-6
    )
    for query in (
        engine._encode_image(Image.new("RGB", (24, 24), (220, 30, 30))),
        engine._encode_image(Image.new("RGB", (24, 24), (30, 30, 220))),
    ):
        similarities = query @ engine._view_prototypes.T
        class_similarities = similarities[
            engine._view_class_indices == pikachu_index
        ]
        consensus = (
            0.55 * class_similarities.max()
            + 0.45 * class_similarities.mean()
        )
        assert float(consensus) == pytest.approx(0.775)


def test_high_fused_z_cannot_bypass_background_with_low_artwork_similarity(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "blank_guard.db"
    database = PokedexDB(db_path)
    for index in range(16):
        pokemon_id = index + 1
        database.upsert_pokemon(
            {
                "id": pokemon_id,
                "slug": f"{pokemon_id:03d}_poke{pokemon_id}",
                "name_zh": f"宝可梦{index + 1}",
                "name_en": f"Poke {index + 1}",
                "types": ["normal"],
            }
        )
    engine = CLIPPokedexClassifier(
        db_path,
        tmp_path / "blank_guard_cache.pt",
        device="cpu",
        _encoder=FixedImageEncoder(),
    )
    text_prototypes = torch.tensor([[0.0, 1.0, 0.0]] * 16, dtype=torch.float32)
    text_prototypes[0] = torch.tensor([0.8, 0.6, 0.0])
    artwork_prototypes = torch.tensor([[0.0, 1.0, 0.0]] * 16, dtype=torch.float32)
    artwork_prototypes[0] = torch.tensor([0.4, (1.0 - 0.4**2) ** 0.5, 0.0])
    engine._text_prototypes = text_prototypes
    engine._view_prototypes = artwork_prototypes
    engine._view_class_indices = torch.arange(16, dtype=torch.int64)
    engine._background_prototypes = torch.tensor(
        [[1.0, 0.0, 0.0]] * len(NON_POKEMON_PROMPTS), dtype=torch.float32
    )

    prediction = engine.predict_pil(Image.new("RGB", (24, 24)))
    assert float((artwork_prototypes @ engine._encode_image(Image.new("RGB", (24, 24)))).max()) == pytest.approx(0.4)
    assert prediction["is_background"] is True
    assert prediction["background_prob"] >= 0.65


def test_siglip_strong_fused_match_rescues_stylized_pokemon(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "siglip_rescue.db"
    database = PokedexDB(db_path)
    for index in range(16):
        pokemon_id = index + 1
        database.upsert_pokemon(
            {
                "id": pokemon_id,
                "slug": f"{pokemon_id:03d}_poke{pokemon_id}",
                "name_zh": f"宝可梦{pokemon_id}",
                "name_en": f"Poke {pokemon_id}",
                "types": ["normal"],
            }
        )
    engine = CLIPPokedexClassifier(
        db_path,
        tmp_path / "siglip_rescue_cache.pt",
        device="cpu",
        _encoder=FixedImageEncoder(),
    )
    assert "siglip" in engine.clip_model_name.lower()
    num = 16
    vis_vec = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)
    ctx_vec = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)
    # Artwork: class 0 sits at cos=0.61 (above the 0.56 strong_fused floor but
    # below the 0.675 background gate), the rest are orthogonal.
    art0 = torch.tensor([0.61, (1.0 - 0.61**2) ** 0.5, 0.0], dtype=torch.float32)
    view_prototypes = torch.tensor([[0.0, 1.0, 0.0]] * num, dtype=torch.float32)
    view_prototypes[0] = art0
    engine._view_prototypes = view_prototypes
    engine._view_class_indices = torch.arange(num, dtype=torch.int64)
    # A genuine Pokémon: strong text direction, low background similarity, so
    # art_max ~0.61 but text_margin > 0.02 and background_prob < 0.20.
    text_prototypes = torch.tensor([[0.0, 1.0, 0.0]] * num, dtype=torch.float32)
    text_prototypes[0] = torch.tensor(
        [0.70, (1.0 - 0.70**2) ** 0.5, 0.0], dtype=torch.float32
    )
    engine._text_prototypes = text_prototypes
    engine._background_prototypes = torch.tensor(
        [[0.5, (1.0 - 0.25) ** 0.5, 0.0]] * len(NON_POKEMON_PROMPTS),
        dtype=torch.float32,
    )

    rescued = engine._score_vectors(vis_vec, ctx_vec)
    assert float(rescued["art_max"]) == pytest.approx(0.61, abs=1e-4)
    assert float(rescued["text_margin"]) >= 0.02
    assert float(rescued["background_prob"]) < 0.20
    assert float(rescued["raw_z"].max()) >= 3.6
    assert rescued["is_background"] is False

    # Same artwork geometry and fused strength, but an OOD crop drops the text
    # margin negative: strong_fused_match must NOT fire and it stays rejected.
    ood_text = torch.tensor([[0.0, 1.0, 0.0]] * num, dtype=torch.float32)
    ood_text[0] = torch.tensor(
        [0.40, (1.0 - 0.40**2) ** 0.5, 0.0], dtype=torch.float32
    )
    engine._text_prototypes = ood_text
    ood = engine._score_vectors(vis_vec, ctx_vec)
    assert float(ood["text_margin"]) < 0.0
    assert ood["is_background"] is True


def test_unrelated_toy_gets_no_enrollment_pull_and_negative_margin_is_rejected(
    tmp_path: Path,
) -> None:
    db_path, database = _create_three_pokemon_db(tmp_path)
    engine = CLIPPokedexClassifier(
        db_path,
        tmp_path / "unrelated_toy_cache.pt",
        device="cpu",
        _encoder=FixedImageEncoder(),
    )
    text_prototypes = torch.tensor(
        [
            [0.5, (1.0 - 0.5**2) ** 0.5, 0.0],
            [0.55, (1.0 - 0.55**2) ** 0.5, 0.0],
            [0.4, (1.0 - 0.4**2) ** 0.5, 0.0],
        ],
        dtype=torch.float32,
    )
    artwork_prototypes = torch.tensor(
        [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=torch.float32,
    )
    background_prototypes = torch.tensor(
        [[-0.2, (1.0 - 0.2**2) ** 0.5, 0.0]] * 15,
        dtype=torch.float32,
    )
    engine._text_prototypes = text_prototypes
    engine._view_prototypes = artwork_prototypes
    engine._view_class_indices = torch.arange(3, dtype=torch.int64)
    engine._background_prototypes = background_prototypes
    unrelated_toy = torch.tensor(
        [0.65, (1.0 - 0.65**2) ** 0.5, 0.0], dtype=torch.float32
    )
    database.add_prototype(
        25,
        unrelated_toy.tolist(),
        engine.model_tag,
        source="webcam",
    )
    engine._load_enrolled_prototypes()

    unrelated_prediction = engine.predict_pil(Image.new("RGB", (24, 24)))
    assert unrelated_prediction["predictions"][0]["class_name"] == "004_charmander"

    engine._enrolled.clear()
    engine._text_prototypes = torch.tensor(
        [
            [0.5, (1.0 - 0.5**2) ** 0.5, 0.0],
            [0.4, (1.0 - 0.4**2) ** 0.5, 0.0],
            [0.3, (1.0 - 0.3**2) ** 0.5, 0.0],
        ],
        dtype=torch.float32,
    )
    engine._view_prototypes = torch.tensor(
        [
            [0.6, (1.0 - 0.6**2) ** 0.5, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    engine._view_class_indices = torch.arange(3, dtype=torch.int64)
    engine._background_prototypes = torch.tensor(
        [[0.9, (1.0 - 0.9**2) ** 0.5, 0.0]] * 15,
        dtype=torch.float32,
    )

    hard_negative_prediction = engine.predict_pil(Image.new("RGB", (24, 24)))
    assert hard_negative_prediction["text_margin"] < -0.01
    assert hard_negative_prediction["is_background"] is True


def test_missing_artwork_class_does_not_poison_art_z(tmp_path: Path) -> None:
    """A class without artwork must stay neutral instead of hitting -1.0 sentinel."""
    db_path = tmp_path / "missing_artwork.db"
    database = PokedexDB(db_path)
    assets_dir = tmp_path / "artwork_assets"
    for pokemon_id, slug, name_en, color in (
        (1, "001_bulbasaur", "Bulbasaur", (220, 40, 40)),
        (4, "004_charmander", "Charmander", (60, 200, 80)),
        (25, "025_pikachu", "Pikachu", (60, 80, 220)),
    ):
        artwork_path = assets_dir / slug / "official_artwork.png"
        artwork_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (24, 24), color).save(artwork_path)
        database.upsert_pokemon(
            {
                "id": pokemon_id,
                "slug": slug,
                "name_zh": name_en,
                "name_en": name_en,
                "types": ["normal"],
                "artwork_path": str(artwork_path),
            }
        )
    # 007_squirtle intentionally has no artwork on disk (artwork_path=None).
    database.upsert_pokemon(
        {
            "id": 7,
            "slug": "007_squirtle",
            "name_zh": "Squirtle",
            "name_en": "Squirtle",
            "types": ["water"],
            "artwork_path": None,
        }
    )

    engine = CLIPPokedexClassifier(
        db_path,
        tmp_path / "missing_artwork_cache.pt",
        device="cpu",
        _encoder=DistinctArtworkEncoder(),
    )
    missing_index = engine.slugs.index("007_squirtle")
    assert engine._view_class_indices.tolist() == [0, 1, 3]

    query = Image.new("RGB", (24, 24), (220, 40, 40))
    scores = engine.score_pil(query, use_tta=True)
    assert scores["fused_visual_branch"] is True
    art_z = scores["art_z"]
    assert art_z.shape == (4,)

    # Valid classes are z-scored only against each other (1.0, 0.6, 0.0).
    valid_similarities = torch.tensor([1.0, 0.6, 0.0], dtype=torch.float32)
    expected_valid_z = (
        valid_similarities - valid_similarities.mean()
    ) / valid_similarities.std().clamp_min(1e-6)
    valid_indices = [index for index in range(4) if index != missing_index]
    assert torch.allclose(art_z[valid_indices], expected_valid_z, atol=1e-5)

    # The missing-artwork class is exactly neutral: no -1.0 sentinel poisoning.
    assert float(art_z[missing_index].item()) == 0.0
    assert float(art_z[missing_index].item()) > float(art_z.min().item())
    assert float(art_z.min().item()) > -3.0
    assert float(scores["art_max"]) == pytest.approx(1.0, abs=1e-5)

    prediction = engine.predict_pil(query)
    assert prediction["predictions"][0]["class_name"] == "001_bulbasaur"

class BatchedColorEncoder(DeterministicCLIPEncoder):
    """Deterministic color encoder that records batched image calls."""

    def __init__(self) -> None:
        super().__init__()
        self.batch_sizes: list[int] = []

    def encode_images(self, images: list[Image.Image]) -> torch.Tensor:
        self.batch_sizes.append(len(images))
        return torch.stack([self.encode_image(image) for image in images])


class TwoStageColorEncoder:
    """4D encoder with strong classes plus an ambiguous borderline color."""

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def encode_text(self, prompts: list[str]) -> torch.Tensor:
        rows: list[list[float]] = []
        for prompt in prompts:
            lower = prompt.lower()
            if "pikachu" in lower:
                rows.append([1.0, 0.0, 0.0, 0.0])
            elif "bulbasaur" in lower:
                rows.append([0.0, 1.0, 0.0, 0.0])
            elif "charmander" in lower:
                rows.append([0.0, 0.0, 1.0, 0.0])
            else:
                rows.append([0.0, 0.0, 0.0, 1.0])
        return torch.tensor(rows, dtype=torch.float32)

    def _vector(self, image: Image.Image) -> list[float]:
        red, green, blue = image.convert("RGB").resize((1, 1)).getpixel((0, 0))
        if red > 200 and green < 100 and blue < 100:
            return [1.0, 0.0, 0.0, 0.0]
        if green > 180 and red < 100 and blue < 100:
            return [0.0, 1.0, 0.0, 0.0]
        if blue > 180 and red < 100 and green < 150:
            return [0.0, 0.0, 1.0, 0.0]
        return [0.5, 0.5, 0.5, 0.5]

    def encode_image(self, image: Image.Image) -> torch.Tensor:
        return torch.tensor(self._vector(image), dtype=torch.float32)

    def encode_images(self, images: list[Image.Image]) -> torch.Tensor:
        self.batch_sizes.append(len(images))
        return torch.stack([self.encode_image(image) for image in images])


def test_predict_pil_batch_single_pass_matches_serial(tmp_path: Path) -> None:
    db_path, _database = _create_three_pokemon_db(tmp_path)
    encoder = BatchedColorEncoder()
    engine = CLIPPokedexClassifier(
        db_path,
        tmp_path / "batch_cache.pt",
        device="cpu",
        _encoder=encoder,
    )
    colors = ((240, 30, 30), (30, 200, 30), (30, 60, 220))
    images = [Image.new("RGB", (32, 32), color) for color in colors]

    batched = engine.predict_pil_batch(images, topk=3, use_tta=True)
    assert encoder.batch_sizes == [9]

    serial = [
        engine.predict_pil(image, topk=3, use_tta=True) for image in images
    ]
    for batch_result, serial_result in zip(batched, serial, strict=True):
        assert batch_result["is_background"] == serial_result["is_background"]
        assert batch_result["background_prob"] == pytest.approx(
            serial_result["background_prob"], abs=1e-5
        )
        batch_probs = {
            prediction["class_name"]: prediction["probability"]
            for prediction in batch_result["predictions"]
        }
        serial_probs = {
            prediction["class_name"]: prediction["probability"]
            for prediction in serial_result["predictions"]
        }
        assert set(batch_probs) == set(serial_probs)
        for class_name, probability in batch_probs.items():
            assert probability == pytest.approx(
                serial_probs[class_name], abs=1e-5
            )


def test_predict_pil_batch_two_stage_tta_for_five_images(tmp_path: Path) -> None:
    db_path, _database = _create_three_pokemon_db(tmp_path)
    encoder = TwoStageColorEncoder()
    engine = CLIPPokedexClassifier(
        db_path,
        tmp_path / "two_stage_cache.pt",
        device="cpu",
        _encoder=encoder,
    )
    colors = ((240, 30, 30), (30, 200, 30), (30, 60, 220), (128, 128, 128), (128, 128, 128))
    images = [Image.new("RGB", (32, 32), color) for color in colors]

    results = engine.predict_pil_batch(images, topk=3, use_tta=True)

    assert len(results) == 5
    # Stage 1 encodes all 5 originals; Stage 2 encodes only the 2 borderline
    # images' flip + center80 views.
    assert encoder.batch_sizes == [5, 4]
    assert results[0]["predictions"][0]["class_name"] == "025_pikachu"
    assert results[1]["predictions"][0]["class_name"] == "001_bulbasaur"
    assert results[2]["predictions"][0]["class_name"] == "004_charmander"
    assert results[3]["is_background"] is True
    assert results[4]["is_background"] is True


def _cosine_vector(cosine: float) -> list[float]:
    """Return a 3D unit vector whose dot product with [1, 0, 0] is ``cosine``."""
    return [cosine, (1.0 - cosine * cosine) ** 0.5, 0.0]


def _configure_saliency_free_engine(engine: CLIPPokedexClassifier) -> None:
    """Install neutral text/artwork/background prototypes for scoring checks."""
    engine._text_prototypes = torch.tensor(
        [
            [0.9, (1.0 - 0.9**2) ** 0.5, 0.0],
            [0.9, (1.0 - 0.9**2) ** 0.5, 0.0],
            [0.9, (1.0 - 0.9**2) ** 0.5, 0.0],
        ],
        dtype=torch.float32,
    )
    engine._view_prototypes = torch.tensor(
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    engine._view_class_indices = torch.arange(3, dtype=torch.int64)
    engine._background_prototypes = torch.tensor(
        [[0.0, 1.0, 0.0]] * 15, dtype=torch.float32
    )


def test_siglip_enrollment_calibration_rejects_cross_pokemon_cosine(
    tmp_path: Path,
) -> None:
    db_path, database = _create_three_pokemon_db(tmp_path)
    engine = CLIPPokedexClassifier(
        db_path,
        tmp_path / "siglip_calibration_cache.pt",
        device="cpu",
        _encoder=FixedImageEncoder(),
    )
    _configure_saliency_free_engine(engine)
    pikachu_index = engine._pokemon_index[25]
    image = Image.new("RGB", (24, 24))

    # Cross-Pokémon plushies sit at cosine ~0.82 for SigLIP-2 and must not
    # count as a strong enrolled match (gate = 0.88).
    database.add_prototype(
        25, _cosine_vector(0.82), engine.model_tag, source="webcam"
    )
    engine._load_enrolled_prototypes()
    weak = engine.score_pil(image)
    assert weak["strong_enrolled"] is False
    assert "siglip" in engine.clip_model_name.lower()

    # The same cosine clears the legacy OpenAI CLIP gate (0.80) unchanged.
    engine.clip_model_name = "ViT-B-16"
    legacy = engine.score_pil(image)
    assert legacy["strong_enrolled"] is True
    engine.clip_model_name = "ViT-B-16-SigLIP2"

    # A true same-toy match at cosine ~0.93 must pass and boost the prototype.
    database.clear_prototypes(model_tag=engine.model_tag)
    database.add_prototype(
        25, _cosine_vector(0.93), engine.model_tag, source="webcam"
    )
    engine._load_enrolled_prototypes()
    strong = engine.score_pil(image)
    assert strong["strong_enrolled"] is True
    assert float(strong["raw_z"][pikachu_index]) > float(weak["raw_z"][pikachu_index])


class _StubMatter:
    """Return a fixed matted RGB crop, or raise to simulate matting failure."""

    def __init__(self, matted: Image.Image | None, *, fail: bool = False) -> None:
        self._matted = matted
        self._fail = fail
        self.calls = 0

    def matte_crop(
        self, rgb: Image.Image
    ) -> tuple[Image.Image | None, Image.Image | None, float, bool]:
        self.calls += 1
        if self._fail:
            raise RuntimeError("matting backend exploded")
        return self._matted, None, 0.42, True


def test_enroll_image_fuses_matted_prototypes_and_survives_failure(
    tmp_path: Path,
) -> None:
    db_path, database = _create_three_pokemon_db(tmp_path)
    encoder = DeterministicCLIPEncoder()
    engine = CLIPPokedexClassifier(
        db_path,
        tmp_path / "matting_enroll_cache.pt",
        device="cpu",
        _encoder=encoder,
    )

    yellow = _solid_png_bytes((220, 190, 30))
    blue = Image.new("RGB", (24, 24), (0, 0, 250))
    matter = _StubMatter(blue)

    result = engine.enroll_image(yellow, pokemon_id=25, source="webcam", matter=matter)
    assert result == {"pokemon_id": 25, "prototype_count": 2}
    assert matter.calls == 1

    stored = database.list_prototypes(model_tag=engine.model_tag)
    assert len(stored) == 2
    assert [entry["source"] for entry in stored] == ["webcam", "webcam_flip"]
    assert all(
        torch.linalg.vector_norm(torch.tensor(entry["embedding"])).item()
        == pytest.approx(1.0)
        for entry in stored
    )
    yellow_vec = encoder.encode_image(Image.new("RGB", (24, 24), (220, 190, 30)))
    matted_vec = encoder.encode_image(blue)
    expected = torch.nn.functional.normalize(
        (0.45 * yellow_vec + 0.55 * matted_vec).unsqueeze(0), dim=1
    )[0]
    for entry in stored:
        assert torch.allclose(torch.tensor(entry["embedding"]), expected, atol=1e-6)

    # Matting failure must never break enrollment: it falls back to the plain
    # two-view prototype path with the original embedding.
    before = len(database.list_prototypes(model_tag=engine.model_tag))
    failing = _StubMatter(None, fail=True)
    result = engine.enroll_image(yellow, pokemon_id=4, source="upload", matter=failing)
    assert result == {"pokemon_id": 4, "prototype_count": 2}
    stored_after = database.list_prototypes(model_tag=engine.model_tag)
    assert len(stored_after) == before + 2
    plain_expected = torch.nn.functional.normalize(
        encoder.encode_image(Image.new("RGB", (24, 24), (220, 190, 30))).unsqueeze(0),
        dim=1,
    )[0]
    for entry in stored_after[-2:]:
        assert torch.allclose(
            torch.tensor(entry["embedding"]), plain_expected, atol=1e-6
        )


def test_prototype_management_helpers_list_delete_clear(tmp_path: Path) -> None:
    db_path, database = _create_three_pokemon_db(tmp_path)
    engine = CLIPPokedexClassifier(
        db_path,
        tmp_path / "management_cache.pt",
        device="cpu",
        _encoder=DeterministicCLIPEncoder(),
    )
    engine.enroll_image(_solid_png_bytes((220, 190, 30)), 25, "webcam")
    engine.enroll_image(_solid_png_bytes((30, 200, 60)), 1, "webcam")

    prototypes = engine.list_enrolled_prototypes()
    assert len(prototypes) == 4
    first = prototypes[0]
    assert set(first) == {
        "id",
        "pokemon_id",
        "slug",
        "name_zh",
        "source",
        "created_at",
    }
    assert "embedding" not in first
    pikachu_slug = next(p["slug"] for p in prototypes if p["pokemon_id"] == 25)
    assert pikachu_slug == "025_pikachu"

    target_id = first["id"]
    assert engine.delete_prototype(target_id) is True
    assert engine.delete_prototype(target_id) is False
    remaining = engine.list_enrolled_prototypes()
    assert len(remaining) == 3
    assert all(p["id"] != target_id for p in remaining)

    cleared = engine.clear_prototypes(pokemon_id=25)
    assert cleared == 1
    assert all(
        p["pokemon_id"] != 25 for p in engine.list_enrolled_prototypes()
    )

    total_cleared = engine.clear_prototypes()
    assert total_cleared == 2
    assert engine.list_enrolled_prototypes() == []


def test_clip_cache_chunks_text_prompts_for_full_pokedex(tmp_path: Path) -> None:
    """Text prompts chunk at 256 while preserving the normalized prototype shape."""
    db_path = tmp_path / "pokedex.db"
    database = PokedexDB(db_path)
    num_classes = 40
    for pokemon_id in range(1, num_classes + 1):
        database.upsert_pokemon(
            {
                "id": pokemon_id,
                "slug": f"{pokemon_id:03d}_poke{pokemon_id}",
                "name_zh": f"宝可梦{pokemon_id}",
                "name_en": f"Poke {pokemon_id}",
                "types": ["normal"],
            }
        )

    total_prompts = num_classes * len(REAL_TOY_PROMPTS)
    assert len(REAL_TOY_PROMPTS) == 7
    assert total_prompts == 280
    assert total_prompts > 256

    encoder = DeterministicCLIPEncoder()
    cache_path = tmp_path / "clip_cache.pt"
    engine = CLIPPokedexClassifier(
        db_path,
        cache_path,
        device="cpu",
        _encoder=encoder,
    )

    # 280 prompts -> 2 text chunks of <=256 plus 1 background call = 3 calls.
    assert encoder.text_calls == 3
    assert engine.cache_info["num_classes"] == num_classes
    assert engine._text_prototypes.shape == (num_classes, 20)
    # Rows stay L2-normalized after chunked encoding + mean pooling.
    norms = engine._text_prototypes.norm(dim=1)
    assert torch.allclose(norms, torch.ones(num_classes), atol=1e-5)

    cached = torch.load(cache_path, map_location="cpu", weights_only=True)
    assert cached["text_prototypes"].shape == (num_classes, 20)
    assert cached["view_prototypes"].shape == (0, 20)


def test_log_cardinality_softmax_temperature_scales_above_151(
    tmp_path: Path,
) -> None:
    db_path, database = _create_three_pokemon_db(tmp_path)
    engine = CLIPPokedexClassifier(
        db_path,
        tmp_path / "log_cardinality_cache.pt",
        device="cpu",
        _encoder=FixedImageEncoder(),
    )

    def _scores(
        raw_z: torch.Tensor,
        *,
        num_pokemon: int,
        is_background: bool,
        background_prob: float,
    ) -> dict[str, object]:
        return {
            "num_pokemon": num_pokemon,
            "fused_visual_branch": True,
            "raw_z": raw_z,
            "is_background": is_background,
            "background_prob": background_prob,
            "model_id": "stub",
            "model_name": "Stub Model",
            "backend": "stub",
            "format": "stub",
            "device": "cpu",
            "latency_ms": 1.0,
            "text_margin": 0.0,
            "art_max": 0.0,
        }

    # --- num_pokemon <= 151 keeps the exact 2.5 softmax scaling. ---
    small_raw_z = torch.tensor([3.0, 1.0, 0.0], dtype=torch.float32)
    engine.slugs = ["a", "b", "c"]
    small_prediction = engine._format_prediction(
        _scores(
            small_raw_z,
            num_pokemon=3,
            is_background=False,
            background_prob=0.0,
        ),
        topk=3,
    )
    expected_small = torch.softmax(2.5 * small_raw_z, dim=0)
    observed_small = torch.tensor(
        [entry["probability"] for entry in small_prediction["predictions"]],
        dtype=torch.float32,
    )
    assert torch.allclose(observed_small, expected_small, atol=1e-6)
    assert float(observed_small.sum()) == pytest.approx(1.0, abs=1e-5)

    # --- num_pokemon == 1025 sharpens top-1 past raw 2.5 while summing to 1. ---
    num_pokemon = 1025
    engine.slugs = [f"{index:04d}_poke" for index in range(num_pokemon)]
    large_raw_z = torch.full((num_pokemon,), -0.5, dtype=torch.float32)
    large_raw_z[0] = 4.0

    raw_baseline = torch.softmax(2.5 * large_raw_z, dim=0)

    sharp_prediction = engine._format_prediction(
        _scores(
            large_raw_z,
            num_pokemon=num_pokemon,
            is_background=False,
            background_prob=0.0,
        ),
        topk=num_pokemon,
    )
    sharp_values = torch.tensor(
        [entry["probability"] for entry in sharp_prediction["predictions"]],
        dtype=torch.float32,
    )
    assert float(sharp_values.sum()) == pytest.approx(1.0, abs=1e-4)
    assert float(sharp_values.max()) > float(raw_baseline.max())
    assert sharp_prediction["predictions"][0]["class_name"] == "0000_poke"

    # --- Background suppression still scales the vector down. ---
    background_prob = 0.5
    suppressed_prediction = engine._format_prediction(
        _scores(
            large_raw_z,
            num_pokemon=num_pokemon,
            is_background=True,
            background_prob=background_prob,
        ),
        topk=1,
    )
    suppressed_top1 = float(suppressed_prediction["predictions"][0]["probability"])
    assert suppressed_top1 < float(sharp_values.max())
    assert suppressed_top1 == pytest.approx(
        float(sharp_values.max()) * (1.0 - background_prob), abs=1e-6
    )


class _FastModeTTAEncoder(TwoStageColorEncoder):
    """Four-way encoder giving two clear hits, a dead background and borderline."""

    def _vector(self, image: Image.Image) -> list[float]:
        red, green, blue = image.convert("RGB").resize((1, 1)).getpixel((0, 0))
        if red > 200 and green < 100 and blue < 100:
            return [1.0, 0.0, 0.0, 0.0]  # clear hit A
        if green > 180 and red < 100 and blue < 100:
            return [0.0, 1.0, 0.0, 0.0]  # clear hit B
        if blue > 180 and red < 100 and green < 150:
            return [0.0, 0.0, 1.0, 0.0]  # dead SigLIP background
        return [0.0, 0.0, 0.0, 1.0]  # borderline


def _fast_mode_scores(vis_vec, ctx_vec, *, logit_scale: float = 100.0):
    """Deterministic ``_score_vectors`` stub keyed on the encoder's argmax."""
    del ctx_vec
    index = int(torch.argmax(vis_vec).item())
    scores: dict[str, object] = {
        "model_id": "clip_real_toy",
        "model_name": "SigLIP-2 ViT-B-16 (Real Toy)",
        "backend": "open_clip",
        "format": "clip_vit_b16",
        "device": "cpu",
        "latency_ms": 1.0,
        "fused_visual_branch": True,
        "num_pokemon": 3,
        "logit_scale": float(logit_scale),
    }
    if index in (0, 1):
        # top1 ~= 0.66: a clear hit for fast_mode (>= 0.60) but not the strict
        # non-fast bar (>= 0.80), so non-fast must spend TTA on it.
        scores.update(
            is_background=False,
            background_prob=0.05,
            text_margin=0.2,
            art_max=0.9,
            raw_z=torch.tensor([0.6, 0.1, 0.0], dtype=torch.float32),
        )
    elif index == 2:
        scores.update(
            is_background=True,
            background_prob=0.55,
            text_margin=-0.2,
            art_max=0.50,
            raw_z=torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32),
        )
    else:
        # top1 ~= 0.45: genuinely borderline in both modes.
        scores.update(
            is_background=False,
            background_prob=0.1,
            text_margin=0.05,
            art_max=0.7,
            raw_z=torch.tensor([0.2, 0.0, 0.0], dtype=torch.float32),
        )
    return scores


def test_predict_pil_batch_fast_mode_skips_tta_on_clear_hits_and_dead_bg(
    tmp_path: Path,
) -> None:
    db_path, _database = _create_three_pokemon_db(tmp_path)
    encoder = _FastModeTTAEncoder()
    engine = CLIPPokedexClassifier(
        db_path,
        tmp_path / "fast_mode_cache.pt",
        device="cpu",
        _encoder=encoder,
    )
    engine._score_vectors = _fast_mode_scores  # type: ignore[assignment]
    colors = (
        (240, 30, 30),  # clear hit A (top1 ~0.66)
        (30, 200, 30),  # clear hit B (top1 ~0.66)
        (30, 60, 220),  # dead SigLIP background
        (128, 128, 128),  # borderline (top1 ~0.45)
    )
    images = [Image.new("RGB", (32, 32), color) for color in colors]

    fast_results = engine.predict_pil_batch(images, topk=3, use_tta=True, fast_mode=True)
    # Stage 1 encodes all 4 originals; only the single borderline crop pays for
    # its flip + center-80 views (2 extra views).
    assert encoder.batch_sizes == [4, 2]
    fast_batch_sizes = list(encoder.batch_sizes)
    assert len(fast_results) == 4

    encoder.batch_sizes.clear()
    slow_results = engine.predict_pil_batch(images, topk=3, use_tta=True, fast_mode=False)
    # Non-fast keeps the strict 0.80 hit bar and strict background_prob >= 0.85
    # rule, so all 4 crops (2x 0.66 hits, 1x 0.55 SigLIP bg, 1x borderline) run
    # TTA (8 extra views).
    assert encoder.batch_sizes == [4, 8]
    assert len(slow_results) == 4

    fast_extra_views = fast_batch_sizes[1]
    assert fast_extra_views == 2
    assert fast_extra_views < encoder.batch_sizes[1]
