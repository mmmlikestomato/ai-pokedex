"""Offline tests for Phase 4A pretrained backbones and Pokédex data tooling."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import torch
from PIL import Image, ImageDraw

from src import pokedex_db
from src.dataset import build_dataloaders
from src.model import (
    MobileNetV3SmallClassifier,
    ResNet18PretrainedClassifier,
    build_model,
)
from src.pokedex_db import (
    GENERATION_RANGES,
    TYPE_LABELS_ZH,
    PokedexDB,
    generate_pokedex_imagefolder,
    pokemon_generation,
)


@pytest.mark.parametrize(
    ("model_name", "expected_type", "feature_dim"),
    [
        ("mobilenet_v3_small", MobileNetV3SmallClassifier, 576),
        ("resnet18_pretrained", ResNet18PretrainedClassifier, 512),
    ],
)
def test_pretrained_backbones_contract_without_downloads(
    model_name: str,
    expected_type: type[Any],
    feature_dim: int,
) -> None:
    config = {
        "model": {
            "name": model_name,
            "pretrained": False,
            "dropout": 0.2,
        }
    }
    model = build_model(config, num_classes=4)
    model.eval()
    with torch.inference_mode():
        inputs = torch.randn(2, 3, 128, 128)
        logits = model(inputs)
        features = model.extract_features(inputs)

    assert isinstance(model, expected_type)
    assert logits.shape == (2, 4)
    assert features.shape == (2, feature_dim)
    assert isinstance(model.get_target_layer(), torch.nn.Module)


def test_pokedex_database_crud_and_progress(tmp_path: Path) -> None:
    database = PokedexDB(tmp_path / "pokedex.db")
    artwork_path = tmp_path / "artwork" / "official_artwork.png"
    entry = {
        "id": 25,
        "slug": "025_pikachu",
        "name_zh": "皮卡丘",
        "name_en": "Pikachu",
        "types": ["electric"],
        "height_m": 0.4,
        "weight_kg": 6.0,
        "hp": 35,
        "attack": 55,
        "defense": 40,
        "sp_atk": 50,
        "sp_def": 50,
        "speed": 90,
        "flavor_text_zh": "脸颊两侧有储存电力的囊。",
        "artwork_path": str(artwork_path),
    }
    database.upsert_pokemon(entry)

    assert TYPE_LABELS_ZH["electric"]["zh"] == "电"
    assert len(TYPE_LABELS_ZH) == 18
    by_full_slug = database.get_by_slug("025_pikachu")
    by_plain_name = database.get_by_slug("pikachu")
    by_id = database.get_by_id(25)
    assert by_full_slug is not None and by_plain_name is not None and by_id is not None
    assert by_full_slug["id"] == 25
    assert by_plain_name["name_en"] == "Pikachu"
    assert by_id["types"] == ["electric"]
    assert by_id["types_zh"] == ["电"]
    assert by_id["discovered"] is False

    first = database.record_sighting(25, 0.72, source="webcam", model_name="res_cnn")
    second = database.record_sighting(25, 0.96, source="upload", model_name="se_res_cnn")
    assert first["id"] < second["id"]
    assert first["captured_at"].endswith("+00:00")

    all_records = database.list_all()
    discovered = database.list_all(discovered_only=True)
    assert len(all_records) == 1
    assert all_records[0]["discovered"] is True
    assert all_records[0]["capture_count"] == 2
    assert all_records[0]["best_confidence"] == pytest.approx(0.96)
    assert len(discovered) == 1
    assert database.get_progress() == {"discovered": 1, "total": 1}

    sightings = database.list_sightings(limit=10)
    assert len(sightings) == 2
    assert sightings[0]["name_zh"] == "皮卡丘"
    assert sightings[0]["slug"] == "025_pikachu"
    assert sightings[0]["artwork_path"] == str(artwork_path)
    assert sightings[0]["confidence"] == pytest.approx(0.96)


def test_lowercase_chinese_locale_and_metadata_refresh_without_image_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "pokedex.db"
    database = PokedexDB(db_path)
    artwork_path = (
        tmp_path / "assets" / "025_pikachu" / "official_artwork.png"
    )
    artwork_path.parent.mkdir(parents=True)
    artwork_path.write_bytes(b"existing-png-artwork")
    database.upsert_pokemon(
        {
            "id": 25,
            "slug": "025_pikachu",
            "name_zh": "Pikachu",
            "name_en": "Pikachu",
            "types": ["electric"],
            "flavor_text_zh": "Old English flavor text",
            "artwork_path": str(artwork_path),
        }
    )

    pokemon_payload = {
        "name": "pikachu",
        "sprites": {"other": {"official-artwork": {}, "home": {}}},
        "stats": [],
        "types": [{"slot": 1, "type": {"name": "electric"}}],
        "height": 4,
        "weight": 60,
    }
    species_payload = {
        "names": [
            {"language": {"name": "en"}, "name": "Pikachu"},
            {"language": {"name": "zh-hans"}, "name": "皮卡丘"},
        ],
        "flavor_text_entries": [
            {"language": {"name": "en"}, "flavor_text": "English text"},
            {
                "language": {"name": "zh-hans"},
                "flavor_text": "脸颊两侧\n有储存\f电力的囊。",
            },
        ],
    }

    def fake_fetch_json(url: str, *, timeout: float) -> dict[str, Any]:
        del timeout
        return species_payload if "pokemon-species" in url else pokemon_payload

    def unexpected_download(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("Existing artwork must not be downloaded again.")

    monkeypatch.setattr(pokedex_db, "_fetch_json", fake_fetch_json)
    monkeypatch.setattr(pokedex_db, "_download_png", unexpected_download)
    result = pokedex_db.fetch_gen1_pokedex(
        db_path,
        tmp_path / "assets",
        start_id=25,
        end_id=25,
        max_workers=1,
        timeout=1,
        refresh_metadata=True,
    )

    assert result == {"fetched": 1, "skipped": 0, "failed": []}
    refreshed = database.get_by_id(25)
    assert refreshed is not None
    assert refreshed["name_zh"] == "皮卡丘"
    assert refreshed["flavor_text_zh"] == "脸颊两侧 有储存 电力的囊。"
    assert refreshed["artwork_path"] == str(artwork_path)


def _write_sprite(path: Path, color: tuple[int, int, int]) -> None:
    """Write one transparent RGBA sprite bundle image."""
    image = Image.new("RGBA", (160, 160), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((22, 18, 138, 142), fill=(*color, 255))
    draw.ellipse((48, 45, 70, 67), fill=(255, 255, 255, 255))
    draw.ellipse((90, 45, 112, 67), fill=(255, 255, 255, 255))
    draw.arc((45, 70, 115, 125), 10, 170, fill=(30, 30, 30, 255), width=7)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def test_generate_imagefolder_counts_reproducibility_and_loader(tmp_path: Path) -> None:
    database = PokedexDB(tmp_path / "pokedex.db")
    assets_dir = tmp_path / "assets"
    pokemon = (
        (1, "001_bulbasaur", "妙蛙种子", "Bulbasaur", (64, 180, 110)),
        (4, "004_charmander", "小火龙", "Charmander", (235, 105, 58)),
        (7, "007_squirtle", "杰尼龟", "Squirtle", (70, 145, 220)),
    )
    for pokemon_id, slug, name_zh, name_en, color in pokemon:
        artwork_path = assets_dir / slug / "official_artwork.png"
        _write_sprite(artwork_path, color)
        database.upsert_pokemon(
            {
                "id": pokemon_id,
                "slug": slug,
                "name_zh": name_zh,
                "name_en": name_en,
                "types": ["grass"],
                "artwork_path": str(artwork_path),
            }
        )

    output_dir = tmp_path / "pokemon_gen1"
    summary = generate_pokedex_imagefolder(
        tmp_path / "pokedex.db",
        output_dir,
        image_size=32,
        train_per_class=2,
        val_per_class=1,
        test_per_class=1,
        seed=42,
    )
    assert summary == {
        "num_classes": 3,
        "train_images": 6,
        "val_images": 3,
        "test_images": 3,
        "output_dir": str(output_dir),
    }
    for split, expected_count in (("train", 6), ("val", 3), ("test", 3)):
        files = sorted((output_dir / split).glob("*/*.png"))
        assert len(files) == expected_count
        with Image.open(files[0]) as generated:
            assert generated.mode == "RGB"
            assert generated.size == (32, 32)

    first_hashes = {
        path.relative_to(output_dir): path.read_bytes()
        for path in sorted(output_dir.glob("*/*/*.png"))
    }
    generate_pokedex_imagefolder(
        tmp_path / "pokedex.db",
        output_dir,
        image_size=32,
        train_per_class=2,
        val_per_class=1,
        test_per_class=1,
        seed=42,
    )
    second_hashes = {
        path.relative_to(output_dir): path.read_bytes()
        for path in sorted(output_dir.glob("*/*/*.png"))
    }
    assert first_hashes == second_hashes

    config = {
        "seed": 9,
        "device": "cpu",
        "dataset": {
            "type": "imagefolder",
            "data_dir": str(output_dir),
            "image_size": 32,
            "batch_size": 4,
            "num_workers": 0,
            "augmentation": "none",
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
        },
    }
    train_loader, val_loader, test_loader, class_names = build_dataloaders(config)
    assert class_names == ["001_bulbasaur", "004_charmander", "007_squirtle"]
    train_inputs, _ = next(iter(train_loader))
    val_inputs, _ = next(iter(val_loader))
    test_inputs, _ = next(iter(test_loader))
    assert train_inputs.shape == (4, 3, 32, 32)
    assert val_inputs.shape == (3, 3, 32, 32)
    assert test_inputs.shape == (3, 3, 32, 32)


def test_pokemon_generation_ranges_and_get_by_id(tmp_path: Path) -> None:
    """National-Dex IDs map to the correct generation without schema changes."""
    expected = {
        1: 1,
        151: 1,
        152: 2,
        282: 3,
        448: 4,
        658: 6,
        778: 7,
        815: 8,
        906: 9,
        1025: 9,
    }
    for pokemon_id, generation in expected.items():
        assert pokemon_generation(pokemon_id) == generation

    # Defensive clamping for out-of-range ids.
    assert pokemon_generation(0) == 1
    assert pokemon_generation(-5) == 1
    assert pokemon_generation(1026) == 9

    assert len(GENERATION_RANGES) == 9
    assert GENERATION_RANGES[0] == (1, 1, 151, "关都", "Kanto")
    assert GENERATION_RANGES[-1] == (9, 906, 1025, "帕底亚", "Paldea")

    database = PokedexDB(tmp_path / "pokedex.db")
    database.upsert_pokemon(
        {
            "id": 448,
            "slug": "448_lucario",
            "name_zh": "路卡利欧",
            "name_en": "Lucario",
            "types": ["fighting", "steel"],
        }
    )
    record = database.get_by_id(448)
    assert record is not None
    assert record["generation"] == 4
