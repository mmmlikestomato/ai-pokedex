#!/usr/bin/env python3
"""Run real-world CLIP Pokédex blind tests and build an annotated review grid."""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

plt.rcParams["font.sans-serif"] = [
    "Hiragino Sans GB",
    "STHeiti",
    "Heiti TC",
    "PingFang HK",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

from src.clip_engine import CLIPPokedexClassifier
from src.detector import SubjectDetector, detect_and_classify
from src.pokedex_db import PokedexDB
from src.webapp import ModelService


def _decode_data_uri(value: str) -> Image.Image:
    """Decode a PNG data URI to RGB."""
    payload = base64.b64decode(value.split(",", 1)[1], validate=True)
    return Image.open(io.BytesIO(payload)).convert("RGB")


def run_blind_test(
    manifest_path: str | Path,
    output_grid: str | Path,
    *,
    db_path: str | Path = "data/pokedex.db",
    cache_path: str | Path = "data/clip_pokedex_prototypes.pt",
    min_confidence: float = 0.45,
    device: str = "auto",
) -> dict[str, Any]:
    """Evaluate manifest images and write an annotated two-row review grid."""
    manifest_file = Path(manifest_path)
    with manifest_file.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, list) or not manifest:
        raise ValueError("Manifest must be a non-empty JSON list.")
    database = PokedexDB(db_path)
    clip = CLIPPokedexClassifier(
        db_path, cache_path, device=device
    )
    detector = SubjectDetector()
    model_service = ModelService(outputs_dir="outputs", device=device)
    rows: list[dict[str, Any]] = []
    annotated_images: list[Image.Image] = []

    for index, item in enumerate(manifest):
        if not isinstance(item, dict):
            raise ValueError(f"Manifest item {index} must be an object.")
        kind = str(item.get("kind", "")).lower()
        if kind not in {"pokemon", "ood"}:
            raise ValueError(f"Manifest item {index} has invalid kind: {kind!r}")
        expected = str(item.get("expected", ""))
        image_path = Path(str(item["path"]))
        if not image_path.is_absolute():
            image_path = manifest_file.parent / image_path
        if not image_path.is_file():
            raise FileNotFoundError(f"Manifest image not found: {image_path}")
        result = detect_and_classify(
            image_path.read_bytes(),
            model_service,
            database,
            detector=detector,
            clip_classifier=clip,
            model_id="clip_real_toy",
            detect_mode="auto",
            min_confidence=min_confidence,
            topk=3,
            include_gradcam=False,
        )
        recognized = [
            subject
            for subject in result["subjects"]
            if subject["is_pokemon"] and subject.get("top_pokemon")
        ]
        expected_entry = database.get_by_slug(expected) if kind == "pokemon" else None
        if kind == "pokemon" and expected_entry is None:
            raise ValueError(
                f"Expected Pokémon {expected!r} does not exist in the database."
            )
        correct_subjects = (
            [
                subject
                for subject in recognized
                if int(subject["top_pokemon"]["id"])
                == int(expected_entry["id"])
            ]
            if expected_entry is not None
            else []
        )
        success = bool(correct_subjects) if kind == "pokemon" else not recognized
        extra_false_positives = (
            len(recognized) - len(correct_subjects)
            if kind == "pokemon"
            else len(recognized)
        )
        focus = correct_subjects[0] if correct_subjects else (recognized[0] if recognized else result["top_subject"])
        if focus and focus.get("top_pokemon"):
            predicted = (
                f"{focus['top_pokemon']['name_zh']} / "
                f"{focus['top_pokemon']['name_en']}"
            )
        elif focus:
            predicted = str(focus.get("best_guess_name") or "Unknown")
        else:
            predicted = "Unknown"
        confidence = float(focus["confidence"]) if focus else 0.0
        if recognized:
            reject_reason = "accepted"
        else:
            reject_reason = (
                str(result["top_subject"].get("reject_reason") or "rejected")
                if result["top_subject"]
                else "rejected"
            )
        row = {
            "index": index + 1,
            "kind": kind,
            "expected": expected,
            "predicted": predicted,
            "confidence": confidence,
            "is_pokemon": bool(recognized),
            "reject_reason": reject_reason,
            "extra_false_positives": max(0, int(extra_false_positives)),
            "latency_ms": float(result["latency_ms"]),
            "success": success,
        }
        rows.append(row)
        annotated_images.append(
            _decode_data_uri(result["annotated_image_b64"])
        )

    pokemon_rows = [row for row in rows if row["kind"] == "pokemon"]
    ood_rows = [row for row in rows if row["kind"] == "ood"]
    pokemon_recall = (
        sum(bool(row["success"]) for row in pokemon_rows) / len(pokemon_rows)
        if pokemon_rows
        else 0.0
    )
    ood_rejection_rate = (
        sum(bool(row["success"]) for row in ood_rows) / len(ood_rows)
        if ood_rows
        else 0.0
    )
    average_latency_ms = (
        sum(float(row["latency_ms"]) for row in rows) / len(rows)
    )

    print(
        f"{'#':>2}  {'Expected':<22}  {'Predicted':<30}  "
        f"{'Conf':>7}  {'Latency':>10}  {'is_pokemon':<10}  "
        f"{'Reject reason':<16}  Extra FP boxes"
    )
    print("-" * 132)
    for row in rows:
        print(
            f"{row['index']:>2}  {row['expected'][:22]:<22}  "
            f"{row['predicted'][:30]:<30}  "
            f"{row['confidence']:>6.1%}  {row['latency_ms']:>7.1f} ms  "
            f"{str(row['is_pokemon']):<10}  "
            f"{row['reject_reason'][:16]:<16}  {row['extra_false_positives']}"
        )
    print("-" * 132)
    print(f"Pokémon Recall: {pokemon_recall:.2%}")
    print(f"OOD Rejection Rate: {ood_rejection_rate:.2%}")
    print(f"Average Latency: {average_latency_ms:.1f} ms")

    columns = max(1, math.ceil(len(rows) / 2))
    figure, axes = plt.subplots(2, columns, figsize=(columns * 4.2, 8.5), squeeze=False)
    for axis, row, image in zip(axes.flat, rows, annotated_images, strict=False):
        axis.imshow(image)
        axis.set_title(
            f"{row['expected']} → {row['predicted']}\n"
            f"{row['confidence']:.1%} · {row['latency_ms']:.1f} ms · "
            f"Pokémon={row['is_pokemon']} · Extra FP={row['extra_false_positives']}",
            fontsize=8,
        )
        axis.axis("off")
    for axis in axes.flat[len(rows) :]:
        axis.axis("off")
    figure.suptitle(
        f"CLIP Blind Test · Pokémon Recall {pokemon_recall:.1%} · "
        f"OOD Rejection {ood_rejection_rate:.1%} · Avg {average_latency_ms:.1f} ms",
        fontsize=14,
    )
    figure.tight_layout()
    grid_path = Path(output_grid)
    grid_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        figure.savefig(grid_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(figure)
    return {
        "rows": rows,
        "pokemon_recall": pokemon_recall,
        "ood_rejection_rate": ood_rejection_rate,
        "average_latency_ms": average_latency_ms,
        "output_grid": str(grid_path),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a Pokédex CLIP blind test.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-grid", required=True)
    parser.add_argument("--db", default="data/pokedex.db")
    parser.add_argument("--cache", default="data/clip_pokedex_prototypes.pt")
    parser.add_argument("--min-confidence", type=float, default=0.45)
    parser.add_argument(
        "--device", choices=("auto", "mps", "cuda", "cpu"), default="auto"
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_blind_test(
        args.manifest,
        args.output_grid,
        db_path=args.db,
        cache_path=args.cache,
        min_confidence=args.min_confidence,
        device=args.device,
    )


if __name__ == "__main__":
    main()
