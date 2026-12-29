"""Single-image and directory inference."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from .dataset import build_transforms
from .model import build_model
from .utils import get_device, load_checkpoint


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def predict_images(
    checkpoint: str | Path,
    image_path: str | Path,
    *,
    topk: int = 3,
    device: str = "auto",
    print_results: bool = True,
) -> list[dict[str, Any]]:
    """Predict the top classes for one image or every image in a directory."""
    if topk < 1:
        raise ValueError("topk must be at least 1.")
    source = Path(image_path)
    if source.is_dir():
        paths = sorted(
            path
            for path in source.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not paths:
            raise FileNotFoundError(f"No supported images found in directory: {source}")
    elif source.is_file():
        paths = [source]
    else:
        raise FileNotFoundError(f"Image path not found: {source}")

    resolved_device = get_device(device)
    checkpoint_data = load_checkpoint(checkpoint, resolved_device)
    config: dict[str, Any] = checkpoint_data["config"]
    class_names = [str(name) for name in checkpoint_data["class_names"]]
    model = build_model(config, num_classes=len(class_names)).to(resolved_device)
    model.load_state_dict(checkpoint_data["model_state_dict"])
    model.eval()

    data_config = config["dataset"]
    transform = build_transforms(
        int(data_config.get("image_size", 32)),
        data_config.get("mean", (0.485, 0.456, 0.406)),
        data_config.get("std", (0.229, 0.224, 0.225)),
        is_train=False,
    )
    tensors: list[torch.Tensor] = []
    for path in paths:
        with Image.open(path) as image:
            tensors.append(transform(image.convert("RGB")))
    batch = torch.stack(tensors).to(resolved_device)
    with torch.inference_mode():
        probabilities = torch.softmax(model(batch), dim=1).cpu()

    effective_topk = min(topk, len(class_names))
    results: list[dict[str, Any]] = []
    for path, class_probabilities in zip(paths, probabilities, strict=True):
        values, indices = torch.topk(class_probabilities, k=effective_topk)
        predictions = [
            {
                "class_name": class_names[int(index)],
                "probability": float(value),
            }
            for value, index in zip(values, indices, strict=True)
        ]
        result = {"path": str(path), "predictions": predictions}
        results.append(result)
        if print_results:
            print(f"Image: {path}")
            for rank, prediction in enumerate(predictions, start=1):
                print(
                    f"  {rank}. {prediction['class_name']:<20} "
                    f"{prediction['probability']:.2%}"
                )
    return results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify local images.")
    parser.add_argument("--checkpoint", required=True, help="Path to best.pt or last.pt.")
    parser.add_argument("--image", required=True, help="Image file or image directory.")
    parser.add_argument("--topk", type=int, default=3, help="Number of classes to print.")
    parser.add_argument(
        "--device",
        choices=("auto", "mps", "cuda", "cpu"),
        default="auto",
    )
    return parser.parse_args()


def main() -> None:
    """Run prediction from command-line arguments."""
    args = _parse_args()
    predict_images(
        args.checkpoint,
        args.image,
        topk=args.topk,
        device=args.device,
        print_results=True,
    )


if __name__ == "__main__":
    main()
