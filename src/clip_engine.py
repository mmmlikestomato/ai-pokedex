"""OpenCLIP zero-shot and real-toy few-shot Pokédex recognition."""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import threading
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as functional
from PIL import Image, ImageOps

from .pokedex_db import PokedexDB


REAL_TOY_PROMPTS = (
    "a photo of a {name_en} plush toy",
    "a real life photo of a {name_en} stuffed animal plushie",
    "a photo of a {name_en} pokemon figurine or toy",
    "a close-up photo of {name_en} pokemon",
    "a cute cartoon drawing or chibi sticker of {name_en} pokemon",
    "an official illustration of {name_en}, a {types_en} type pokemon",
    "a photo of {name_en} pokemon on a phone screen or card",
)

NON_POKEMON_PROMPTS = (
    "a photo of a human face",
    "a photo of a person",
    "a photo of an empty desk",
    "a photo of a room wall",
    "a photo of a keyboard",
    "a photo of a coffee mug",
    "a photo of a water bottle",
    "a photo of a book",
    "a photo of a chair",
    "a photo of a blurry empty background",
    "a photo of a brown teddy bear stuffed animal",
    "a photo of a regular stuffed animal toy like a bear, bunny, or dog",
    "a photo of a Disney or Sanrio character plush doll",
    "a photo of a yellow rubber bath duck or bath toy",
    "a photo of a plastic robot or superhero action figure",
    "a photo of a cute yellow duck or chick plush toy",
    "a photo of a window frame, curtain, radiator, or room corner",
    "a photo of a real cat or dog pet",
    "a photo of a real turtle, tortoise, frog, or rabbit",
    "a photo of a coffee mug, cup, or kitchenware",
    "a photo of a computer keyboard or office electronics",
    "a photo of a dinosaur skeleton or museum exhibit",
    "a pink round Nintendo Kirby video game character or plush",
    "a chubby grey tabby Pusheen cartoon cat illustration or plush",
    "a blue robot cat Doraemon anime character or toy",
    "a green dinosaur Yoshi or Super Mario Nintendo character",
    "a yellow SpongeBob, Minion, Pac-Man, or Winnie the Pooh cartoon character",
    "a Japanese Studio Ghibli Totoro, blue alien Stitch, or cartoon mascot",
)

CACHE_SCHEMA_VERSION = 8
CANONICAL_ARTWORK_VIEWS = ("official_artwork.png", "home.png")


def _resolve_device(device: str) -> torch.device:
    """Resolve auto as MPS, CUDA, then CPU."""
    normalized = device.lower()
    if normalized == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    resolved = torch.device(device)
    if resolved.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable.")
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    return resolved


def _normalize_rows(values: Any) -> torch.Tensor:
    """Convert encoder output to a finite, float32, L2-normalized CPU matrix."""
    matrix = torch.as_tensor(values, dtype=torch.float32).detach().cpu()
    if matrix.ndim == 1:
        matrix = matrix.unsqueeze(0)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or not torch.isfinite(matrix).all():
        raise ValueError("Encoder output must be a finite 1D or 2D numeric array.")
    norms = torch.linalg.vector_norm(matrix, dim=1, keepdim=True).clamp_min(1e-12)
    return matrix / norms


def _png_data_uri(image: Image.Image) -> str:
    """Encode a PIL image as a PNG data URI."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _load_rgb_on_neutral(path: Path) -> Image.Image:
    """Composite an RGBA asset onto a neutral light-gray RGB canvas."""
    with Image.open(path) as source:
        rgba = source.convert("RGBA")
    canvas = Image.new("RGBA", rgba.size, (245, 245, 245, 255))
    return Image.alpha_composite(canvas, rgba).convert("RGB")


def _collect_artwork_paths(artwork_path: str | Path | None) -> list[Path]:
    """Collect canonical non-shiny artwork views plus an optional custom file."""
    if artwork_path is None:
        return []
    artwork_file = Path(artwork_path)
    folder = artwork_file.parent
    paths = [folder / filename for filename in CANONICAL_ARTWORK_VIEWS]
    paths = [path for path in paths if path.is_file()]
    excluded_names = {
        "official_artwork.png",
        "home.png",
        "official_shiny.png",
    }
    if artwork_file.name not in excluded_names and artwork_file.is_file():
        paths.append(artwork_file)
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen:
            unique.append(path)
            seen.add(resolved)
    return unique


def _center_crop_80(image_rgb: Image.Image) -> Image.Image:
    """Return the central 80% crop (10% margin on each side)."""
    original = image_rgb.convert("RGB")
    width, height = original.size
    crop_x = max(1, int(round(width * 0.10)))
    crop_y = max(1, int(round(height * 0.10)))
    crop_box = (
        crop_x,
        crop_y,
        max(crop_x + 1, width - crop_x),
        max(crop_y + 1, height - crop_y),
    )
    return original.crop(crop_box)


class _OpenCLIPEncoder:
    """Lazy OpenCLIP model wrapper exposing text and image encoders."""

    def __init__(
        self,
        model_name: str,
        pretrained: str,
        device: torch.device,
    ) -> None:
        import open_clip

        model, _train_transform, preprocess = open_clip.create_model_and_transforms(
            model_name=model_name,
            pretrained=pretrained,
            device=str(device),
        )
        self.model = model.eval()
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.device = device

    def encode_text(self, prompts: list[str]) -> torch.Tensor:
        """Encode one batch of text prompts with OpenCLIP."""
        tokens = self.tokenizer(prompts).to(self.device)
        with torch.inference_mode():
            return self.model.encode_text(tokens).float()

    def encode_image(self, image: Image.Image) -> torch.Tensor:
        """Encode one RGB PIL image with OpenCLIP's evaluation transform."""
        tensor = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            if self.device.type in {"mps", "cuda"}:
                with torch.autocast(
                    device_type=self.device.type, dtype=torch.float16
                ):
                    return self.model.encode_image(tensor).float()
            return self.model.encode_image(tensor).float()

    def encode_images(self, images: list[Image.Image]) -> torch.Tensor:
        """Encode a batch of RGB images in one OpenCLIP forward pass."""
        tensors = torch.stack(
            [self.preprocess(image.convert("RGB")) for image in images]
        ).to(self.device)
        with torch.inference_mode():
            if self.device.type in {"mps", "cuda"}:
                with torch.autocast(
                    device_type=self.device.type, dtype=torch.float16
                ):
                    return self.model.encode_image(tensors).float()
            return self.model.encode_image(tensors).float()


class CLIPPokedexClassifier:
    """Zero-shot toy prompts plus enrolled real-toy prototypes."""

    model_id = "clip_real_toy"
    model_name = "SigLIP-2 ViT-B-16 (Real Toy)"
    backend = "open_clip"
    model_format = "clip_vit_b16"

    def __init__(
        self,
        db_path: str | Path | PokedexDB = "data/pokedex.db",
        cache_path: str | Path = "data/clip_pokedex_prototypes.pt",
        *,
        device: str = "auto",
        model_name: str = "ViT-B-16-SigLIP2",
        pretrained: str = "webli",
        model_tag: str | None = None,
        _encoder: Any = None,
        force_rebuild: bool = False,
    ) -> None:
        self.database = db_path if isinstance(db_path, PokedexDB) else PokedexDB(db_path)
        self.cache_path = Path(cache_path)
        self.device = _resolve_device(device)
        self.clip_model_name = model_name
        self.pretrained = pretrained
        self.model_name = (
            "SigLIP-2 ViT-B-16 (Real Toy)"
            if "siglip" in model_name.lower()
            else f"CLIP {model_name} (Real Toy)"
        )
        self.model_tag = (
            model_tag or f"open_clip:{model_name}:{pretrained}:multiview-v8"
        )
        self._encoder = _encoder
        self._lock = threading.RLock()
        self.slugs: list[str] = []
        self.pokemon_ids: list[int] = []
        self._pokemon_index: dict[int, int] = {}
        self._text_prototypes = torch.empty((0, 0), dtype=torch.float32)
        self._view_prototypes = torch.empty((0, 0), dtype=torch.float32)
        self._view_class_indices = torch.empty((0,), dtype=torch.int64)
        self._background_prototypes = torch.empty((0, 0), dtype=torch.float32)
        self._enrolled: dict[int, list[torch.Tensor]] = {}
        self.cache_info: dict[str, Any] = {}
        if force_rebuild:
            self.build_cache(force=True)
        else:
            self._load_cache_or_build()
        self._load_enrolled_prototypes()

    def _ensure_encoder(self) -> Any:
        """Create the real OpenCLIP encoder only when one is needed."""
        if self._encoder is None:
            self._encoder = _OpenCLIPEncoder(
                self.clip_model_name, self.pretrained, self.device
            )
        return self._encoder

    def _encode_text(self, prompts: list[str]) -> torch.Tensor:
        """Encode and normalize text with either adapter or injected encoder."""
        encoder = self._ensure_encoder()
        if hasattr(encoder, "encode_text"):
            values = encoder.encode_text(prompts)
        elif callable(encoder):
            values = encoder(prompts)
        else:
            raise TypeError("Injected encoder must provide encode_text().")
        matrix = _normalize_rows(values)
        if matrix.shape[0] != len(prompts):
            raise ValueError("Text encoder returned the wrong number of vectors.")
        return matrix

    def _encode_image(self, image: Image.Image) -> torch.Tensor:
        """Encode and normalize one RGB image with the active encoder."""
        encoder = self._ensure_encoder()
        if hasattr(encoder, "encode_image"):
            values = encoder.encode_image(image.convert("RGB"))
        elif callable(encoder):
            values = encoder(image.convert("RGB"))
        else:
            raise TypeError("Injected encoder must provide encode_image().")
        return _normalize_rows(values)[0]

    def _encode_image_batch(self, images: list[Image.Image]) -> torch.Tensor:
        """Encode multiple images together when the encoder supports batching."""
        encoder = self._ensure_encoder()
        if hasattr(encoder, "encode_images"):
            values = encoder.encode_images(
                [image.convert("RGB") for image in images]
            )
            matrix = _normalize_rows(values)
            if matrix.shape[0] != len(images):
                raise ValueError("Image encoder returned the wrong batch size.")
            return matrix
        return torch.stack([self._encode_image(image) for image in images])

    def _encode_image_tta(self, image_rgb: Image.Image) -> torch.Tensor:
        """Fuse original, horizontal-flip, and 80% center-crop embeddings."""
        original = image_rgb.convert("RGB")
        flipped = original.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        center_crop = _center_crop_80(original)
        views = self._encode_image_batch([original, flipped, center_crop])
        weights = torch.tensor([0.45, 0.30, 0.25], dtype=torch.float32).unsqueeze(1)
        return _normalize_rows((views * weights).sum(dim=0))[0]

    def _matted_stream_vectors(
        self,
        image_rgb: Image.Image,
        matted_rgb: Image.Image,
        *,
        use_tta: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (vis_vec, orig_vis_vec, ctx_vec) fusing matted + original.

        All views are encoded in a single batch so the pure original stream
        costs zero extra CLIP forward passes. ``orig_vis_vec`` lets the caller
        prove the matte never hurts visual matching (see ``score_pil``).
        """
        orig = image_rgb.convert("RGB")
        matted = matted_rgb.convert("RGB")
        if use_tta:
            matted_flip = matted.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            views = self._encode_image_batch(
                [
                    matted,
                    matted_flip,
                    _center_crop_80(matted),
                    orig,
                    _center_crop_80(orig),
                ]
            )
            vis_weights = torch.tensor(
                [0.32, 0.20, 0.13, 0.22, 0.13], dtype=torch.float32
            ).unsqueeze(1)
            orig_weights = torch.tensor(
                [0.65, 0.35], dtype=torch.float32
            ).unsqueeze(1)
            orig_vis_vec = _normalize_rows(
                (views[3:5] * orig_weights).sum(dim=0)
            )[0]
        else:
            views = self._encode_image_batch([matted, orig])
            vis_weights = torch.tensor([0.65, 0.35], dtype=torch.float32).unsqueeze(1)
            orig_vis_vec = views[1]
        vis_vec = _normalize_rows((views * vis_weights).sum(dim=0))[0]
        # Keep the context/OOD stream 100% pure original so cutting out random
        # background clutter onto neutral gray can never dilute OOD rejection.
        ctx_vec = orig_vis_vec
        return vis_vec, orig_vis_vec, ctx_vec

    def build_cache(self, *, force: bool = False) -> dict[str, Any]:
        """Encode prompt/image prototypes and atomically write the disk cache."""
        if not force:
            cached = self._read_valid_cache()
            if cached is not None:
                self._apply_cache(cached)
                return self.cache_info

        background = self._encode_text(list(NON_POKEMON_PROMPTS))
        entries = self.database.list_all()
        slugs = [str(entry["slug"]) for entry in entries]
        pokemon_ids = [int(entry["id"]) for entry in entries]
        if entries:
            prompt_strings = [
                template.format(
                    name_en=str(entry["name_en"]).lower(),
                    types_en=" and ".join(
                        str(value) for value in entry.get("types", [])
                    )
                    or "unknown",
                )
                for entry in entries
                for template in REAL_TOY_PROMPTS
            ]
            # Chunk text encoding so a 1,025-class Pokédex (7,175 prompts)
            # never feeds one giant batch into the MPS/CLIP encoder at once.
            if len(prompt_strings) > 256:
                all_text = torch.cat(
                    [
                        self._encode_text(prompt_strings[index : index + 256])
                        for index in range(0, len(prompt_strings), 256)
                    ],
                    dim=0,
                )
            else:
                all_text = self._encode_text(prompt_strings)
            text_matrix = all_text.reshape(
                len(entries), len(REAL_TOY_PROMPTS), -1
            ).mean(dim=1)
            text_matrix = _normalize_rows(text_matrix)
            # Collect (class_index, view_path) pairs, then load and encode the
            # artwork in bounded batches so 2,050+ images stay OOM-safe.
            pending_views: list[tuple[int, Path]] = []
            for class_index, entry in enumerate(entries):
                for view_path in _collect_artwork_paths(entry.get("artwork_path")):
                    pending_views.append((class_index, view_path))
            view_prototypes: list[torch.Tensor] = []
            view_class_indices: list[int] = []
            batch_images: list[Image.Image] = []
            batch_indices: list[int] = []

            def _flush_artwork_batch() -> None:
                if not batch_images:
                    return
                encoded = self._encode_image_batch(list(batch_images))
                view_prototypes.extend(row for row in encoded)
                view_class_indices.extend(batch_indices)
                batch_images.clear()
                batch_indices.clear()

            for class_index, view_path in pending_views:
                try:
                    image = _load_rgb_on_neutral(view_path)
                except (OSError, ValueError):
                    continue
                batch_images.append(image)
                batch_indices.append(class_index)
                if len(batch_images) >= 64:
                    _flush_artwork_batch()
            _flush_artwork_batch()
            visual_matrix = (
                torch.stack(view_prototypes)
                if view_prototypes
                else torch.empty((0, text_matrix.shape[1]), dtype=torch.float32)
            )
            visual_indices = torch.tensor(view_class_indices, dtype=torch.int64)
            text_prototypes = text_matrix
        else:
            text_prototypes = torch.empty((0, background.shape[1]), dtype=torch.float32)
            visual_matrix = torch.empty((0, background.shape[1]), dtype=torch.float32)
            visual_indices = torch.empty((0,), dtype=torch.int64)

        payload = {
            "cache_version": CACHE_SCHEMA_VERSION,
            "model_tag": self.model_tag,
            "slugs": slugs,
            "pokemon_ids": pokemon_ids,
            "text_prototypes": text_prototypes.cpu(),
            "view_prototypes": visual_matrix.cpu(),
            "view_class_indices": visual_indices.cpu(),
            "background_prototypes": background.cpu(),
        }
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(self.cache_path)
        self._apply_cache(payload)
        self.cache_info["cache_hit"] = False
        self.cache_info["cache_path"] = str(self.cache_path)
        return self.cache_info

    def _read_valid_cache(self) -> dict[str, Any] | None:
        """Load a cache only when model tag, class order, and shapes still match."""
        if not self.cache_path.is_file():
            return None
        try:
            cached = torch.load(
                self.cache_path, map_location="cpu", weights_only=True
            )
            entries = self.database.list_all()
            expected_slugs = [str(entry["slug"]) for entry in entries]
            expected_ids = [int(entry["id"]) for entry in entries]
            text = cached["text_prototypes"]
            views = cached["view_prototypes"]
            view_indices = cached["view_class_indices"]
            background = cached["background_prototypes"]
            if (
                cached.get("cache_version") != CACHE_SCHEMA_VERSION
                or cached.get("model_tag") != self.model_tag
                or list(cached.get("slugs", [])) != expected_slugs
                or list(cached.get("pokemon_ids", [])) != expected_ids
                or not isinstance(text, torch.Tensor)
                or not isinstance(views, torch.Tensor)
                or not isinstance(view_indices, torch.Tensor)
                or not isinstance(background, torch.Tensor)
                or text.ndim != 2
                or views.ndim != 2
                or view_indices.ndim != 1
                or background.ndim != 2
                or text.shape[0] != len(expected_ids)
                or views.shape[0] != view_indices.shape[0]
                or background.shape[0] != len(NON_POKEMON_PROMPTS)
                or text.shape[1] != background.shape[1]
                or views.shape[1] != background.shape[1]
                or (
                    view_indices.numel()
                    and (
                        int(view_indices.min()) < 0
                        or int(view_indices.max()) >= len(expected_ids)
                    )
                )
            ):
                return None
            return cached
        except (OSError, RuntimeError, KeyError, TypeError, ValueError):
            return None

    def _apply_cache(self, cached: dict[str, Any]) -> None:
        """Install normalized CPU tensors from a cache payload."""
        self.slugs = list(cached["slugs"])
        self.pokemon_ids = [int(value) for value in cached["pokemon_ids"]]
        self._pokemon_index = {
            pokemon_id: index
            for index, pokemon_id in enumerate(self.pokemon_ids)
        }
        self._text_prototypes = cached["text_prototypes"].detach().cpu().float()
        self._view_prototypes = cached["view_prototypes"].detach().cpu().float()
        self._view_class_indices = (
            cached["view_class_indices"].detach().cpu().long()
        )
        self._background_prototypes = (
            cached["background_prototypes"].detach().cpu().float()
        )
        self.cache_info = {
            "cache_path": str(self.cache_path),
            "num_classes": len(self.slugs),
            "num_views": int(self._view_prototypes.shape[0]),
            "num_background_prompts": int(self._background_prototypes.shape[0]),
            "embedding_dim": int(self._background_prototypes.shape[1]),
        }

    def _load_cache_or_build(self) -> None:
        """Load a valid prototype cache or build it once."""
        cached = self._read_valid_cache()
        if cached is None:
            self.build_cache(force=True)
        else:
            self._apply_cache(cached)
            self.cache_info["cache_hit"] = True

    def _load_enrolled_prototypes(self) -> None:
        """Load user-enrolled embeddings from SQLite into memory."""
        enrolled: dict[int, list[torch.Tensor]] = {}
        for prototype in self.database.list_prototypes(self.model_tag):
            vector = _normalize_rows(prototype["embedding"])[0]
            enrolled.setdefault(int(prototype["pokemon_id"]), []).append(vector)
        self._enrolled = enrolled

    def list_enrolled_prototypes(self) -> list[dict[str, Any]]:
        """List enrolled prototype metadata for this model tag (no vectors)."""
        with self._lock:
            prototypes = self.database.list_prototypes(self.model_tag)
        metadata: list[dict[str, Any]] = []
        for prototype in prototypes:
            metadata.append(
                {
                    "id": int(prototype["id"]),
                    "pokemon_id": int(prototype["pokemon_id"]),
                    "slug": prototype.get("slug"),
                    "name_zh": prototype.get("name_zh"),
                    "source": prototype.get("source"),
                    "created_at": prototype.get("created_at"),
                }
            )
        return metadata

    def delete_prototype(self, prototype_id: int) -> bool:
        """Delete one enrolled prototype and refresh the in-memory cache."""
        with self._lock:
            deleted = self.database.delete_prototype(int(prototype_id))
            self._load_enrolled_prototypes()
        return bool(deleted)

    def clear_prototypes(self, pokemon_id: int | None = None) -> int:
        """Clear enrolled prototypes (optionally one Pokémon) and reload."""
        with self._lock:
            count = self.database.clear_prototypes(
                pokemon_id=pokemon_id, model_tag=self.model_tag
            )
            self._load_enrolled_prototypes()
        return int(count)

    def score_pil(
        self,
        image_rgb: Image.Image,
        *,
        logit_scale: float = 100.0,
        use_tta: bool = True,
        matted_rgb: Image.Image | None = None,
    ) -> dict[str, Any]:
        """Compute calibrated CLIP class z-scores and OOD diagnostics."""
        if logit_scale <= 0.0:
            raise ValueError("logit_scale must be positive.")
        with self._lock:
            start = time.perf_counter()
            has_matted = matted_rgb is not None
            orig_vis_vec: torch.Tensor | None = None
            if matted_rgb is not None:
                vis_vec, orig_vis_vec, ctx_vec = self._matted_stream_vectors(
                    image_rgb, matted_rgb, use_tta=use_tta
                )
            else:
                image_vector = (
                    self._encode_image_tta(image_rgb)
                    if use_tta
                    else self._encode_image(image_rgb.convert("RGB"))
                )
                vis_vec = image_vector
                ctx_vec = image_vector
            latency_ms = (time.perf_counter() - start) * 1000.0
        return self._score_vectors(
            vis_vec,
            ctx_vec,
            orig_vis_vec=orig_vis_vec,
            has_matted=has_matted,
            logit_scale=logit_scale,
            latency_ms=latency_ms,
        )

    def _score_vectors(
        self,
        vis_vec: torch.Tensor,
        ctx_vec: torch.Tensor,
        *,
        orig_vis_vec: torch.Tensor | None = None,
        has_matted: bool = False,
        logit_scale: float = 100.0,
        latency_ms: float = 0.0,
    ) -> dict[str, Any]:
        """Turn precomputed visual/context vectors into calibrated scores."""
        is_siglip = "siglip" in self.clip_model_name.lower()
        num_pokemon = len(self.slugs)
        enrolled_scores = torch.full(
            (num_pokemon,), float("-inf"), dtype=torch.float32
        )
        enrolled_indices: list[int] = []
        strong_enrolled_match = False
        if num_pokemon:
            text_similarities = (
                ctx_vec.unsqueeze(0) @ self._text_prototypes.T
            ).squeeze(0)
            for pokemon_id, vectors in self._enrolled.items():
                index = self._pokemon_index.get(pokemon_id)
                if index is None:
                    continue
                stacked = torch.stack(vectors)
                enrolled_similarity = torch.maximum(
                    stacked @ ctx_vec, stacked @ vis_vec
                )
                best_enrolled = enrolled_similarity.max()
                enrolled_scores[index] = best_enrolled
                enrolled_indices.append(index)
                enrolled_strong_thresh = 0.88 if is_siglip else 0.80
                if float(best_enrolled.item()) >= enrolled_strong_thresh:
                    strong_enrolled_match = True
        else:
            text_similarities = torch.empty((0,), dtype=torch.float32)
        background_similarities = (
            ctx_vec.unsqueeze(0) @ self._background_prototypes.T
        ).squeeze(0)
        all_text_logits = torch.cat(
            [text_similarities, background_similarities]
        ) * float(logit_scale)
        all_text_probabilities = torch.softmax(all_text_logits, dim=0)
        background_prob = float(
            all_text_probabilities[num_pokemon:].sum().item()
        )
        predicted_index = int(
            torch.cat([text_similarities, background_similarities]).argmax().item()
        )
        text_margin = (
            float(
                text_similarities.max().item()
                - background_similarities.max().item()
            )
            if num_pokemon and background_similarities.numel()
            else 0.0
        )
        artwork_nonzero = self._view_prototypes.shape[0] > 0
        fused_visual_branch = num_pokemon >= 2 and artwork_nonzero
        if fused_visual_branch:
            # SigLIP-2 has a shifted similarity geometry versus the 2021
            # OpenAI CLIP ViT-B-16 model, so its gates are calibrated
            # separately below.
            # Score-floor guard: matting must never hurt visual matching or
            # manufacture false positives on non-Pokémon background crops.
            if has_matted and orig_vis_vec is not None:
                mat_max = float(
                    (vis_vec.unsqueeze(0) @ self._view_prototypes.T)
                    .max()
                    .item()
                )
                orig_max = float(
                    (orig_vis_vec.unsqueeze(0) @ self._view_prototypes.T)
                    .max()
                    .item()
                )
                min_margin = -0.032 if is_siglip else 0.005
                if mat_max < orig_max or text_margin < min_margin:
                    vis_vec = orig_vis_vec
            view_similarities = (
                vis_vec.unsqueeze(0) @ self._view_prototypes.T
            ).squeeze(0)
            art_similarities = torch.full(
                (num_pokemon,), -1.0, dtype=torch.float32
            )
            has_view = torch.zeros((num_pokemon,), dtype=torch.bool)
            for class_index in range(num_pokemon):
                class_views = view_similarities[
                    self._view_class_indices == class_index
                ]
                if class_views.numel():
                    art_similarities[class_index] = (
                        0.55 * class_views.max()
                        + 0.45 * class_views.mean()
                    )
                    has_view[class_index] = True
            art_max = (
                float(art_similarities[has_view].max().item())
                if has_view.any()
                else 0.0
            )
            if int(has_view.sum().item()) >= 2:
                # Z-score only classes that actually have artwork so a
                # missing-artwork class can never poison art_z with the
                # -1.0 sentinel; it simply stays neutral at 0.0.
                valid_mean = art_similarities[has_view].mean()
                valid_std = art_similarities[has_view].std().clamp_min(1e-6)
                art_z = torch.zeros((num_pokemon,), dtype=torch.float32)
                art_z[has_view] = (
                    art_similarities[has_view] - valid_mean
                ) / valid_std
            else:
                art_z = torch.zeros((num_pokemon,), dtype=torch.float32)
            text_z = (text_similarities - text_similarities.mean()) / (
                text_similarities.std().clamp_min(1e-6)
            )
            if is_siglip:
                # Calibrated on 29 real-world photos with ViT-B-16-SigLIP2
                # (webli): all 15 real Pokémon + 3 phone stickers have
                # art_max >= 0.689 and text_margin >= -0.023, while 13/14
                # OOD shots stay at art_max <= 0.642 and text_margin <=
                # -0.051. The duck flock sits at art_max=0.694,
                # bg_prob=0.51, tm=0.000, so the marginal band leans on
                # the background probability.
                strong_visual_match = bool(
                    art_max >= 0.76
                    and float(art_z.max().item()) >= 3.0
                    and text_margin >= -0.025
                )
            else:
                # OpenAI CLIP ViT-B-16 (v7) geometry, kept unchanged.
                strong_visual_match = bool(
                    art_max >= 0.80
                    and float(art_z.max().item()) >= 3.0
                    and text_margin >= 0.015
                )
            fused_z = 0.60 * art_z + 0.40 * text_z
            for index in enrolled_indices:
                enrolled_floor = 0.85 if is_siglip else 0.72
                enrolled_scale = 18.0 if is_siglip else 14.0
                enrolled_bonus = (
                    torch.clamp(
                        enrolled_scores[index] - enrolled_floor, min=0.0
                    )
                    * enrolled_scale
                )
                fused_z[index] = fused_z[index] + enrolled_bonus
            if is_siglip:
                max_fused_z = float(fused_z.max().item())
                # OOD-safe rescue for stylized/non-Gen-1 Pokémon (Quagsire,
                # Clodsire, Eeveelutions ...) whose webcam art_max dips into
                # 0.56-0.674. All real/mascot OODs sit at text_margin
                # <= 0.005 or background_prob >= 0.45, so requiring a strong
                # text margin and a low background probability here never
                # weakens OOD rejection while rescuing genuine Pokémon.
                strong_fused_match = bool(
                    max_fused_z >= 3.6
                    and art_max >= 0.56
                    and text_margin >= 0.015
                    and background_prob <= 0.25
                )
                is_background = (
                    not strong_visual_match
                    and not strong_enrolled_match
                    and not strong_fused_match
                    and (
                        art_max < 0.675
                        or text_margin < -0.032
                        or (
                            art_max < 0.735
                            and background_prob >= 0.45
                            and text_margin <= 0.005
                        )
                    )
                )
            else:
                max_fused_z = float(fused_z.max().item())
                strong_fused_match = bool(
                    max_fused_z >= 3.8
                    and art_max >= 0.65
                    and text_margin >= 0.020
                )
                is_background = (
                    not strong_visual_match
                    and not strong_enrolled_match
                    and (
                        (
                            not strong_fused_match
                            and (
                                background_prob >= 0.22
                                or (
                                    predicted_index >= num_pokemon
                                    and background_prob >= 0.15
                                )
                            )
                        )
                        or (text_margin < 0.012 and art_max < 0.82)
                    )
                )
            raw_z = fused_z
        else:
            art_max = 0.0
            art_z = torch.zeros((num_pokemon,), dtype=torch.float32)
            is_background = (
                not strong_enrolled_match
                and (
                    background_prob >= 0.50
                    or (
                        predicted_index >= num_pokemon
                        and background_prob >= 0.35
                    )
                    or (text_margin < 0.005 and art_max < 0.68)
                )
            )
            combined_similarities = text_similarities.clone()
            for index in enrolled_indices:
                combined_similarities[index] = torch.maximum(
                    combined_similarities[index], enrolled_scores[index]
                )
            if num_pokemon >= 2:
                raw_z = (
                    combined_similarities - combined_similarities.mean()
                ) / combined_similarities.std().clamp_min(1e-6)
            elif num_pokemon == 1:
                raw_z = torch.tensor(
                    [3.0 if float(combined_similarities.max()) >= 0.45 else 0.0],
                    dtype=torch.float32,
                )
            else:
                raw_z = torch.empty((0,), dtype=torch.float32)
        return {
            "raw_z": raw_z,
            "fused_visual_branch": bool(fused_visual_branch),
            "combined_similarities": (
                combined_similarities
                if not fused_visual_branch
                else torch.empty((0,), dtype=torch.float32)
            ),
            "background_similarities": background_similarities,
            "num_pokemon": int(num_pokemon),
            "model_id": self.model_id,
            "model_name": self.model_name,
            "backend": self.backend,
            "format": self.model_format,
            "device": str(self.device),
            "supports_gradcam": False,
            "latency_ms": float(latency_ms),
            "is_background": bool(is_background),
            "background_prob": background_prob,
            "text_margin": float(text_margin),
            "art_max": float(art_max),
            "art_z": art_z,
            "strong_enrolled": bool(strong_enrolled_match),
            "logit_scale": float(logit_scale),
        }

    def _format_prediction(
        self, scores: dict[str, Any], *, topk: int
    ) -> dict[str, Any]:
        """Convert a scored-vector dict into the public prediction payload."""
        num_pokemon = int(scores["num_pokemon"])
        if scores["fused_visual_branch"]:
            z_temp = (
                2.5 + 0.26 * math.log(num_pokemon / 151.0)
                if num_pokemon > 151
                else 2.5
            )
            pokemon_probabilities = torch.softmax(
                z_temp * scores["raw_z"], dim=0
            )
            if scores["is_background"]:
                pokemon_probabilities = pokemon_probabilities * (
                    1.0 - float(scores["background_prob"])
                )
        else:
            ranking_logits = torch.cat(
                [
                    scores["combined_similarities"],
                    scores["background_similarities"],
                ]
            ) * float(scores["logit_scale"])
            pokemon_probabilities = torch.softmax(ranking_logits, dim=0)[
                :num_pokemon
            ]
        predictions: list[dict[str, Any]] = []
        if num_pokemon:
            effective_topk = min(topk, num_pokemon)
            values, indices = torch.topk(pokemon_probabilities, k=effective_topk)
            predictions = [
                {
                    "class_name": self.slugs[int(index)],
                    "probability": float(value),
                }
                for value, index in zip(values, indices, strict=True)
            ]
        return {
            "model_id": scores["model_id"],
            "model_name": scores["model_name"],
            "backend": scores["backend"],
            "format": scores["format"],
            "device": scores["device"],
            "supports_gradcam": False,
            "gradcam_image_b64": None,
            "latency_ms": float(scores["latency_ms"]),
            "is_background": bool(scores["is_background"]),
            "background_prob": float(scores["background_prob"]),
            "text_margin": float(scores["text_margin"]),
            "art_max": float(scores["art_max"]),
            "predictions": predictions,
        }

    def predict_pil(
        self,
        image_rgb: Image.Image,
        *,
        topk: int = 3,
        logit_scale: float = 100.0,
        use_tta: bool = True,
        matted_rgb: Image.Image | None = None,
    ) -> dict[str, Any]:
        """Predict Pokémon and background probabilities for one RGB image."""
        if topk < 1:
            raise ValueError("topk must be positive.")
        scores = self.score_pil(
            image_rgb,
            logit_scale=logit_scale,
            use_tta=use_tta,
            matted_rgb=matted_rgb,
        )
        return self._format_prediction(scores, topk=topk)

    def predict_pil_batch(
        self,
        images: list[Image.Image],
        *,
        topk: int = 3,
        logit_scale: float = 100.0,
        use_tta: bool = True,
        fast_mode: bool = False,
    ) -> list[dict[str, Any]]:
        """Predict a batch of RGB images with amortized single-pass encoding."""
        if topk < 1:
            raise ValueError("topk must be positive.")
        if logit_scale <= 0.0:
            raise ValueError("logit_scale must be positive.")
        if not images:
            return []
        if len(images) == 1:
            return [
                self.predict_pil(
                    images[0],
                    topk=topk,
                    logit_scale=logit_scale,
                    use_tta=use_tta,
                )
            ]
        weights = torch.tensor([0.45, 0.30, 0.25], dtype=torch.float32).unsqueeze(1)
        with self._lock:
            rgb_images = [image.convert("RGB") for image in images]
            if not use_tta:
                vecs = self._encode_image_batch(rgb_images)
                return [
                    self._format_prediction(
                        self._score_vectors(
                            vecs[index], vecs[index], logit_scale=logit_scale
                        ),
                        topk=topk,
                    )
                    for index in range(len(rgb_images))
                ]
            if len(rgb_images) <= 3:
                all_views: list[Image.Image] = []
                for rgb in rgb_images:
                    all_views.append(rgb)
                    all_views.append(rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
                    all_views.append(_center_crop_80(rgb))
                views = self._encode_image_batch(all_views)
                results: list[dict[str, Any]] = []
                for index in range(len(rgb_images)):
                    triplet = views[3 * index : 3 * index + 3]
                    fused = _normalize_rows((triplet * weights).sum(dim=0))[0]
                    results.append(
                        self._format_prediction(
                            self._score_vectors(
                                fused, fused, logit_scale=logit_scale
                            ),
                            topk=topk,
                        )
                    )
                return results
            # Two-stage batched TTA for large batches: encode all originals
            # once, then spend extra views only on borderline crops.
            orig_vecs = self._encode_image_batch(rgb_images)
            score_list = [
                self._score_vectors(
                    orig_vecs[index], orig_vecs[index], logit_scale=logit_scale
                )
                for index in range(len(rgb_images))
            ]
            results = [
                self._format_prediction(scores, topk=topk) for scores in score_list
            ]
            borderline: list[int] = []
            is_siglip = "siglip" in self.model_name.lower()
            for index, (scores, result) in enumerate(
                zip(score_list, results, strict=True)
            ):
                predictions = result["predictions"]
                top_prob = (
                    float(predictions[0]["probability"]) if predictions else 0.0
                )
                is_bg = bool(scores["is_background"])
                art_max = float(scores.get("art_max", 0.0))
                # Smart Stage-2 TTA early-exit: in the webcam fast path, accept
                # a slightly lower "clear hit" bar and a slightly looser
                # SigLIP dead-background rule so only genuinely borderline
                # crops pay for the extra flip/center-crop TTA views.
                if fast_mode:
                    high_confidence_pokemon = (not is_bg) and top_prob >= 0.60
                    clear_ood_background = is_bg and (
                        (
                            float(scores["background_prob"]) >= 0.85
                            and float(scores["text_margin"]) < -0.04
                        )
                        or (
                            is_siglip
                            and art_max < 0.62
                            and float(scores["background_prob"]) >= 0.40
                        )
                    )
                else:
                    # Preserve the exact legacy rule in the accuracy path.
                    high_confidence_pokemon = (not is_bg) and top_prob >= 0.80
                    clear_ood_background = (
                        is_bg
                        and float(scores["background_prob"]) >= 0.85
                        and float(scores["text_margin"]) < -0.04
                    )
                if not high_confidence_pokemon and not clear_ood_background:
                    borderline.append(index)
            if borderline:
                extra_views: list[Image.Image] = []
                for index in borderline:
                    rgb = rgb_images[index]
                    extra_views.append(rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
                    extra_views.append(_center_crop_80(rgb))
                extra_vecs = self._encode_image_batch(extra_views)
                for position, index in enumerate(borderline):
                    flip_vec = extra_vecs[2 * position]
                    center_vec = extra_vecs[2 * position + 1]
                    triplet = torch.stack(
                        [orig_vecs[index], flip_vec, center_vec]
                    )
                    fused = _normalize_rows((triplet * weights).sum(dim=0))[0]
                    results[index] = self._format_prediction(
                        self._score_vectors(
                            fused, fused, logit_scale=logit_scale
                        ),
                        topk=topk,
                    )
            return results

    def predict_bytes(
        self, image_bytes: bytes, *, topk: int = 3
    ) -> dict[str, Any]:
        """Decode bytes, predict, and add ModelService-compatible image fields."""
        try:
            with Image.open(io.BytesIO(image_bytes)) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError) as exc:
            raise ValueError("image_bytes does not contain a valid image.") from exc
        result = self.predict_pil(image, topk=topk)
        result["original_image_b64"] = _png_data_uri(image)
        result["gradcam_image_b64"] = None
        return result

    def enroll_image(
        self,
        image_bytes: bytes,
        pokemon_id: int,
        source: str = "webcam",
        *,
        matter: Any = None,
    ) -> dict[str, Any]:
        """Encode and store one real-world toy photo as an immediate prototype.

        When a matting backend (``matter``) is available and successfully
        processes the image, the enrollment fuses a clean matted stream into
        two L2-normalized prototypes while keeping the prototype count at
        exactly 2 per enrollment (100% compatible with the plain
        ``[rgb, flipped]`` enrollment).
        """
        try:
            with Image.open(io.BytesIO(image_bytes)) as image:
                rgb = ImageOps.exif_transpose(image).convert("RGB")
        except (OSError, ValueError) as exc:
            raise ValueError("image_bytes does not contain a valid image.") from exc
        if self.database.get_by_id(int(pokemon_id)) is None:
            raise ValueError(f"Unknown pokemon_id: {pokemon_id}")

        matted_rgb: Image.Image | None = None
        applied = False
        if matter is not None and hasattr(matter, "matte_crop"):
            try:
                matted_rgb, _cutout, _fg_ratio, applied = matter.matte_crop(rgb)
            except Exception:  # noqa: BLE001 - matting must never fail enrollment.
                matted_rgb = None
                applied = False

        with self._lock:
            flipped = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if applied and matted_rgb is not None:
                matted_flip = matted_rgb.transpose(
                    Image.Transpose.FLIP_LEFT_RIGHT
                )
                vectors = self._encode_image_batch(
                    [rgb, flipped, matted_rgb, matted_flip]
                )
                orig_vec, flip_vec, matted_vec, matted_flip_vec = (
                    vectors[0],
                    vectors[1],
                    vectors[2],
                    vectors[3],
                )
                fused = [
                    _normalize_rows(
                        (0.45 * orig_vec + 0.55 * matted_vec).unsqueeze(0)
                    )[0],
                    _normalize_rows(
                        (0.45 * flip_vec + 0.55 * matted_flip_vec).unsqueeze(0)
                    )[0],
                ]
            else:
                fused = list(self._encode_image_batch([rgb, flipped]))
            for vector, prototype_source in zip(
                fused, (source, f"{source}_flip"), strict=True
            ):
                self.database.add_prototype(
                    int(pokemon_id),
                    vector.tolist(),
                    self.model_tag,
                    source=prototype_source,
                )
                self._enrolled.setdefault(int(pokemon_id), []).append(
                    vector.clone()
                )
            prototype_count = self.database.count_prototypes_by_pokemon(
                self.model_tag
            ).get(int(pokemon_id), 0)
        return {
            "pokemon_id": int(pokemon_id),
            "prototype_count": int(prototype_count),
        }

    def enroll_folder(self, folder_path: str | Path) -> dict[str, Any]:
        """Enroll all images from ``<folder>/<slug>/*.(jpg|jpeg|png|webp)``."""
        root = Path(folder_path)
        extensions = {".jpg", ".jpeg", ".png", ".webp"}
        enrolled = 0
        classes = 0
        failures: list[dict[str, str]] = []
        if root.is_dir():
            for directory in sorted(path for path in root.iterdir() if path.is_dir()):
                entry = self.database.get_by_slug(directory.name)
                if entry is None:
                    failures.append(
                        {"path": str(directory), "error": "Unknown Pokémon slug"}
                    )
                    continue
                class_enrolled = 0
                for image_path in sorted(directory.iterdir()):
                    if not image_path.is_file() or image_path.suffix.lower() not in extensions:
                        continue
                    try:
                        self.enroll_image(
                            image_path.read_bytes(),
                            int(entry["id"]),
                            source="folder",
                        )
                        enrolled += 1
                        class_enrolled += 1
                    except Exception as exc:
                        failures.append({"path": str(image_path), "error": str(exc)})
                if class_enrolled:
                    classes += 1
        return {"enrolled": enrolled, "classes": classes, "failed": failures}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build and enroll OpenCLIP toy prototypes.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    cache_parser = subparsers.add_parser("build-cache")
    cache_parser.add_argument("--db", default="data/pokedex.db")
    cache_parser.add_argument("--cache", default="data/clip_pokedex_prototypes.pt")
    cache_parser.add_argument(
        "--device", choices=("auto", "mps", "cuda", "cpu"), default="auto"
    )
    enroll_parser = subparsers.add_parser("enroll-folder")
    enroll_parser.add_argument("--db", default="data/pokedex.db")
    enroll_parser.add_argument("--folder", default="data/real_toys")
    enroll_parser.add_argument(
        "--device", choices=("auto", "mps", "cuda", "cpu"), default="auto"
    )
    return parser


def main() -> None:
    """Run cache building or folder enrollment from the CLI."""
    args = _build_parser().parse_args()
    if args.command == "build-cache":
        engine = CLIPPokedexClassifier(
            args.db,
            args.cache,
            device=args.device,
            force_rebuild=True,
        )
        result = engine.cache_info
    else:
        engine = CLIPPokedexClassifier(args.db, device=args.device)
        result = engine.enroll_folder(args.folder)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
