"""Offline AI Pokédex web application and REST server."""

from __future__ import annotations

import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib import parse

from PIL import Image

from .clip_engine import CLIPPokedexClassifier
from .detector import SubjectDetector, detect_and_classify
from .matting import DEFAULT_MATTING_MODEL_PATH, RMBGSubjectMatter
from .pokedex_db import PokedexDB
from .webapp import ModelNotFoundError, ModelService


def _public_pokemon(entry: dict[str, Any]) -> dict[str, Any]:
    """Add a safe artwork URL and remove local filesystem paths from a record."""
    public = dict(entry)
    artwork_path = public.pop("artwork_path", None)
    slug = str(public["slug"])
    public["artwork_url"] = (
        f"/api/artwork/{parse.quote(slug, safe='')}"
        if artwork_path and Path(str(artwork_path)).is_file()
        else None
    )
    return public


def _sorted_models(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prioritize Pokémon-named artifacts, then INT8 and best checkpoints."""
    def priority(model: dict[str, Any]) -> tuple[int, int, str]:
        haystack = f"{model.get('id', '')} {model.get('path', '')}".lower()
        is_pokemon = 0 if "pokemon" in haystack else 1
        path_name = Path(str(model.get("path", ""))).name.lower()
        if str(model.get("format", "")).lower() == "onnx_int8":
            preference = 0
        elif path_name == "best.pt":
            preference = 1
        else:
            preference = 2
        return (is_pokemon, preference, str(model.get("id", "")))

    return sorted(models, key=priority)


class _PokedexHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server sharing the model service and SQLite repository."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address: tuple[str, int],
        service: ModelService,
        database: PokedexDB,
        detector: SubjectDetector,
        clip_classifier: Any | None,
        matter: Any | None = None,
    ) -> None:
        self.service = service
        self.database = database
        self.detector = detector
        self.clip_classifier = clip_classifier
        self.matter = matter
        super().__init__(address, _PokedexRequestHandler)


class _PokedexRequestHandler(BaseHTTPRequestHandler):
    """Serve the offline Pokédex UI and REST API."""

    server: _PokedexHTTPServer
    max_body_bytes = 16 * 1024 * 1024

    def log_message(self, format: str, *args: Any) -> None:
        """Keep normal web requests out of the CLI console."""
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

    def _read_json(self) -> dict[str, Any]:
        content_length = int(self.headers.get("Content-Length", ""))
        if content_length <= 0:
            raise ValueError("Request body is required.")
        if content_length > self.max_body_bytes:
            raise OverflowError("Request body is too large.")
        payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("JSON body must be an object.")
        return payload

    def do_GET(self) -> None:
        """Serve the UI page, model registry, Pokédex data, and artwork."""
        try:
            self._handle_get()
        except (BrokenPipeError, ConnectionResetError):
            # Client disconnected mid-response; never try to write a
            # 500 JSON payload to a closed socket.
            return

    def _handle_get(self) -> None:
        path = parse.urlsplit(self.path).path
        if path == "/api/health":
            classifier = self.server.clip_classifier
            self._send_json(
                200,
                {
                    "status": "ok",
                    "clip_enabled": classifier is not None,
                    "clip_model": (
                        getattr(classifier, "model_name", None)
                        if classifier is not None
                        else None
                    ),
                    "matting_enabled": getattr(self.server, "matter", None)
                    is not None,
                    "pokemon_total": self.server.database.get_progress()["total"],
                    "prototypes_count": (
                        len(classifier.list_enrolled_prototypes())
                        if classifier is not None
                        and hasattr(classifier, "list_enrolled_prototypes")
                        else 0
                    ),
                },
            )
            return
        if path == "/api/prototypes":
            classifier = self.server.clip_classifier
            if classifier is None:
                self._send_json(
                    200, {"prototypes": [], "counts": {}}
                )
                return
            prototypes = (
                classifier.list_enrolled_prototypes()
                if hasattr(classifier, "list_enrolled_prototypes")
                else []
            )
            counts: dict[str, int] = {}
            for prototype in prototypes:
                key = str(prototype.get("pokemon_id"))
                counts[key] = counts.get(key, 0) + 1
            self._send_json(200, {"prototypes": prototypes, "counts": counts})
            return
        if path == "/":
            page = _UI_TEMPLATE_PATH.read_text(encoding="utf-8").encode("utf-8")
            self._send(200, page, "text/html; charset=utf-8")
            return
        if path == "/api/models":
            models = _sorted_models(self.server.service.list_models())
            preferred: list[dict[str, Any]] = []
            total_classes = self.server.database.get_progress()["total"]
            if self.server.clip_classifier is not None:
                classifier = self.server.clip_classifier
                clip_backbone = str(
                    getattr(classifier, "clip_model_name", "ViT-B-16")
                )
                clip_pretrained = str(getattr(classifier, "pretrained", "openai"))
                clip_model_name = str(
                    getattr(
                        classifier,
                        "model_name",
                        f"CLIP {clip_backbone} (Real Toy)",
                    )
                )
                if "siglip" in clip_backbone.lower():
                    clip_label = "SigLIP-2 ViT-B-16 · 推荐实拍公仔 & 图片"
                else:
                    clip_label = "CLIP ViT-B-16 · 推荐实拍公仔 & 图片"
                preferred.append(
                    {
                        "id": "clip_real_toy",
                        "label": clip_label,
                        "path": f"open_clip:{clip_backbone}/{clip_pretrained}",
                        "model_name": clip_model_name,
                        "backend": "open_clip",
                        "format": "clip_vit_b16",
                        "supports_gradcam": False,
                        "val_acc": None,
                        "num_classes": total_classes,
                    },
                )
            self._send_json(200, {"models": [*preferred, *models]})
            return
        if path == "/api/pokedex":
            self._send_json(
                200,
                {
                    "progress": self.server.database.get_progress(),
                    "pokemon": [
                        _public_pokemon(entry)
                        for entry in self.server.database.list_all()
                    ],
                },
            )
            return
        if path == "/api/sightings":
            self._send_json(
                200,
                {
                    "sightings": self.server.database.list_sightings(limit=50),
                    "progress": self.server.database.get_progress(),
                },
            )
            return
        artwork_prefix = "/api/artwork/"
        if path.startswith(artwork_prefix):
            slug = parse.unquote(path[len(artwork_prefix) :]).strip()
            entry = self.server.database.get_by_slug(slug) if slug else None
            artwork = entry.get("artwork_path") if entry else None
            if not artwork or not Path(str(artwork)).is_file():
                self._send_json(404, {"error": "Artwork not found"})
                return
            try:
                body = Path(str(artwork)).read_bytes()
            except OSError:
                self._send_json(404, {"error": "Artwork not found"})
                return
            self._send(200, body, "image/png")
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        """Enrich model predictions and record Pokédex sightings."""
        try:
            self._handle_post()
        except (BrokenPipeError, ConnectionResetError):
            # Client disconnected mid-response; never try to write a
            # 500 JSON payload to a closed socket.
            return

    def _handle_post(self) -> None:
        path = parse.urlsplit(self.path).path
        if path not in {
            "/api/predict",
            "/api/detect_predict",
            "/api/sightings",
            "/api/enroll_toy",
        }:
            self._send_json(404, {"error": "Not found"})
            return
        try:
            payload = self._read_json()
            if path == "/api/predict":
                response = self._predict(payload)
            elif path == "/api/detect_predict":
                response = self._detect_predict(payload)
            elif path == "/api/enroll_toy":
                response = self._enroll_toy(payload)
            else:
                response = self._record_sighting(payload)
            self._send_json(200, response)
        except ModelNotFoundError as exc:
            self._send_json(404, {"error": str(exc.args[0] if exc.args else exc)})
        except OverflowError as exc:
            self._send_json(413, {"error": str(exc)})
        except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            self._send_json(400, {"error": str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            # Client vanished while we were replying; never try to write a
            # 500 JSON payload to the now-closed socket.
            return
        except Exception as exc:
            self._send_json(500, {"error": f"Request failed: {exc}"})

    def do_DELETE(self) -> None:
        """Delete one or many enrolled prototypes via the management API."""
        try:
            self._handle_delete()
        except (BrokenPipeError, ConnectionResetError):
            # Client disconnected mid-response; never try to write a
            # 500 JSON payload to a closed socket.
            return

    def _handle_delete(self) -> None:
        split = parse.urlsplit(self.path)
        path = split.path
        prototypes_prefix = "/api/prototypes"
        if path != prototypes_prefix and not path.startswith(
            prototypes_prefix + "/"
        ):
            self._send_json(404, {"error": "Not found"})
            return
        classifier = self.server.clip_classifier
        if classifier is None or not hasattr(classifier, "delete_prototype"):
            self._send_json(400, {"error": "Prototype management is unavailable."})
            return
        if path == prototypes_prefix:
            query = parse.parse_qs(split.query)
            pokemon_id: int | None = None
            if "pokemon_id" in query:
                raw = query["pokemon_id"][0].strip()
                try:
                    pokemon_id = int(raw)
                except (TypeError, ValueError):
                    self._send_json(
                        400, {"error": "pokemon_id must be an integer."}
                    )
                    return
            try:
                count = classifier.clear_prototypes(pokemon_id=pokemon_id)
            except Exception as exc:  # noqa: BLE001
                self._send_json(500, {"error": f"Request failed: {exc}"})
                return
            self._send_json(
                200,
                {
                    "deleted_count": int(count),
                    "prototypes": classifier.list_enrolled_prototypes(),
                },
            )
            return
        raw_id = path[len(prototypes_prefix) + 1 :].strip()
        try:
            proto_id = int(raw_id)
        except (TypeError, ValueError):
            self._send_json(400, {"error": "Prototype id must be an integer."})
            return
        try:
            deleted = classifier.delete_prototype(proto_id)
        except Exception as exc:  # noqa: BLE001
            self._send_json(500, {"error": f"Request failed: {exc}"})
            return
        if not deleted:
            self._send_json(404, {"error": "Prototype not found"})
            return
        self._send_json(
            200,
            {
                "deleted": True,
                "id": proto_id,
                "prototypes": classifier.list_enrolled_prototypes(),
            },
        )

    def _predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run one model and attach matching Pokédex entries."""
        image_value = payload.get("image_b64")
        if not isinstance(image_value, str) or not image_value:
            raise ValueError("image_b64 must be a non-empty string.")
        if image_value.startswith("data:"):
            header, separator, encoded = image_value.partition(",")
            if not separator or ";base64" not in header:
                raise ValueError("image_b64 must contain base64 image data.")
        else:
            encoded = image_value
        try:
            image_bytes = base64.b64decode("".join(encoded.split()), validate=True)
        except ValueError as exc:
            raise ValueError("image_b64 is not valid base64.") from exc
        topk = payload.get("topk", 3)
        include_gradcam = payload.get("include_gradcam", True)
        model_id = payload.get("model_id")
        if isinstance(topk, bool) or not isinstance(topk, int):
            raise ValueError("topk must be an integer.")
        if not isinstance(include_gradcam, bool):
            raise ValueError("include_gradcam must be a boolean.")
        if model_id is not None and not isinstance(model_id, str):
            raise ValueError("model_id must be a string or null.")
        if model_id == "clip_real_toy" and self.server.clip_classifier is not None:
            result = self.server.clip_classifier.predict_bytes(
                image_bytes, topk=topk
            )
        else:
            result = self.server.service.predict_with_gradcam(
                image_bytes,
                model_id=model_id or None,
                topk=topk,
                include_gradcam=include_gradcam,
            )
        for prediction in result["predictions"]:
            entry = self.server.database.get_by_slug(str(prediction["class_name"]))
            prediction["pokemon"] = None if entry is None else _public_pokemon(entry)
        top_entry = result["predictions"][0].get("pokemon") if result["predictions"] else None
        result["top_pokemon"] = top_entry
        return result

    def _detect_predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Detect multiple subjects, classify crops, and apply Pokédex rejection."""
        image_value = payload.get("image_b64")
        if not isinstance(image_value, str) or not image_value:
            raise ValueError("image_b64 must be a non-empty string.")
        if image_value.startswith("data:"):
            header, separator, encoded = image_value.partition(",")
            if not separator or ";base64" not in header:
                raise ValueError("image_b64 must contain base64 image data.")
        else:
            encoded = image_value
        try:
            image_bytes = base64.b64decode("".join(encoded.split()), validate=True)
        except ValueError as exc:
            raise ValueError("image_b64 is not valid base64.") from exc
        detect_mode = payload.get("detect_mode", "auto")
        if detect_mode not in {"auto", "saliency", "center_box", "full_frame"}:
            raise ValueError("Unsupported detect_mode.")
        min_confidence = payload.get("min_confidence", 0.45)
        if isinstance(min_confidence, bool) or not isinstance(
            min_confidence, (int, float)
        ):
            raise ValueError("min_confidence must be a number.")
        max_subjects = payload.get("max_subjects", 12)
        topk = payload.get("topk", 3)
        include_gradcam = payload.get("include_gradcam", False)
        include_full_frame = payload.get("include_full_frame", False)
        include_annotated = payload.get("include_annotated", True)
        fast_mode = payload.get("fast_mode", False)
        model_id = payload.get("model_id")
        if isinstance(max_subjects, bool) or not isinstance(max_subjects, int):
            raise ValueError("max_subjects must be an integer.")
        if isinstance(topk, bool) or not isinstance(topk, int):
            raise ValueError("topk must be an integer.")
        if not isinstance(include_gradcam, bool):
            raise ValueError("include_gradcam must be a boolean.")
        if not isinstance(include_full_frame, bool):
            raise ValueError("include_full_frame must be a boolean.")
        if not isinstance(include_annotated, bool):
            raise ValueError("include_annotated must be a boolean.")
        if not isinstance(fast_mode, bool):
            raise ValueError("fast_mode must be a boolean.")
        if model_id is not None and not isinstance(model_id, str):
            raise ValueError("model_id must be a string or null.")
        result = detect_and_classify(
            image_bytes,
            self.server.service,
            self.server.database,
            detector=self.server.detector,
            clip_classifier=self.server.clip_classifier,
            model_id=model_id or None,
            detect_mode=detect_mode,
            min_confidence=float(min_confidence),
            max_subjects=max_subjects,
            topk=topk,
            include_gradcam=include_gradcam,
            include_full_frame=include_full_frame,
            include_annotated=include_annotated,
            matter=getattr(self.server, "matter", None),
            fast_mode=fast_mode,
        )
        self._log_scan(detect_mode, result)
        return result

    @staticmethod
    def _log_scan(detect_mode: str, result: dict[str, Any]) -> None:
        """Emit a concise one-line scan diagnostic for live webcam debugging."""
        subjects = result.get("subjects") or []
        top_subject = result.get("top_subject")
        top_subject = top_subject if isinstance(top_subject, dict) else {}
        top_pokemon = top_subject.get("top_pokemon")
        if isinstance(top_pokemon, dict) and top_pokemon.get("slug"):
            top_label = str(top_pokemon["slug"])
        else:
            top_label = str(top_subject.get("best_guess_name") or "none")
        top_conf = float(top_subject.get("confidence") or 0.0) * 100.0
        reject_reason = top_subject.get("reject_reason") or "none"
        matted_count = sum(1 for s in subjects if s.get("matted_used"))
        latency_ms = float(result.get("latency_ms") or 0.0)
        print(
            f"[scan] mode={detect_mode} "
            f"subjects={int(result.get('num_subjects') or 0)} "
            f"recognized={int(result.get('num_recognized') or 0)} "
            f"top={top_label}({top_conf:.1f}%) "
            f"rej={reject_reason} mat={matted_count} "
            f"{latency_ms:.1f}ms",
            flush=True,
        )

    def _enroll_toy(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Store one real toy crop as a CLIP prototype for a chosen Pokémon."""
        if self.server.clip_classifier is None:
            raise ValueError("Prototype enrollment is unavailable.")
        image_value = payload.get("image_b64")
        if not isinstance(image_value, str) or not image_value:
            raise ValueError("image_b64 must be a non-empty string.")
        if image_value.startswith("data:"):
            header, separator, encoded = image_value.partition(",")
            if not separator or ";base64" not in header:
                raise ValueError("image_b64 must contain base64 image data.")
        else:
            encoded = image_value
        try:
            image_bytes = base64.b64decode("".join(encoded.split()), validate=True)
        except ValueError as exc:
            raise ValueError("image_b64 is not valid base64.") from exc
        pokemon_id = payload.get("pokemon_id")
        if isinstance(pokemon_id, bool) or not isinstance(pokemon_id, int):
            raise ValueError("pokemon_id must be an integer.")
        source = payload.get("source")
        if source not in {"webcam", "upload"}:
            raise ValueError("source must be 'webcam' or 'upload'.")
        result = self.server.clip_classifier.enroll_image(
            image_bytes,
            pokemon_id=pokemon_id,
            source=source,
            matter=getattr(self.server, "matter", None),
        )
        return {
            "pokemon_id": pokemon_id,
            "prototype_count": int(result["prototype_count"]),
            "message": "Enrolled real toy prototype",
        }

    def _record_sighting(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate and store one confirmed Pokédex encounter."""
        pokemon_id = payload.get("pokemon_id")
        confidence = payload.get("confidence")
        source = payload.get("source", "webcam")
        model_name = payload.get("model_name", "")
        if isinstance(pokemon_id, bool) or not isinstance(pokemon_id, int):
            raise ValueError("pokemon_id must be an integer.")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError("confidence must be a number.")
        if source not in {"webcam", "upload"}:
            raise ValueError("source must be 'webcam' or 'upload'.")
        if not isinstance(model_name, str):
            raise ValueError("model_name must be a string.")
        if self.server.database.get_by_id(pokemon_id) is None:
            raise ModelNotFoundError("Pokémon not found")
        sighting = self.server.database.record_sighting(
            pokemon_id,
            float(confidence),
            source=source,
            model_name=model_name,
        )
        return {
            "sighting": sighting,
            "progress": self.server.database.get_progress(),
        }


_UI_TEMPLATE_PATH = Path(__file__).with_name("pokedex_ui.html")
_HTML_PAGE = _UI_TEMPLATE_PATH.read_text(encoding="utf-8")


def create_pokedex_server(
    host: str = "127.0.0.1",
    port: int = 8001,
    db_path: str | Path = "data/pokedex.db",
    outputs_dir: str | Path = "outputs",
    default_checkpoint: str | Path | None = None,
    device: str = "auto",
    detector_pretrained: bool = True,
    enable_clip: bool = True,
    clip_cache_path: str | Path = "data/clip_pokedex_prototypes.pt",
    clip_classifier: Any | None = None,
    enable_matting: bool = True,
    matting_model_path: str | Path = DEFAULT_MATTING_MODEL_PATH,
    matter: Any | None = None,
) -> _PokedexHTTPServer:
    """Create the configured threaded Pokédex server without starting it."""
    service = ModelService(
        outputs_dir=outputs_dir,
        default_checkpoint=default_checkpoint,
        device=device,
    )
    database = PokedexDB(db_path)
    detector = SubjectDetector(pretrained=detector_pretrained)
    if clip_classifier is not None:
        resolved_clip = clip_classifier
    elif enable_clip:
        resolved_clip = CLIPPokedexClassifier(
            db_path=db_path,
            cache_path=clip_cache_path,
            device=device,
        )
    else:
        resolved_clip = None
    if matter is not None:
        resolved_matter = matter
    elif enable_matting and Path(matting_model_path).is_file():
        resolved_matter = RMBGSubjectMatter(matting_model_path)
    else:
        resolved_matter = None
    return _PokedexHTTPServer(
        (host, port),
        service,
        database,
        detector,
        resolved_clip,
        resolved_matter,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the offline AI Pokédex.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--db", default="data/pokedex.db")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--checkpoint")
    parser.add_argument(
        "--no-clip",
        dest="enable_clip",
        action="store_false",
        default=True,
        help="Disable the recommended CLIP real-toy backend.",
    )
    parser.add_argument(
        "--clip-cache", default="data/clip_pokedex_prototypes.pt"
    )
    parser.add_argument(
        "--no-matting",
        dest="enable_matting",
        action="store_false",
        default=True,
        help="Disable RMBG-1.4 foreground matting.",
    )
    parser.add_argument(
        "--matting-model",
        dest="matting_model",
        default=str(DEFAULT_MATTING_MODEL_PATH),
        help="Path to the RMBG-1.4 ONNX model.",
    )
    parser.add_argument(
        "--device", choices=("auto", "mps", "cuda", "cpu"), default="auto"
    )
    return parser.parse_args()


def main() -> None:
    """Launch the AI Pokédex until interrupted."""
    args = _parse_args()
    server = create_pokedex_server(
        host=args.host,
        port=args.port,
        db_path=args.db,
        outputs_dir=args.outputs_dir,
        default_checkpoint=args.checkpoint,
        device=args.device,
        enable_clip=args.enable_clip,
        clip_cache_path=args.clip_cache,
        enable_matting=args.enable_matting,
        matting_model_path=args.matting_model,
    )
    try:
        dummy = Image.new("RGB", (64, 64), (128, 128, 128))
        server.detector.detect(dummy, mode="auto")
        if server.clip_classifier is not None:
            server.clip_classifier.predict_pil(dummy, topk=1)
        if server.matter is not None:
            server.matter.predict_alpha(dummy)
        print("Models warmed up and ready.", flush=True)
    except Exception as exc:  # pragma: no cover - startup must never fail
        print(f"Model warmup skipped: {exc}", flush=True)
    host, port = server.server_address[:2]
    print(f"AI Pokédex: http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
