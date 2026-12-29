"""Offline integration test for the AI Pokédex REST server and UI."""

from __future__ import annotations

import base64
import io
import json
import socket
import sys
import threading
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image, ImageDraw

from src import pokedex_app, train
from src.clip_engine import CLIPPokedexClassifier
from src.detector import SubjectDetector
from src.pokedex_app import _PokedexHTTPServer, _PokedexRequestHandler
from src.pokedex_db import PokedexDB, generate_pokedex_imagefolder
from src.webapp import ModelService


_LOOPBACK_OPENER = build_opener(ProxyHandler({}))


def _write_artwork(path: Path, color: tuple[int, int, int]) -> None:
    """Create one deterministic RGBA Pokémon-style artwork image."""
    image = Image.new("RGBA", (160, 160), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((20, 18, 140, 142), fill=(*color, 255))
    draw.ellipse((47, 43, 69, 65), fill=(255, 255, 255, 255))
    draw.ellipse((91, 43, 113, 65), fill=(255, 255, 255, 255))
    draw.arc((45, 68, 115, 124), 10, 170, fill=(25, 25, 25, 255), width=7)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


class _OfflineCLIPEncoder:
    """Small deterministic encoder for API tests without model downloads."""

    def encode_text(self, prompts: list[str]) -> Any:
        import torch

        rows = []
        for prompt in prompts:
            lower = prompt.lower()
            vector = [0.0, 0.0, 0.0, 1.0]
            if "pikachu" in lower:
                vector = [1.0, 0.0, 0.0, 0.0]
            elif "bulbasaur" in lower:
                vector = [0.0, 1.0, 0.0, 0.0]
            elif "charmander" in lower:
                vector = [0.0, 0.0, 1.0, 0.0]
            rows.append(vector)
        return torch.tensor(rows, dtype=torch.float32)

    def encode_image(self, image: Image.Image) -> Any:
        import torch

        rgb = image.convert("RGB")
        red, green, blue = rgb.getpixel((rgb.width // 2, rgb.height // 2))
        if red > green and red > blue:
            vector = [1.0, 0.0, 0.0, 0.0]
        elif green > red and green > blue:
            vector = [0.0, 1.0, 0.0, 0.0]
        elif blue > red and blue > green:
            vector = [0.0, 0.0, 1.0, 0.0]
        else:
            vector = [0.0, 0.0, 0.0, 1.0]
        return torch.tensor(vector, dtype=torch.float32)


def _socketpair_request(
    server: Any, method: str, path: str, payload: dict[str, Any] | None = None
) -> tuple[int, dict[str, str], bytes]:
    """Drive the real handler over a socket pair when bind is sandboxed."""
    body = b"" if payload is None else json.dumps(payload).encode("utf-8")
    headers = [f"{method} {path} HTTP/1.1", "Host: localhost", "Connection: close"]
    if payload is not None:
        headers.extend(
            ["Content-Type: application/json", f"Content-Length: {len(body)}"]
        )
    wire_request = ("\r\n".join(headers) + "\r\n\r\n").encode("ascii") + body
    client_socket, server_socket = socket.socketpair()

    def serve_one() -> None:
        try:
            server.finish_request(server_socket, ("local", 0))
        finally:
            server.shutdown_request(server_socket)

    worker = threading.Thread(target=serve_one, daemon=True)
    worker.start()
    try:
        client_socket.sendall(wire_request)
        chunks = []
        while True:
            chunk = client_socket.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
        worker.join(timeout=5)
        assert not worker.is_alive()
    finally:
        client_socket.close()
    head, response_body = b"".join(chunks).split(b"\r\n\r\n", 1)
    lines = head.decode("iso-8859-1").splitlines()
    status = int(lines[0].split()[1])
    response_headers = {
        key.strip().lower(): value.strip()
        for line in lines[1:]
        for key, value in [line.split(":", 1)]
    }
    return status, response_headers, response_body


class _PokedexHarness:
    """Run the real server, or its handler over socket pairs in restricted CI."""

    def __init__(
        self,
        db_path: Path,
        outputs_dir: Path,
        *,
        enable_clip: bool = False,
        clip_classifier: Any | None = None,
    ) -> None:
        self.real_socket_server = True
        self.base_url: str | None = None
        self.thread: threading.Thread | None = None
        try:
            self.server = pokedex_app.create_pokedex_server(
                host="127.0.0.1",
                port=0,
                db_path=db_path,
                outputs_dir=outputs_dir,
                default_checkpoint=None,
                device="cpu",
                detector_pretrained=False,
                enable_clip=enable_clip,
                clip_classifier=clip_classifier,
                enable_matting=False,
            )
        except PermissionError:
            self.real_socket_server = False
            server = object.__new__(_PokedexHTTPServer)
            server.service = ModelService(outputs_dir=outputs_dir, device="cpu")
            server.database = PokedexDB(db_path)
            server.detector = SubjectDetector(pretrained=False, device="cpu")
            server.clip_classifier = clip_classifier
            server.RequestHandlerClass = _PokedexRequestHandler
            server.daemon_threads = True
            self.server = server
        if self.real_socket_server:
            self.thread = threading.Thread(
                target=self.server.serve_forever,
                kwargs={"poll_interval": 0.05},
                daemon=True,
            )
            self.thread.start()
            host, port = self.server.server_address[:2]
            self.base_url = f"http://{host}:{port}"

    def __enter__(self) -> _PokedexHarness:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        del exc_type, exc_value, traceback
        if self.real_socket_server:
            self.server.shutdown()
            self.server.server_close()
        if self.thread is not None:
            self.thread.join(timeout=5)
            assert not self.thread.is_alive()

    def request(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> tuple[int, dict[str, str], bytes]:
        """Send one GET or JSON POST request and read the raw response."""
        if self.base_url is not None:
            data = None if payload is None else json.dumps(payload).encode("utf-8")
            request = Request(
                f"{self.base_url}{path}",
                data=data,
                headers={"Content-Type": "application/json"} if data else {},
                method=method,
            )
            try:
                with _LOOPBACK_OPENER.open(request, timeout=20) as response:
                    return (
                        response.status,
                        {key.lower(): value for key, value in response.headers.items()},
                        response.read(),
                    )
            except HTTPError as error:
                return (
                    error.code,
                    {key.lower(): value for key, value in error.headers.items()},
                    error.read(),
                )
        return _socketpair_request(self.server, method, path, payload)

    def json(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> tuple[int, dict[str, Any]]:
        """Send one request and decode its JSON body."""
        status, _headers, body = self.request(method, path, payload)
        return status, json.loads(body.decode("utf-8"))


def test_pokedex_webapp_routes_enrichment_and_capture(tmp_path: Path) -> None:
    db_path = tmp_path / "pokedex.db"
    database = PokedexDB(db_path)
    assets_dir = tmp_path / "assets"
    entries = (
        (1, "001_bulbasaur", "妙蛙种子", "Bulbasaur", (67, 173, 112), ["grass", "poison"]),
        (4, "004_charmander", "小火龙", "Charmander", (232, 112, 61), ["fire"]),
        (7, "007_squirtle", "杰尼龟", "Squirtle", (64, 142, 218), ["water"]),
    )
    for pokemon_id, slug, name_zh, name_en, color, types in entries:
        artwork_path = assets_dir / slug / "official_artwork.png"
        _write_artwork(artwork_path, color)
        database.upsert_pokemon(
            {
                "id": pokemon_id,
                "slug": slug,
                "name_zh": name_zh,
                "name_en": name_en,
                "types": types,
                "height_m": 0.7,
                "weight_kg": 6.9,
                "hp": 45,
                "attack": 49,
                "defense": 49,
                "sp_atk": 65,
                "sp_def": 65,
                "speed": 45,
                "flavor_text_zh": f"{name_zh}的图鉴描述。",
                "artwork_path": str(artwork_path),
            }
        )

    dataset_dir = tmp_path / "pokemon_gen1"
    generate_pokedex_imagefolder(
        db_path,
        dataset_dir,
        image_size=64,
        train_per_class=2,
        val_per_class=1,
        test_per_class=1,
        seed=31,
    )
    outputs_dir = tmp_path / "outputs"
    run_dir = outputs_dir / "pokemon_gen1"
    config = {
        "seed": 31,
        "device": "cpu",
        "output_dir": str(run_dir),
        "model": {
            "name": "mobilenet_v3_small",
            "pretrained": False,
            "dropout": 0.2,
        },
        "dataset": {
            "type": "imagefolder",
            "data_dir": str(dataset_dir),
            "image_size": 64,
            "batch_size": 2,
            "num_workers": 0,
            "augmentation": "none",
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
        },
        "training": {
            "epochs": 1,
            "lr": 0.001,
            "weight_decay": 0.0001,
            "label_smoothing": 0.0,
            "mixup_alpha": 0.0,
            "early_stopping_patience": 4,
        },
    }
    train.run_training(config, max_train_batches=1)

    with _PokedexHarness(db_path, outputs_dir) as harness:
        status, _headers, body = harness.request("GET", "/")
        html = body.decode("utf-8")
        assert status == 200
        assert "AI 宝可梦实景图鉴 · AI Pokédex" in html
        assert "/api/pokedex" in html
        assert "getUserMedia" in html and "/api/sightings" in html
        assert "/api/detect_predict" in html and "id=\"box-overlay\"" in html
        assert "智能防抖节流 / Smart Sampling" in html
        assert "立即扫描 / Scan Now" in html
        assert "全部收录本帧 / Capture All" in html
        assert "computeFrameDiff" in html
        assert "motionScore > 14.0" in html
        assert "sceneDelta < 9.0" in html
        assert "performance.now() - lastAnalyzedAt < 5000" in html
        assert "960 / Math.max" in html
        assert "toDataURL('image/jpeg', 0.88)" in html
        assert "include_full_frame: activeInput === 'upload'" in html
        assert 'min="0.15" max="0.90" step="0.05" value="0.45"' in html
        assert 'id="min-confidence-value">45%' in html
        assert "include_annotated: activeInput === 'upload'" in html
        assert "SigLIP-2 ViT-B-16" in html
        assert "autoCaptureStreak" in html
        assert "mirror-camera" in html
        assert "voice-readout" in html
        assert "/api/prototypes" in html
        assert "fast_mode: activeInput === 'camera'" in html
        assert "trackedOverlays" in html
        assert "drawCornerBrackets" in html
        assert "POKÉDEX · GEN 1–9" in html
        assert "gen-filter-row" in html
        assert "G9 帕底亚" in html
        assert "teach-pokemon-search" in html
        assert "selectDisplaySubjects" in html
        assert "insetOverlappingBoxes" in html
        assert "resolveLabelPosition" in html

        status, pokedex_payload = harness.json("GET", "/api/pokedex")
        assert status == 200
        assert len(pokedex_payload["pokemon"]) == 3
        assert pokedex_payload["progress"] == {"discovered": 0, "total": 3}
        assert pokedex_payload["pokemon"][0]["artwork_url"] == (
            "/api/artwork/001_bulbasaur"
        )

        status, headers, artwork = harness.request(
            "GET", "/api/artwork/001_bulbasaur"
        )
        assert status == 200
        assert headers["content-type"] == "image/png"
        assert artwork.startswith(b"\x89PNG")

        status, models_payload = harness.json("GET", "/api/models")
        assert status == 200 and len(models_payload["models"]) == 1
        model = models_payload["models"][0]
        assert "pokemon" in model["path"].lower()

        image_path = dataset_dir / "test" / "001_bulbasaur" / "0000.png"
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        status, prediction = harness.json(
            "POST",
            "/api/predict",
            {
                "image_b64": f"data:image/png;base64,{encoded}",
                "model_id": model["id"],
                "topk": 3,
                "include_gradcam": False,
            },
        )
        assert status == 200
        top_pokemon = prediction["top_pokemon"]
        assert top_pokemon is not None
        assert top_pokemon["name_zh"]
        assert top_pokemon["flavor_text_zh"]
        assert top_pokemon["artwork_url"].startswith("/api/artwork/")

        status, capture = harness.json(
            "POST",
            "/api/sightings",
            {
                "pokemon_id": top_pokemon["id"],
                "confidence": float(prediction["predictions"][0]["probability"]),
                "source": "upload",
                "model_name": prediction["model_name"],
            },
        )
        assert status == 200
        assert capture["progress"] == {"discovered": 1, "total": 3}
        assert capture["sighting"]["pokemon_id"] == top_pokemon["id"]

        status, sightings_payload = harness.json("GET", "/api/sightings")
        assert status == 200
        assert len(sightings_payload["sightings"]) == 1
        assert sightings_payload["progress"]["discovered"] == 1
        assert sightings_payload["sightings"][0]["slug"] == top_pokemon["slug"]

        detection_image = Image.new("RGB", (180, 120), (238, 238, 232))
        draw = ImageDraw.Draw(detection_image)
        draw.rectangle((18, 22, 66, 98), fill=(205, 48, 42))
        draw.ellipse((108, 24, 166, 92), fill=(34, 94, 185))
        detection_buffer = io.BytesIO()
        detection_image.save(detection_buffer, format="PNG")
        detection_b64 = base64.b64encode(detection_buffer.getvalue()).decode("ascii")
        accepted_status, accepted = harness.json(
            "POST",
            "/api/detect_predict",
            {
                "image_b64": detection_b64,
                "model_id": model["id"],
                "detect_mode": "saliency",
                "min_confidence": 0.0,
                "max_subjects": 5,
                "topk": 3,
                "include_gradcam": False,
                "include_full_frame": True,
            },
        )
        assert accepted_status == 200
        assert accepted["num_subjects"] >= 1
        assert accepted["num_recognized"] == accepted["num_subjects"]
        assert accepted["annotated_image_b64"].startswith("data:image/png;base64,")
        assert any(
            subject["detector_source"] == "full_frame"
            for subject in accepted["subjects"]
        )
        for subject in accepted["subjects"]:
            assert subject["crop_image_b64"].startswith("data:image/png;base64,")
            assert subject["bbox"] and subject["box_norm"]

        rejected_status, rejected = harness.json(
            "POST",
            "/api/detect_predict",
            {
                "image_b64": detection_b64,
                "model_id": model["id"],
                "detect_mode": "saliency",
                "min_confidence": 0.999,
                "max_subjects": 5,
                "topk": 3,
                "include_gradcam": False,
            },
        )
        assert rejected_status == 200
        assert rejected["num_recognized"] == 0
        assert rejected["top_pokemon"] is None
        assert all(subject["is_pokemon"] is False for subject in rejected["subjects"])


def test_clip_backend_is_default_detects_and_enrolls_real_toy(
    tmp_path: Path,
) -> None:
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
                "flavor_text_zh": f"{name_zh}的图鉴描述。",
            }
        )
    clip_classifier = CLIPPokedexClassifier(
        db_path,
        tmp_path / "clip_prototypes.pt",
        device="cpu",
        _encoder=_OfflineCLIPEncoder(),
    )

    image = Image.new("RGB", (180, 120), (238, 238, 232))
    draw = ImageDraw.Draw(image)
    draw.rectangle((18, 22, 66, 98), fill=(235, 35, 35))
    draw.ellipse((108, 24, 166, 92), fill=(35, 70, 225))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    image_b64 = base64.b64encode(buffer.getvalue()).decode("ascii")

    with _PokedexHarness(
        db_path,
        tmp_path / "outputs",
        enable_clip=True,
        clip_classifier=clip_classifier,
    ) as harness:
        status, models_payload = harness.json("GET", "/api/models")
        assert status == 200
        assert models_payload["models"][0]["id"] == "clip_real_toy"
        assert "ViT-B-16" in models_payload["models"][0]["label"]
        assert models_payload["models"][0]["backend"] == "open_clip"
        assert models_payload["models"][0]["supports_gradcam"] is False
        assert models_payload["models"][0]["format"] == "clip_vit_b16"

        status, detection = harness.json(
            "POST",
            "/api/detect_predict",
            {
                "image_b64": image_b64,
                "model_id": "clip_real_toy",
                "detect_mode": "saliency",
                "min_confidence": 0.0,
                "max_subjects": 5,
                "topk": 3,
                "include_gradcam": False,
            },
        )
        assert status == 200
        assert detection["backend"] == "open_clip"
        assert detection["format"] == "clip_vit_b16"
        assert detection["num_subjects"] >= 1
        assert detection["top_pokemon"] is not None
        subject = detection["subjects"][0]
        assert subject["crop_image_b64"].startswith("data:image/png;base64,")

        target_id = int(subject["top_pokemon"]["id"])
        status, enrollment = harness.json(
            "POST",
            "/api/enroll_toy",
            {
                "image_b64": subject["crop_image_b64"],
                "pokemon_id": target_id,
                "source": "upload",
            },
        )
        assert status == 200
        assert enrollment == {
            "pokemon_id": target_id,
            "prototype_count": 2,
            "message": "Enrolled real toy prototype",
        }
        assert database.count_prototypes_by_pokemon(
            model_tag=clip_classifier.model_tag
        ) == {target_id: 2}


def _make_clip_test_db(db_path: Path) -> PokedexDB:
    """Create a minimal three-class database for CLIP API management tests."""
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
    return database


def _two_subject_image_b64() -> str:
    """Build a two-swatch detection image as a base64 PNG."""
    image = Image.new("RGB", (180, 120), (238, 238, 232))
    draw = ImageDraw.Draw(image)
    draw.rectangle((18, 22, 66, 98), fill=(235, 35, 35))
    draw.ellipse((108, 24, 166, 92), fill=(35, 70, 225))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def test_clip_health_prototypes_delete_and_annotated_toggle(tmp_path: Path) -> None:
    db_path = tmp_path / "pokedex.db"
    database = _make_clip_test_db(db_path)
    clip_classifier = CLIPPokedexClassifier(
        db_path,
        tmp_path / "clip_prototypes.pt",
        device="cpu",
        _encoder=_OfflineCLIPEncoder(),
    )

    with _PokedexHarness(
        db_path,
        tmp_path / "outputs",
        enable_clip=True,
        clip_classifier=clip_classifier,
    ) as harness:
        status, health = harness.json("GET", "/api/health")
        assert status == 200
        assert health["status"] == "ok"
        assert health["clip_enabled"] is True
        assert health["clip_model"]
        assert isinstance(health["matting_enabled"], bool)
        assert health["pokemon_total"] == 3
        assert health["prototypes_count"] == 0

        status, prototypes_payload = harness.json("GET", "/api/prototypes")
        assert status == 200
        assert prototypes_payload["prototypes"] == []
        assert prototypes_payload["counts"] == {}

        status, detection = harness.json(
            "POST",
            "/api/detect_predict",
            {
                "image_b64": _two_subject_image_b64(),
                "model_id": "clip_real_toy",
                "detect_mode": "saliency",
                "min_confidence": 0.0,
                "max_subjects": 5,
                "topk": 3,
                "include_gradcam": False,
                "include_annotated": False,
            },
        )
        assert status == 200
        assert detection["annotated_image_b64"] is None
        assert detection["num_subjects"] >= 1
        assert detection["top_pokemon"] is not None

        target_id = int(detection["top_pokemon"]["id"])
        subject = detection["subjects"][0]
        status, enrollment = harness.json(
            "POST",
            "/api/enroll_toy",
            {
                "image_b64": subject["crop_image_b64"],
                "pokemon_id": target_id,
                "source": "upload",
            },
        )
        assert status == 200
        assert enrollment["prototype_count"] == 2

        status, prototypes_payload = harness.json("GET", "/api/prototypes")
        assert status == 200
        assert len(prototypes_payload["prototypes"]) == 2
        assert prototypes_payload["counts"][str(target_id)] == 2
        proto_id = int(prototypes_payload["prototypes"][0]["id"])

        status, deleted = harness.json("DELETE", f"/api/prototypes/{proto_id}")
        assert status == 200
        assert deleted["deleted"] is True
        assert deleted["id"] == proto_id
        assert len(deleted["prototypes"]) == 1

        status, missing = harness.json("DELETE", f"/api/prototypes/{proto_id}")
        assert status == 404
        assert missing["error"]

        status, invalid = harness.json("DELETE", "/api/prototypes/not-an-int")
        assert status == 400

        status, cleared = harness.json(
            "DELETE", f"/api/prototypes?pokemon_id={target_id}"
        )
        assert status == 200
        assert cleared["deleted_count"] == 1
        assert cleared["prototypes"] == []

        status, health_after = harness.json("GET", "/api/health")
        assert status == 200
        assert health_after["prototypes_count"] == 0


def test_health_endpoint_without_clip(tmp_path: Path) -> None:
    db_path = tmp_path / "pokedex.db"
    _make_clip_test_db(db_path)
    with _PokedexHarness(db_path, tmp_path / "outputs") as harness:
        status, health = harness.json("GET", "/api/health")
        assert status == 200
        assert health["status"] == "ok"
        assert health["clip_enabled"] is False
        assert health["clip_model"] is None
        assert health["prototypes_count"] == 0

        status, prototypes_payload = harness.json("GET", "/api/prototypes")
        assert status == 200
        assert prototypes_payload == {"prototypes": [], "counts": {}}
