"""Offline integration tests for the standard-library web demo server."""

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

from PIL import Image

from src import compress, train, webapp


_LOOPBACK_OPENER = build_opener(ProxyHandler({}))


def _make_image(path: Path, class_index: int, sample_index: int) -> None:
    """Create a deterministic synthetic RGB image."""
    size = 24
    image = Image.new("RGB", (size, size))
    image.putdata(
        [
            (
                (class_index * 73 + sample_index * 17 + x * 4) % 256,
                (class_index * 47 + sample_index * 11 + y * 5) % 256,
                (class_index * 29 + (x + y) * 6) % 256,
            )
            for y in range(size)
            for x in range(size)
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def _create_synthetic_checkpoint(
    tmp_path: Path, run_name: str
) -> tuple[Path, Path, Path]:
    """Train one tiny checkpoint and return its dataset, output root, and checkpoint."""
    data_dir = tmp_path / "dataset"
    for class_index, class_name in enumerate(("alpha", "beta", "gamma")):
        for split, count in (("train", 3), ("val", 2), ("test", 2)):
            for sample_index in range(count):
                _make_image(
                    data_dir / split / class_name / f"{sample_index:03d}.png",
                    class_index,
                    sample_index,
                )
    outputs_dir = tmp_path / "outputs"
    run_dir = outputs_dir / run_name
    config = {
        "seed": 23,
        "device": "cpu",
        "output_dir": str(run_dir),
        "model": {
            "name": "res_cnn",
            "base_channels": 4,
            "dropout": 0.0,
            "in_channels": 3,
        },
        "dataset": {
            "type": "imagefolder",
            "data_dir": str(data_dir),
            "image_size": 16,
            "batch_size": 3,
            "num_workers": 0,
            "augmentation": "basic",
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
        },
        "training": {
            "epochs": 1,
            "lr": 0.01,
            "weight_decay": 0.0,
            "label_smoothing": 0.0,
            "mixup_alpha": 0.0,
            "early_stopping_patience": 5,
        },
    }
    result = train.run_training(config, max_train_batches=1)
    return data_dir, outputs_dir, Path(result["best_checkpoint"])


def _request_json(
    url: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Perform a local HTTP request and decode its JSON body."""
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    try:
        with _LOOPBACK_OPENER.open(request, timeout=10) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


def _socketpair_request(
    server: Any,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, bytes]:
    """Drive the real HTTP handler over a socket pair when bind is sandboxed."""
    body = b"" if payload is None else json.dumps(payload).encode("utf-8")
    headers = [
        f"{method} {path} HTTP/1.1",
        "Host: localhost",
        "Connection: close",
    ]
    if payload is not None:
        headers.extend(
            ["Content-Type: application/json", f"Content-Length: {len(body)}"]
        )
    request = ("\r\n".join(headers) + "\r\n\r\n").encode("ascii") + body
    client_socket, server_socket = socket.socketpair()

    def serve_one_request() -> None:
        try:
            server.finish_request(server_socket, ("local", 0))
        finally:
            server.shutdown_request(server_socket)

    worker = threading.Thread(
        target=serve_one_request,
        daemon=True,
    )
    worker.start()
    try:
        client_socket.sendall(request)
        chunks: list[bytes] = []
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
    status = int(head.splitlines()[0].split()[1])
    return status, response_body


def _create_unbound_server(outputs_dir: Path) -> Any:
    """Create a handler-only server object for restricted test environments."""
    server = object.__new__(webapp._DemoHTTPServer)
    server.service = webapp.ModelService(outputs_dir=outputs_dir, device="cpu")
    server.RequestHandlerClass = webapp._RequestHandler
    server.daemon_threads = True
    return server


class _ServerHarness:
    """Run the web server normally, or drive its handler via socket pairs."""

    def __init__(self, outputs_dir: Path) -> None:
        self.real_socket_server = True
        self.base_url: str | None = None
        self.thread: threading.Thread | None = None
        try:
            self.server = webapp.create_server(
                host="127.0.0.1",
                port=0,
                outputs_dir=outputs_dir,
                default_checkpoint=None,
                device="cpu",
            )
        except PermissionError:
            self.real_socket_server = False
            self.server = _create_unbound_server(outputs_dir)
        if self.real_socket_server:
            self.thread = threading.Thread(
                target=self.server.serve_forever,
                kwargs={"poll_interval": 0.05},
                daemon=True,
            )
            self.thread.start()
            host, port = self.server.server_address[:2]
            self.base_url = f"http://{host}:{port}"

    def __enter__(self) -> _ServerHarness:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        del exc_type, exc_value, traceback
        if self.real_socket_server:
            self.server.shutdown()
            self.server.server_close()
        if self.thread is not None:
            self.thread.join(timeout=5)
            assert not self.thread.is_alive()

    def page(self) -> str:
        """Return the app HTML from the root endpoint."""
        if self.base_url is not None:
            with _LOOPBACK_OPENER.open(f"{self.base_url}/", timeout=10) as response:
                assert response.status == 200
                return response.read().decode("utf-8")
        status, body = _socketpair_request(self.server, "GET", "/")
        assert status == 200
        return body.decode("utf-8")

    def request_json(
        self, path: str, payload: dict[str, Any] | None = None
    ) -> tuple[int, dict[str, Any]]:
        """Send a GET/POST request and decode its JSON response."""
        if self.base_url is not None:
            return _request_json(f"{self.base_url}{path}", payload)
        status, body = _socketpair_request(
            self.server,
            "POST" if payload is not None else "GET",
            path,
            payload,
        )
        return status, json.loads(body.decode("utf-8"))


def test_webapp_serves_models_and_predicts_with_gradcam(tmp_path: Path) -> None:
    data_dir, outputs_dir, _checkpoint = _create_synthetic_checkpoint(
        tmp_path, "synthetic_demo"
    )

    with _ServerHarness(outputs_dir) as harness:
        html = harness.page()
        assert "Thesis Vision Lab" in html
        assert "/api/predict" in html
        assert "Live Webcam" in html
        assert "getUserMedia({ video: true })" in html
        assert "requestAnimationFrame" in html
        assert "Live FPS" in html
        assert "include_gradcam" in html

        status, models_payload = harness.request_json("/api/models")
        assert status == 200
        assert len(models_payload["models"]) == 1
        discovered = models_payload["models"][0]
        assert Path(discovered["path"]).name == "best.pt"
        assert discovered["model_name"] == "res_cnn"
        assert discovered["backend"] == "pytorch"
        assert discovered["format"] == "pytorch_fp32"
        assert discovered["supports_gradcam"] is True
        assert discovered["num_classes"] == 3

        image_path = data_dir / "test" / "alpha" / "000.png"
        encoded_image = base64.b64encode(image_path.read_bytes()).decode("ascii")
        status, prediction = harness.request_json(
            "/api/predict",
            {
                "image_b64": f"data:image/png;base64,{encoded_image}",
                "model_id": discovered["id"],
                "topk": 5,
            },
        )
        assert status == 200
        assert prediction["model_id"] == discovered["id"]
        assert prediction["model_name"] == "res_cnn"
        assert prediction["backend"] == "pytorch"
        assert prediction["format"] == "pytorch_fp32"
        assert prediction["supports_gradcam"] is True
        assert prediction["device"] == "cpu"
        assert prediction["latency_ms"] > 0.0
        assert predictions_are_sorted(prediction["predictions"])
        assert len(prediction["predictions"]) == 3

        for key in ("original_image_b64", "gradcam_image_b64"):
            data_uri = prediction[key]
            assert data_uri.startswith("data:image/png;base64,")
            decoded = base64.b64decode(data_uri.split(",", 1)[1], validate=True)
            with Image.open(io.BytesIO(decoded)) as result_image:
                assert result_image.mode == "RGB"
                assert result_image.size == (24, 24)
        assert prediction["original_image_b64"] != prediction["gradcam_image_b64"]

        status, fast_prediction = harness.request_json(
            "/api/predict",
            {
                "image_b64": encoded_image,
                "model_id": discovered["id"],
                "topk": 3,
                "include_gradcam": False,
            },
        )
        assert status == 200
        assert fast_prediction["backend"] == "pytorch"
        assert fast_prediction["gradcam_image_b64"] is None
        assert fast_prediction["original_image_b64"].startswith(
            "data:image/png;base64,"
        )

        status, error_payload = harness.request_json(
            "/api/predict",
            {"image_b64": encoded_image, "model_id": "missing-model"},
        )
        assert status == 404
        assert "error" in error_payload
        status, error_payload = harness.request_json(
            "/api/predict",
            {"image_b64": "not base64!", "model_id": discovered["id"]},
        )
        assert status == 400
        assert "error" in error_payload


def test_webapp_discovers_onnx_and_predicts_without_gradcam(tmp_path: Path) -> None:
    data_dir, outputs_dir, checkpoint = _create_synthetic_checkpoint(
        tmp_path, "onnx_source"
    )
    onnx_path = outputs_dir / "deployment" / "model_fp32.onnx"
    export_result = compress.export_to_onnx(checkpoint, onnx_path, device="cpu")
    assert export_result["max_abs_diff"] < 1e-3

    with _ServerHarness(outputs_dir) as harness:
        status, models_payload = harness.request_json("/api/models")
        assert status == 200
        models = models_payload["models"]
        assert len(models) == 2
        assert {model["backend"] for model in models} == {
            "pytorch",
            "onnxruntime",
        }
        onnx_model = next(
            model for model in models if model["backend"] == "onnxruntime"
        )
        assert onnx_model["format"] == "onnx_fp32"
        assert onnx_model["supports_gradcam"] is False
        assert Path(onnx_model["path"]).resolve() == onnx_path.resolve()

        image_path = data_dir / "test" / "beta" / "000.png"
        encoded_image = base64.b64encode(image_path.read_bytes()).decode("ascii")
        status, prediction = harness.request_json(
            "/api/predict",
            {
                "image_b64": f"data:image/png;base64,{encoded_image}",
                "model_id": onnx_model["id"],
                "topk": 3,
                "include_gradcam": True,
            },
        )
        assert status == 200
        assert prediction["backend"] == "onnxruntime"
        assert prediction["format"] == "onnx_fp32"
        assert prediction["supports_gradcam"] is False
        assert prediction["device"] == "cpu (onnxruntime)"
        assert prediction["latency_ms"] > 0.0
        assert prediction["gradcam_image_b64"] is None
        assert len(prediction["predictions"]) == 3
        assert predictions_are_sorted(prediction["predictions"])
        assert prediction["original_image_b64"].startswith(
            "data:image/png;base64,"
        )
        assert onnx_model["id"] in harness.server.service._cache


def predictions_are_sorted(predictions: list[dict[str, Any]]) -> bool:
    """Return whether prediction probabilities are ordered from most to least likely."""
    probabilities = [float(item["probability"]) for item in predictions]
    return probabilities == sorted(probabilities, reverse=True)
