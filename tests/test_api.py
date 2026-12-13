"""FastAPI endpoint unit and validation tests using TestClient."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from road_damage import CANONICAL_CLASSES
from road_damage.api import create_app
from road_damage.config import AppSettings
from road_damage.inference import BaseRoadDamageDetector


class FakeDetector(BaseRoadDamageDetector):
    """Deterministic fake detector returning fixed raw tensor predictions."""

    backend = "onnx"
    runtime_name = "fake-onnxruntime (CPU)"

    def predict_raw(self, tensor: np.ndarray) -> np.ndarray:
        assert tensor.shape == (1, 3, self.imgsz, self.imgsz)
        raw = np.zeros((1, 8, 2), dtype=np.float32)
        raw[0, 0:4, 0] = [320.0, 320.0, 120.0, 80.0]
        raw[0, 4 + 3, 0] = 0.88  # pothole
        return raw


def _make_png_bytes(w: int = 640, h: int = 480) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color=(110, 115, 120)).save(buf, format="PNG")
    return buf.getvalue()


def _test_settings(**overrides) -> AppSettings:
    defaults = dict(
        model_path="artifacts/models/dummy.onnx",
        backend="onnx",
        imgsz=640,
        conf_threshold=0.25,
        iou_threshold=0.45,
        max_file_size_mb=1,
        max_image_pixels=500_000,
    )
    defaults.update(overrides)
    return AppSettings(**defaults)


def test_health_and_model_info_endpoints() -> None:
    cfg = _test_settings()
    det = FakeDetector(model_path=cfg.model_path, imgsz=640)
    app = create_app(settings=cfg, detector=det)

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert h.json()["model_loaded"] is True

        info = client.get("/model-info")
        assert info.status_code == 200
        body = info.json()
        assert body["backend"] == "onnx"
        assert [c["name"] for c in body["classes"]] == list(CANONICAL_CLASSES)

        docs = client.get("/docs")
        assert docs.status_code == 200


def test_unavailable_model_returns_503() -> None:
    cfg = _test_settings(model_path="artifacts/models/does_not_exist.onnx")
    app = create_app(settings=cfg, detector=None)

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 503
        assert h.json()["model_loaded"] is False

        info = client.get("/model-info")
        assert info.status_code == 503


def test_predict_and_annotated_endpoints() -> None:
    cfg = _test_settings()
    det = FakeDetector(model_path=cfg.model_path, imgsz=640)
    app = create_app(settings=cfg, detector=det)
    png_bytes = _make_png_bytes(640, 480)

    with TestClient(app) as client:
        resp = client.post("/predict", files={"file": ("road.png", png_bytes, "image/png")})
        assert resp.status_code == 200
        data = resp.json()
        assert data["image_width"] == 640
        assert data["image_height"] == 480
        assert len(data["detections"]) == 1
        d = data["detections"][0]
        assert d["class_id"] == 3
        assert d["class_name"] == "pothole"
        assert all(isinstance(v, int) for v in d["bbox_xyxy"])

        ann = client.post("/predict/annotated", files={"file": ("road.png", png_bytes, "image/png")})
        assert ann.status_code == 200
        assert ann.headers["content-type"] == "image/png"
        assert ann.content.startswith(b"\x89PNG")


def test_predict_rejects_invalid_empty_oversized_and_excessive_pixels() -> None:
    cfg = _test_settings(max_file_size_mb=1, max_image_pixels=100_000)
    det = FakeDetector(model_path=cfg.model_path, imgsz=640)
    app = create_app(settings=cfg, detector=det)

    with TestClient(app) as client:
        # Empty upload
        r_empty = client.post("/predict", files={"file": ("empty.jpg", b"", "image/jpeg")})
        assert r_empty.status_code == 400

        # Non-image disguised as .jpg
        r_corrupt = client.post("/predict", files={"file": ("fake.jpg", b"plain text bytes", "image/jpeg")})
        assert r_corrupt.status_code == 400

        # Oversized byte payload (> 1 MB)
        r_big_bytes = client.post("/predict", files={"file": ("big.bin", b"0" * (1024 * 1024 + 64), "application/octet-stream")})
        assert r_big_bytes.status_code == 413

        # Valid PNG exceeding max_image_pixels (400x400 = 160,000 > 100,000)
        big_img = _make_png_bytes(400, 400)
        r_big_px = client.post("/predict", files={"file": ("big.png", big_img, "image/png")})
        assert r_big_px.status_code == 400


def test_real_onnx_app_startup_if_model_exists() -> None:
    onnx_path = Path("artifacts/models/yolov8n_rdd2022.onnx")
    if not onnx_path.exists():
        pytest.skip("Exported ONNX artifact not yet present")
    cfg = AppSettings(model_path=str(onnx_path), backend="onnx")
    app = create_app(settings=cfg)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        resp = client.post("/predict", files={"file": ("sample.png", _make_png_bytes(640, 480), "image/png")})
        assert resp.status_code == 200
