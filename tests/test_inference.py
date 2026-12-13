"""Unit tests for YOLOv8 postprocessing, NMS, un-letterboxing, and optional ONNX parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from road_damage.inference import OnnxRoadDamageDetector, postprocess_yolov8_output
from road_damage.preprocessing import LetterboxMeta


def test_postprocess_decodes_and_unletterboxes_correctly() -> None:
    # Original 1280x720 -> scale 0.5, pad_left=0, pad_top=140 in 640x640 space
    meta = LetterboxMeta(scale=0.5, pad_left=0.0, pad_top=140.0, orig_w=1280, orig_h=720, target_size=640)

    # Create raw predictions in (1, 8, N) layout with 3 candidates
    raw = np.zeros((1, 8, 4), dtype=np.float32)

    # Candidate 0: class 3 (pothole), conf=0.90, centered at (320, 320), size (100, 60)
    # In original 1280x720: cx=640, cy=(320-140)/0.5=360, w=200, h=120 -> [540, 300, 740, 420]
    raw[0, 0:4, 0] = [320.0, 320.0, 100.0, 60.0]
    raw[0, 4 + 3, 0] = 0.90

    # Candidate 1: duplicate overlapping pothole with lower conf=0.60 -> should be suppressed by NMS
    raw[0, 0:4, 1] = [322.0, 321.0, 98.0, 58.0]
    raw[0, 4 + 3, 1] = 0.60

    # Candidate 2: same location, DIFFERENT class 0 (longitudinal_crack), conf=0.75 -> kept (class-aware NMS)
    raw[0, 0:4, 2] = [320.0, 320.0, 100.0, 60.0]
    raw[0, 4 + 0, 2] = 0.75

    # Candidate 3: below threshold conf=0.10 -> filtered
    raw[0, 0:4, 3] = [100.0, 200.0, 40.0, 40.0]
    raw[0, 4 + 1, 3] = 0.10

    dets = postprocess_yolov8_output(raw, meta=meta, conf_threshold=0.25, iou_threshold=0.45)
    assert len(dets) == 2
    assert dets[0].class_id == 3
    assert dets[0].class_name == "pothole"
    assert dets[0].bbox_xyxy == [540, 300, 740, 420]
    assert dets[1].class_id == 0
    assert dets[1].class_name == "longitudinal_crack"


def test_postprocess_supports_transposed_layout_and_rejects_bad_shape() -> None:
    meta = LetterboxMeta(scale=1.0, pad_left=0.0, pad_top=0.0, orig_w=640, orig_h=640, target_size=640)
    raw = np.zeros((1, 2, 8), dtype=np.float32)
    raw[0, 0, :4] = [100.0, 100.0, 50.0, 40.0]
    raw[0, 0, 4 + 2] = 0.85

    dets = postprocess_yolov8_output(raw, meta=meta)
    assert len(dets) == 1
    assert dets[0].class_name == "alligator_crack"
    assert dets[0].bbox_xyxy == [75, 80, 125, 120]

    with pytest.raises(ValueError):
        postprocess_yolov8_output(np.zeros((1, 5, 10), dtype=np.float32), meta=meta)


def test_real_onnx_artifact_loads_and_runs_if_present() -> None:
    onnx_path = Path("artifacts/models/yolov8n_rdd2022.onnx")
    if not onnx_path.exists():
        pytest.skip("Exported ONNX artifact not yet present")

    detector = OnnxRoadDamageDetector(onnx_path, imgsz=640)
    dummy_bgr = np.full((480, 640, 3), 120, dtype=np.uint8)
    dets, elapsed_ms = detector.predict_bgr(dummy_bgr)
    assert isinstance(dets, list)
    assert elapsed_ms >= 0.0
