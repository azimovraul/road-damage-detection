"""Bounding box visualization and PNG encoding utilities."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from road_damage.schemas import Detection

# Distinct BGR colors for the 4 canonical road damage classes.
CLASS_COLORS_BGR: dict[int, tuple[int, int, int]] = {
    0: (255, 160, 0),   # longitudinal_crack: bright blue
    1: (0, 215, 255),   # transverse_crack: amber/gold
    2: (50, 50, 255),   # alligator_crack: vivid red
    3: (60, 200, 60),   # pothole: green
}


def draw_detections(image_bgr: np.ndarray, detections: Sequence[Detection]) -> np.ndarray:
    """Draw bounding boxes and confidence labels on a copy of the BGR image."""
    canvas = image_bgr.copy()
    height, width = canvas.shape[:2]
    thickness = max(2, int(round(max(height, width) / 450)))
    font_scale = max(0.45, min(0.85, max(height, width) / 1400.0))

    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width - 1, x2))
        y2 = max(0, min(height - 1, y2))

        color = CLASS_COLORS_BGR.get(det.class_id, (200, 200, 200))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        label = f"{det.class_name} {det.confidence:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
        )
        pad = 4
        box_h = text_h + baseline + pad * 2
        if y1 - box_h >= 0:
            label_y1 = y1 - box_h
            label_y2 = y1
        else:
            label_y1 = y1
            label_y2 = min(height, y1 + box_h)

        label_x2 = min(width, x1 + text_w + pad * 2)
        cv2.rectangle(canvas, (x1, label_y1), (label_x2, label_y2), color, -1)

        text_org = (min(width - 1, x1 + pad), max(text_h + 2, label_y2 - baseline - pad))
        cv2.putText(
            canvas,
            label,
            text_org,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    return canvas


def encode_png(image_bgr: np.ndarray) -> bytes:
    """Encode a BGR numpy image to PNG bytes."""
    ok, buffer = cv2.imencode(".png", image_bgr)
    if not ok:
        raise RuntimeError("Failed to encode annotated image as PNG.")
    return buffer.tobytes()
