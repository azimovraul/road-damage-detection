"""Unit tests for image decoding, EXIF handling, and YOLOv8 letterbox preprocessing."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image
import pytest

from road_damage.preprocessing import (
    ImageDecodeError,
    decode_image_bytes,
    letterbox,
    preprocess_bgr_image,
    preprocess_for_model,
)


def _make_jpeg_bytes(width: int, height: int, color: tuple[int, int, int] = (20, 40, 200), exif_orientation: int | None = None) -> bytes:
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    if exif_orientation is not None:
        exif = img.getexif()
        exif[274] = exif_orientation
        img.save(buf, format="JPEG", exif=exif)
    else:
        img.save(buf, format="JPEG")
    return buf.getvalue()


def test_decode_valid_jpeg_and_bgr_conversion() -> None:
    data = _make_jpeg_bytes(320, 180, color=(10, 50, 240))
    bgr, (w, h) = decode_image_bytes(data, max_pixels=1_000_000)
    assert (w, h) == (320, 180)
    assert bgr.shape == (180, 320, 3)
    # RGB (10, 50, 240) -> BGR (240, 50, 10); blue channel (index 0) dominates red (index 2)
    assert int(bgr[90, 160, 0]) > 200
    assert int(bgr[90, 160, 2]) < 40


def test_decode_applies_exif_orientation() -> None:
    # Orientation=6 rotates 90 degrees clockwise -> 160x80 becomes 80x160
    data = _make_jpeg_bytes(160, 80, exif_orientation=6)
    bgr, (w, h) = decode_image_bytes(data, max_pixels=1_000_000)
    assert (w, h) == (80, 160)
    assert bgr.shape == (160, 80, 3)


def test_decode_rejects_empty_and_corrupt_bytes() -> None:
    with pytest.raises(ImageDecodeError):
        decode_image_bytes(b"")
    with pytest.raises(ImageDecodeError):
        decode_image_bytes(b"this is definitely not an image")


def test_decode_enforces_max_pixels() -> None:
    data = _make_jpeg_bytes(200, 200)
    with pytest.raises(ImageDecodeError):
        decode_image_bytes(data, max_pixels=10_000)


def test_letterbox_landscape_and_portrait() -> None:
    landscape = np.zeros((720, 1280, 3), dtype=np.uint8)
    padded, meta = letterbox(landscape, target_size=640)
    assert padded.shape == (640, 640, 3)
    assert meta.scale == pytest.approx(0.5)
    assert meta.pad_left == pytest.approx(0.0)
    assert meta.pad_top == pytest.approx(140.0)
    assert tuple(padded[0, 0]) == (114, 114, 114)

    portrait = np.zeros((1001, 500, 3), dtype=np.uint8)
    padded_p, meta_p = letterbox(portrait, target_size=640)
    assert padded_p.shape == (640, 640, 3)
    assert meta_p.orig_w == 500
    assert meta_p.orig_h == 1001


def test_preprocess_for_model_nchw_rgb_float32() -> None:
    bgr = np.zeros((640, 640, 3), dtype=np.uint8)
    bgr[:, :] = (10, 20, 255)  # B=10, G=20, R=255
    tensor = preprocess_for_model(bgr)
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert tensor[0, 0, 0, 0] == pytest.approx(1.0)
    assert tensor[0, 1, 0, 0] == pytest.approx(20.0 / 255.0)
    assert tensor[0, 2, 0, 0] == pytest.approx(10.0 / 255.0)

    t2, meta = preprocess_bgr_image(np.zeros((480, 640, 3), dtype=np.uint8), target_size=640)
    assert t2.shape == (1, 3, 640, 640)
    assert meta.scale == pytest.approx(1.0)
    assert meta.pad_top == pytest.approx(80.0)
