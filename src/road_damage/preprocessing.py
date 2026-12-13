"""Image decoding, validation, and YOLOv8-compatible letterbox preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
import io
import warnings

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


class ImageDecodeError(ValueError):
    """Raised when uploaded bytes cannot be decoded into a safe valid image."""


@dataclass(frozen=True, slots=True)
class LetterboxMeta:
    """Geometry metadata required to map padded coordinates back to original pixels."""

    scale: float
    pad_left: float
    pad_top: float
    orig_w: int
    orig_h: int
    target_size: int = 640


def decode_image_bytes(
    data: bytes,
    max_pixels: int = 25_000_000,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Decode raw image bytes to BGR uint8 array while enforcing pixel limits."""
    if not data:
        raise ImageDecodeError("Uploaded file is empty.")

    prev_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as img:
                width, height = img.size
                if width <= 0 or height <= 0:
                    raise ImageDecodeError("Image has non-positive dimensions.")
                if width * height > max_pixels:
                    raise ImageDecodeError(
                        f"Image resolution {width}x{height} exceeds maximum allowed {max_pixels} pixels."
                    )

                transposed = ImageOps.exif_transpose(img)
                tw, th = transposed.size
                if tw <= 0 or th <= 0 or tw * th > max_pixels:
                    raise ImageDecodeError(
                        f"Transposed image resolution {tw}x{th} exceeds limit ({max_pixels} pixels)."
                    )
                rgb = np.asarray(transposed.convert("RGB"), dtype=np.uint8)
    except ImageDecodeError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageDecodeError(
            f"Image resolution exceeds maximum allowed {max_pixels} pixels."
        ) from exc
    except UnidentifiedImageError as exc:
        raise ImageDecodeError("Unsupported or corrupted image file.") from exc
    except (OSError, ValueError) as exc:
        raise ImageDecodeError("Corrupted or unreadable image data.") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_limit

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return bgr, (int(bgr.shape[1]), int(bgr.shape[0]))


def letterbox(
    image_bgr: np.ndarray,
    target_size: int = 640,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, LetterboxMeta]:
    """Resize and pad BGR image to square target_size preserving aspect ratio."""
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 BGR image, got shape {image_bgr.shape}")

    orig_h, orig_w = image_bgr.shape[:2]
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError(f"Invalid image dimensions: {orig_w}x{orig_h}")

    scale = min(target_size / orig_h, target_size / orig_w)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))

    dw = (target_size - new_w) / 2.0
    dh = (target_size - new_h) / 2.0

    if (orig_w, orig_h) != (new_w, new_h):
        resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image_bgr

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=color,
    )

    if padded.shape[0] != target_size or padded.shape[1] != target_size:
        padded = cv2.resize(padded, (target_size, target_size), interpolation=cv2.INTER_LINEAR)

    meta = LetterboxMeta(
        scale=scale,
        pad_left=float(left),
        pad_top=float(top),
        orig_w=orig_w,
        orig_h=orig_h,
        target_size=target_size,
    )
    return padded, meta


def preprocess_for_model(padded_bgr: np.ndarray) -> np.ndarray:
    """Convert padded BGR uint8 image to NCHW float32 tensor normalized to [0, 1]."""
    rgb = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2RGB)
    chw = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
    return chw[None, ...]


def preprocess_bgr_image(
    image_bgr: np.ndarray,
    target_size: int = 640,
) -> tuple[np.ndarray, LetterboxMeta]:
    """Run letterbox and NCHW tensor normalization in one step."""
    padded, meta = letterbox(image_bgr, target_size=target_size)
    tensor = preprocess_for_model(padded)
    return tensor, meta
