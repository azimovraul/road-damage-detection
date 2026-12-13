"""Shared YOLOv8 postprocessing and unified ONNX / PyTorch inference detectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
import time

import numpy as np

from road_damage import CANONICAL_CLASSES, CLASS_ID_TO_NAME
from road_damage.config import AppSettings
from road_damage.preprocessing import (
    LetterboxMeta,
    decode_image_bytes,
    preprocess_bgr_image,
)
from road_damage.schemas import Detection


def _nms_xyxy(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
    max_det: int,
) -> list[int]:
    """Greedy class-agnostic NMS over xyxy boxes (caller applies class offset)."""
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(-scores, kind="mergesort")

    keep: list[int] = []
    while order.size > 0 and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        inter_w = np.maximum(0.0, xx2 - xx1)
        inter_h = np.maximum(0.0, yy2 - yy1)
        inter = inter_w * inter_h
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)

        order = rest[iou <= iou_threshold]

    return keep


def postprocess_yolov8_output(
    raw_output: np.ndarray,
    meta: LetterboxMeta,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    num_classes: int = len(CANONICAL_CLASSES),
    max_det: int = 300,
) -> list[Detection]:
    """Decode raw YOLOv8 head predictions (nms=False) into original-pixel Detections."""
    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] != 1:
        raise ValueError(f"Expected rank-3 batch=1 output tensor, got shape {arr.shape}")

    expected_features = 4 + num_classes
    if arr.shape[1] == expected_features:
        preds = arr[0].T
    elif arr.shape[2] == expected_features:
        preds = arr[0]
    else:
        raise ValueError(
            f"Unexpected YOLOv8 output shape {arr.shape}; expected feature dim {expected_features}"
        )

    if preds.shape[0] == 0:
        return []

    boxes_cxcywh = preds[:, :4]
    class_scores = preds[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    confidences = class_scores[np.arange(class_scores.shape[0]), class_ids]

    keep_mask = confidences >= conf_threshold
    if not np.any(keep_mask):
        return []

    boxes_cxcywh = boxes_cxcywh[keep_mask]
    confidences = confidences[keep_mask]
    class_ids = class_ids[keep_mask]

    # Pre-cap candidates for NMS efficiency just like Ultralytics (max_nms = 30000)
    if len(confidences) > 30_000:
        top_idx = np.argsort(-confidences, kind="mergesort")[:30_000]
        boxes_cxcywh = boxes_cxcywh[top_idx]
        confidences = confidences[top_idx]
        class_ids = class_ids[top_idx]

    half_w = boxes_cxcywh[:, 2] * 0.5
    half_h = boxes_cxcywh[:, 3] * 0.5
    boxes_xyxy = np.stack(
        [
            boxes_cxcywh[:, 0] - half_w,
            boxes_cxcywh[:, 1] - half_h,
            boxes_cxcywh[:, 0] + half_w,
            boxes_cxcywh[:, 1] + half_h,
        ],
        axis=1,
    )

    # Class-aware NMS via coordinate offset (matches Ultralytics max_wh=7680 convention)
    class_offsets = class_ids.astype(np.float32)[:, None] * 7680.0
    keep = _nms_xyxy(
        boxes=boxes_xyxy + class_offsets,
        scores=confidences,
        iou_threshold=iou_threshold,
        max_det=max_det,
    )

    detections: list[Detection] = []
    for idx in keep:
        x1, y1, x2, y2 = boxes_xyxy[idx]
        orig_x1 = float(np.clip((x1 - meta.pad_left) / meta.scale, 0.0, float(meta.orig_w)))
        orig_y1 = float(np.clip((y1 - meta.pad_top) / meta.scale, 0.0, float(meta.orig_h)))
        orig_x2 = float(np.clip((x2 - meta.pad_left) / meta.scale, 0.0, float(meta.orig_w)))
        orig_y2 = float(np.clip((y2 - meta.pad_top) / meta.scale, 0.0, float(meta.orig_h)))

        ix1 = int(round(orig_x1))
        iy1 = int(round(orig_y1))
        ix2 = int(round(orig_x2))
        iy2 = int(round(orig_y2))

        if ix2 <= ix1 or iy2 <= iy1:
            continue

        cid = int(class_ids[idx])
        detections.append(
            Detection(
                class_id=cid,
                class_name=CLASS_ID_TO_NAME.get(cid, f"class_{cid}"),
                confidence=round(float(confidences[idx]), 6),
                bbox_xyxy=[ix1, iy1, ix2, iy2],
            )
        )

    detections.sort(key=lambda d: d.confidence, reverse=True)
    return detections


class BaseRoadDamageDetector(ABC):
    """Common interface for ONNX Runtime and PyTorch road damage detectors."""

    backend: str
    runtime_name: str

    def __init__(
        self,
        model_path: str | Path,
        imgsz: int = 640,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ) -> None:
        self.model_path = Path(model_path)
        self.imgsz = imgsz
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

    @abstractmethod
    def predict_raw(self, tensor: np.ndarray) -> np.ndarray:
        """Execute forward pass on preprocessed NCHW float32 tensor."""

    def predict_bgr(
        self,
        image_bgr: np.ndarray,
        conf: float | None = None,
        iou: float | None = None,
    ) -> tuple[list[Detection], float]:
        """Run end-to-end preprocessing, inference, and postprocessing on BGR image."""
        conf_thr = self.conf_threshold if conf is None else conf
        iou_thr = self.iou_threshold if iou is None else iou

        t0 = time.perf_counter()
        tensor, meta = preprocess_bgr_image(image_bgr, target_size=self.imgsz)
        raw_out = self.predict_raw(tensor)
        detections = postprocess_yolov8_output(
            raw_out,
            meta=meta,
            conf_threshold=conf_thr,
            iou_threshold=iou_thr,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return detections, round(elapsed_ms, 3)

    def predict_bytes(
        self,
        data: bytes,
        max_pixels: int = 25_000_000,
        conf: float | None = None,
        iou: float | None = None,
    ) -> tuple[list[Detection], tuple[int, int], float]:
        """Decode uploaded image bytes and run detection."""
        image_bgr, (orig_w, orig_h) = decode_image_bytes(data, max_pixels=max_pixels)
        detections, elapsed_ms = self.predict_bgr(image_bgr, conf=conf, iou=iou)
        return detections, (orig_w, orig_h), elapsed_ms


class OnnxRoadDamageDetector(BaseRoadDamageDetector):
    """ONNX Runtime detector operating on fixed-shape FP32 YOLOv8 exports."""

    backend = "onnx"

    def __init__(
        self,
        model_path: str | Path,
        imgsz: int = 640,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        providers: list[str] | None = None,
    ) -> None:
        super().__init__(
            model_path=model_path,
            imgsz=imgsz,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        import onnxruntime as ort

        selected_providers = providers or ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.model_path), providers=selected_providers)
        input_meta = self.session.get_inputs()[0]
        output_meta = self.session.get_outputs()[0]
        self.input_name = input_meta.name
        self.output_name = output_meta.name
        self.input_shape = input_meta.shape
        self.output_shape = output_meta.shape
        active_providers = self.session.get_providers()
        self.runtime_name = f"onnxruntime ({', '.join(active_providers)})"

    def predict_raw(self, tensor: np.ndarray) -> np.ndarray:
        outputs = self.session.run([self.output_name], {self.input_name: tensor})
        return np.asarray(outputs[0], dtype=np.float32)


class PyTorchRoadDamageDetector(BaseRoadDamageDetector):
    """PyTorch detector using the identical preprocessing and postprocessing pipeline."""

    backend = "pytorch"

    def __init__(
        self,
        model_path: str | Path,
        imgsz: int = 640,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: str = "cpu",
    ) -> None:
        super().__init__(
            model_path=model_path,
            imgsz=imgsz,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )
        if not self.model_path.exists():
            raise FileNotFoundError(f"PyTorch weights not found: {self.model_path}")

        import torch
        from ultralytics import YOLO

        self._torch = torch
        if device.isdigit():
            device = f"cuda:{device}"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"Requested device '{device}' but CUDA is unavailable.")

        self.device = torch.device(device)
        yolo = YOLO(str(self.model_path), task="detect")
        self.nn_model = yolo.model.to(self.device).eval()
        self.runtime_name = f"pytorch ({self.device})"

    def predict_raw(self, tensor: np.ndarray) -> np.ndarray:
        torch_tensor = self._torch.from_numpy(tensor).to(self.device, dtype=self._torch.float32)
        with self._torch.inference_mode():
            out = self.nn_model(torch_tensor)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out.detach().cpu().numpy().astype(np.float32, copy=False)


def load_detector(settings: AppSettings) -> BaseRoadDamageDetector:
    """Instantiate the configured inference backend."""
    if settings.backend == "onnx":
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if settings.device.startswith("cuda") or settings.device.isdigit()
            else ["CPUExecutionProvider"]
        )
        return OnnxRoadDamageDetector(
            model_path=settings.model_path,
            imgsz=settings.imgsz,
            conf_threshold=settings.conf_threshold,
            iou_threshold=settings.iou_threshold,
            providers=providers,
        )
    if settings.backend == "pytorch":
        return PyTorchRoadDamageDetector(
            model_path=settings.model_path,
            imgsz=settings.imgsz,
            conf_threshold=settings.conf_threshold,
            iou_threshold=settings.iou_threshold,
            device=settings.device,
        )
    raise ValueError(f"Unsupported backend: {settings.backend}")
