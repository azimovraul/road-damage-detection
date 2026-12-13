"""Pydantic response schemas for the FastAPI road damage detection service."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ClassInfo(BaseModel):
    """Canonical class ID and label entry."""

    id: int = Field(..., ge=0)
    name: str


class HealthResponse(BaseModel):
    """Service and model readiness response."""

    status: Literal["ok", "unavailable"]
    model_loaded: bool
    backend: str
    model_path: str
    detail: str | None = None


class ModelInfoResponse(BaseModel):
    """Model, runtime, threshold, and class metadata."""

    model_name: str
    model_version: str
    backend: str
    runtime: str
    imgsz: int
    conf_threshold: float
    iou_threshold: float
    classes: list[ClassInfo]


class Detection(BaseModel):
    """Single bounding-box detection in original image pixel coordinates."""

    class_id: int = Field(..., ge=0)
    class_name: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox_xyxy: list[int] = Field(..., min_length=4, max_length=4)


class PredictionResponse(BaseModel):
    """Prediction response payload for POST /predict."""

    image_width: int = Field(..., gt=0)
    image_height: int = Field(..., gt=0)
    inference_time_ms: float = Field(..., ge=0.0)
    detections: list[Detection]
