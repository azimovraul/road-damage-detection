"""FastAPI service exposing health, model metadata, JSON prediction, and annotated PNG endpoints."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.responses import JSONResponse
import numpy as np

from road_damage import CLASS_ID_TO_NAME
from road_damage.config import AppSettings, get_settings
from road_damage.inference import BaseRoadDamageDetector, load_detector
from road_damage.preprocessing import ImageDecodeError, decode_image_bytes
from road_damage.schemas import (
    ClassInfo,
    Detection,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
)
from road_damage.visualization import draw_detections, encode_png

logger = logging.getLogger("road_damage.api")

_CHUNK_SIZE = 65_536


async def _read_upload_bounded(file: UploadFile, max_bytes: int) -> bytes:
    """Read uploaded bytes in chunks, enforcing max_bytes and always closing the stream."""
    chunks: list[bytes] = []
    total = 0
    try:
        while True:
            chunk = await file.read(_CHUNK_SIZE)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"Uploaded file exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.",
                )
            chunks.append(chunk)
    finally:
        await file.close()

    data = b"".join(chunks)
    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    return data


def _require_detector(request: Request) -> BaseRoadDamageDetector:
    detector: BaseRoadDamageDetector | None = getattr(request.app.state, "detector", None)
    if detector is None:
        detail = getattr(request.app.state, "load_error", None) or "Model is not loaded."
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=detail,
        )
    return detector


def _run_detection_from_bytes(
    detector: BaseRoadDamageDetector,
    data: bytes,
    max_pixels: int,
    conf: float | None,
    iou: float | None,
) -> tuple[list[Detection], tuple[int, int], float, np.ndarray]:
    """Decode uploaded image bytes safely and run inference."""
    try:
        image_bgr, (orig_w, orig_h) = decode_image_bytes(data, max_pixels=max_pixels)
    except ImageDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    detections, elapsed_ms = detector.predict_bgr(image_bgr, conf=conf, iou=iou)
    return detections, (orig_w, orig_h), elapsed_ms, image_bgr


def create_app(
    settings: AppSettings | None = None,
    detector: BaseRoadDamageDetector | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = resolved_settings
        if detector is not None:
            app.state.detector = detector
            app.state.load_error = None
        else:
            app.state.detector = None
            app.state.load_error = None
            try:
                app.state.detector = load_detector(resolved_settings)
                logger.info(
                    "Loaded %s detector from %s",
                    resolved_settings.backend,
                    resolved_settings.model_path,
                )
            except Exception as exc:
                app.state.load_error = f"Model load failed ({type(exc).__name__}): {exc}"
                logger.error("Failed to load detector at startup: %s", app.state.load_error)
        yield

    application = FastAPI(
        title="Road Damage Detection API",
        version=resolved_settings.model_version,
        description=(
            "YOLOv8 + ONNX Runtime API for detecting road pavement damage "
            "(longitudinal crack, transverse crack, alligator crack, pothole)."
        ),
        lifespan=lifespan,
    )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error during request processing: %s", type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error"},
        )

    @application.get(
        "/health",
        response_model=HealthResponse,
        responses={503: {"model": HealthResponse}},
    )
    async def health(request: Request) -> JSONResponse:
        cfg: AppSettings = request.app.state.settings
        loaded_detector: BaseRoadDamageDetector | None = getattr(request.app.state, "detector", None)
        load_error: str | None = getattr(request.app.state, "load_error", None)
        if loaded_detector is None:
            payload = HealthResponse(
                status="unavailable",
                model_loaded=False,
                backend=cfg.backend,
                model_path=cfg.model_path,
                detail=load_error or "Model is not loaded.",
            )
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=payload.model_dump(),
            )
        payload = HealthResponse(
            status="ok",
            model_loaded=True,
            backend=loaded_detector.backend,
            model_path=str(loaded_detector.model_path),
        )
        return JSONResponse(status_code=status.HTTP_200_OK, content=payload.model_dump())

    @application.get("/model-info", response_model=ModelInfoResponse)
    async def model_info(request: Request) -> ModelInfoResponse:
        cfg: AppSettings = request.app.state.settings
        loaded_detector = _require_detector(request)
        classes = [ClassInfo(id=cid, name=name) for cid, name in CLASS_ID_TO_NAME.items()]
        return ModelInfoResponse(
            model_name=cfg.model_name,
            model_version=cfg.model_version,
            backend=loaded_detector.backend,
            runtime=loaded_detector.runtime_name,
            imgsz=loaded_detector.imgsz,
            conf_threshold=loaded_detector.conf_threshold,
            iou_threshold=loaded_detector.iou_threshold,
            classes=classes,
        )

    @application.post("/predict", response_model=PredictionResponse)
    async def predict(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        conf: Annotated[float | None, Query(ge=0.01, le=1.0)] = None,
        iou: Annotated[float | None, Query(ge=0.05, le=1.0)] = None,
    ) -> PredictionResponse:
        cfg: AppSettings = request.app.state.settings
        loaded_detector = _require_detector(request)
        data = await _read_upload_bounded(file, cfg.max_file_size_bytes)
        detections, (orig_w, orig_h), elapsed_ms, _ = _run_detection_from_bytes(
            loaded_detector,
            data=data,
            max_pixels=cfg.max_image_pixels,
            conf=conf,
            iou=iou,
        )
        return PredictionResponse(
            image_width=orig_w,
            image_height=orig_h,
            inference_time_ms=elapsed_ms,
            detections=detections,
        )

    @application.post(
        "/predict/annotated",
        responses={200: {"content": {"image/png": {}}}},
    )
    async def predict_annotated(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        conf: Annotated[float | None, Query(ge=0.01, le=1.0)] = None,
        iou: Annotated[float | None, Query(ge=0.05, le=1.0)] = None,
    ) -> Response:
        cfg: AppSettings = request.app.state.settings
        loaded_detector = _require_detector(request)
        data = await _read_upload_bounded(file, cfg.max_file_size_bytes)
        detections, _dims, elapsed_ms, image_bgr = _run_detection_from_bytes(
            loaded_detector,
            data=data,
            max_pixels=cfg.max_image_pixels,
            conf=conf,
            iou=iou,
        )
        annotated = draw_detections(image_bgr, detections)
        png_bytes = encode_png(annotated)
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={
                "X-Inference-Time-Ms": str(elapsed_ms),
                "X-Detection-Count": str(len(detections)),
            },
        )

    return application


app = create_app()
