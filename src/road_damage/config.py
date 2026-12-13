"""Application settings loaded from environment variables and optional .env file."""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Runtime configuration for the road damage FastAPI service."""

    model_config = SettingsConfigDict(
        env_prefix="ROAD_DAMAGE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    model_path: str = "artifacts/models/yolov8n_rdd2022.onnx"
    backend: Literal["onnx", "pytorch"] = "onnx"
    imgsz: int = Field(default=640, ge=64, le=2048)
    conf_threshold: float = Field(default=0.25, ge=0.01, le=1.0)
    iou_threshold: float = Field(default=0.45, ge=0.05, le=1.0)
    max_file_size_mb: int = Field(default=10, ge=1, le=100)
    max_image_pixels: int = Field(default=25_000_000, ge=10_000, le=100_000_000)
    device: str = "cpu"
    model_name: str = "yolov8n-rdd2022"
    model_version: str = "0.1.0"

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024


def get_settings() -> AppSettings:
    """Return a fresh AppSettings instance."""
    return AppSettings()
