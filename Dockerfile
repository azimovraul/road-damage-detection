FROM python:3.11-slim

WORKDIR /app

# System libraries needed by OpenCV headless/runtime and Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY src/ ./src/

# Install lightweight CPU inference dependencies (without full PyTorch/Ultralytics training stack)
RUN pip install --no-cache-dir \
    fastapi==0.168.0 \
    "uvicorn[standard]==0.56.0" \
    python-multipart==0.0.34 \
    pydantic-settings==2.16.4 \
    opencv-python-headless==5.1.0.95 \
    pillow==13.0.0 \
    onnxruntime==1.32.0 \
    numpy==2.4.6 \
    && pip install --no-cache-dir --no-deps -e .

ENV ROAD_DAMAGE_BACKEND=onnx \
    ROAD_DAMAGE_MODEL_PATH=/app/artifacts/models/yolov8n_rdd2022.onnx \
    ROAD_DAMAGE_DEVICE=cpu \
    ROAD_DAMAGE_IMGSZ=640

EXPOSE 8000

# Mount local artifacts/ folder at runtime:
# docker run -p 8000:8000 -v "${PWD}/artifacts:/app/artifacts:ro" road-damage-api
CMD ["uvicorn", "road_damage.api:app", "--host", "0.0.0.0", "--port", "8000"]
