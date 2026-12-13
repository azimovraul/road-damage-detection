# Real-time Road Damage Detection System

Reproducible computer vision system for road pavement damage detection using **YOLOv8**, **ONNX Runtime**, and **FastAPI**, trained and evaluated on a 3-country street-level subset of **RDD2022**.

## Overview & Canonical Classes

Single-image detection MVP supporting 4 standard pavement damage classes (`D00`, `D10`, `D20`, `D40` from RDD2022):

| Class ID | Canonical Name | RDD2022 Code | Description |
|---:|---|---|---|
| `0` | `longitudinal_crack` | `D00` | Longitudinal crack along the road/wheel path |
| `1` | `transverse_crack` | `D10` | Transverse crack perpendicular to lane direction |
| `2` | `alligator_crack` | `D20` | Interconnected fatigue / crocodile cracking |
| `3` | `pothole` | `D40` | Localized pavement cavity / pothole |

## Repository Structure

```text
.
├── README.md
├── pyproject.toml                 # Pinned dependencies & src package metadata
├── requirements.txt               # Pinned runtime, training & dev packages
├── Dockerfile                     # Optional CPU ONNX FastAPI container
├── .env.example                   # Runtime configuration defaults
├── configs/
│   ├── dataset.yaml               # YOLO dataset manifest & canonical classes
│   └── train.yaml                 # Reproducible YOLOv8n training config
├── src/road_damage/
│   ├── __init__.py                # Single source of truth for class IDs/names
│   ├── api.py                     # FastAPI app (/health, /model-info, /predict, /predict/annotated)
│   ├── config.py                  # Pydantic environment settings
│   ├── inference.py               # Shared postprocessing, OnnxRoadDamageDetector, PyTorchRoadDamageDetector
│   ├── preprocessing.py           # Safe Pillow EXIF decode, pixel limits, YOLOv8 letterbox
│   ├── schemas.py                 # Pydantic response schemas
│   └── visualization.py           # Bounding box drawing & PNG encoding
├── scripts/
│   ├── download_rdd2022.py        # Resumable country-selective Figshare downloader (CRC32 + testzip)
│   ├── inspect_dataset.py         # Audit report & contact sheets
│   ├── convert_dataset.py         # Idempotent block-stratified VOC -> YOLO converter
│   ├── train.py                   # Training entrypoint + run_metadata.json
│   ├── evaluate.py                # Val/test Ultralytics metrics + FP/FN error analysis
│   ├── export_onnx.py             # FP32 ONNX export (nms=False) + PyTorch parity verification
│   ├── benchmark.py               # ONNX CPU vs PyTorch CPU/GPU latency benchmark
│   └── generate_examples.py       # Generates 5 end-to-end examples via live API
├── tests/                         # Unit & integration tests (16 tests)
├── examples/                      # 5 verified input/output API examples
└── reports/
    ├── dataset_audit.md           # Raw dataset statistics & checks
    ├── evaluation_report.md       # Hold-out test metrics & error breakdown
    ├── onnx_benchmark.md          # Measured parity & latency results
    └── model_card.md              # Scope, splits, metrics, failure modes & licensing
```

Large datasets (`data/`), training runs (`runs/`), and binary model weights (`artifacts/`, `*.pt`, `*.onnx`) are excluded via `.gitignore`.

## Environment Setup (Windows, Python 3.11)

> Note: System Python 3.15 is not used; install dependencies into a Python `3.11` virtual environment.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
```

Run tests:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

## Reproducible Pipeline

### 1. Download, Audit & Convert RDD2022

Downloads `Czech`, `China_MotorBike`, and `India` (~976 MB total) selectively from the official Figshare archive (`DOI: 10.6084/m9.figshare.21431547.v1`) via HTTP Range requests, verifies CRC32/ZIP integrity, audits annotations, and converts to leak-free sequence-block splits (`75% train / 15% val / 10% test`, `block_size=25`, `seed=42`):

```powershell
.\.venv\Scripts\python.exe scripts/download_rdd2022.py --countries Czech China_MotorBike India --output-dir data/raw
.\.venv\Scripts\python.exe scripts/inspect_dataset.py --raw-dir data/raw/RDD2022 --countries Czech China_MotorBike India
.\.venv\Scripts\python.exe scripts/convert_dataset.py --raw-dir data/raw/RDD2022 --output-dir data/yolo --countries Czech China_MotorBike India
```

**Dataset Summary (`reports/dataset_audit.md` & `data/yolo/split_manifest.json`)**:
- **Labeled images**: `12,512` (`Czech`: `2,829`, `China_MotorBike`: `1,977`, `India`: `7,706`), `13,226` canonical instances, `6,283` background images, `0` corrupt/missing XML/MD5 duplicates. Official RDD2022 `test/` (`3,168` images) contains `0` public annotations.
- **Converted splits**: `train` = `9,337` images (`9,826` instances), `val` = `1,900` images (`2,081` instances), `test` = `1,275` images (`1,319` instances). Verified `0` filename overlap and `0` MD5 overlap across splits.

### 2. Train Baseline YOLOv8n

```powershell
.\.venv\Scripts\python.exe scripts/train.py --config configs/train.yaml --export-best artifacts/models/yolov8n_rdd2022_best.pt
```

Trained for `50` epochs (`imgsz=640`, `batch=16`, `amp=false`, `seed=42`) on an **NVIDIA GeForce GTX 1660 Ti (6 GB VRAM)**.

### 3. Evaluate on Validation and Hold-out Test

```powershell
.\.venv\Scripts\python.exe scripts/evaluate.py --weights artifacts/models/yolov8n_rdd2022_best.pt --data configs/dataset.yaml --split val --output-dir reports/eval_val
.\.venv\Scripts\python.exe scripts/evaluate.py --weights artifacts/models/yolov8n_rdd2022_best.pt --data configs/dataset.yaml --split test --output-dir reports/eval_test --report-md reports/evaluation_report.md
```

**Measured Metrics (`yolov8n_rdd2022_best.pt`, `640x640`)**:

| Split | Images | Instances | Precision | Recall | F1 | `mAP@0.5` | `mAP@0.5:0.95` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `val` | 1,900 | 2,081 | 0.7146 | 0.5807 | 0.6407 | **0.6480** | **0.3460** |
| `test` (hold-out) | 1,275 | 1,319 | 0.6999 | 0.5890 | 0.6397 | **0.6611** | **0.3416** |

**Per-Class `test` Results (`1,275` images, `1,319` instances)**:

| Class | Precision | Recall | F1 | `AP@0.5` | `AP@0.5:0.95` |
|---|---:|---:|---:|---:|---:|
| `longitudinal_crack` | 0.6734 | 0.5882 | 0.6280 | 0.6543 | 0.3709 |
| `transverse_crack` | 0.8200 | 0.7135 | 0.7630 | 0.7859 | 0.4312 |
| `alligator_crack` | 0.7261 | 0.6846 | 0.7047 | 0.7433 | 0.3839 |
| `pothole` | 0.5802 | 0.3698 | 0.4517 | 0.4608 | 0.1803 |

See [reports/evaluation_report.md](reports/evaluation_report.md) and [reports/model_card.md](reports/model_card.md) for confusion matrix, PR curves, and FP/FN failure mode analysis.

### 4. Export ONNX & Benchmark

Exports FP32 `640x640` ONNX (`nms=False`, `opset=17`, `simplify=True`) and compares numerical & detection parity against PyTorch using the identical preprocessing/postprocessing pipeline (`src/road_damage/preprocessing.py` and `src/road_damage/inference.py`):

```powershell
.\.venv\Scripts\python.exe scripts/export_onnx.py --weights artifacts/models/yolov8n_rdd2022_best.pt --output artifacts/models/yolov8n_rdd2022.onnx
.\.venv\Scripts\python.exe scripts/benchmark.py
```

**Parity (`25` test images, `conf=0.25`, `iou=0.45`)**:
- Input `[1, 3, 640, 640]` -> output `[1, 8, 8400]`
- Raw tensor `max_abs_diff = 0.00280762`, `mean_abs_diff = 0.00001284`
- `25/25` exact detection count matches (`67/67` detections), `mean_matched_iou = 1.0`, `max_matched_conf_delta = 0.000002`

**Measured Latency (`640x640`, `warmup=10`, `runs=50`, Windows 10, Intel Core i7-11700F 16 threads, GTX 1660 Ti)**:

| Backend | Artifact Size | E2E Mean (ms) | E2E P50 (ms) | E2E P95 (ms) | E2E FPS | Forward P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `onnx_cpu` (`CPUExecutionProvider`) | 12.184 MB | 35.56 | 34.78 | 42.41 | **28.12** | 29.24 |
| `pytorch_cpu` | 6.207 MB | 64.47 | 63.85 | 75.24 | 15.51 | 58.47 |
| `pytorch_gpu` (`cuda:0`) | 6.207 MB | 11.77 | 11.82 | 12.31 | 84.99 | 7.60 |

## Running the FastAPI Service

1. Ensure `artifacts/models/yolov8n_rdd2022.onnx` exists (generated via training + `export_onnx.py`).
2. Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

3. Start the server (standard or dev `--reload`):

```powershell
.\.venv\Scripts\uvicorn.exe road_damage.api:app --host 127.0.0.1 --port 8000
# Development mode:
.\.venv\Scripts\uvicorn.exe road_damage.api:app --host 127.0.0.1 --port 8000 --reload
```

4. Open Swagger UI at `http://127.0.0.1:8000/docs`.

### Endpoints & Example Requests

- `GET /health` — Readiness & loaded model path (`503` if model missing/failed to load)
- `GET /model-info` — Model metadata, runtime (`onnxruntime`), thresholds, and 4 canonical classes
- `POST /predict` — Multipart image upload (`file`), optional `?conf=0.25&iou=0.45`, returns JSON detections (`bbox_xyxy` in integer original pixels)
- `POST /predict/annotated` — Multipart image upload (`file`), returns `image/png` with bounding boxes rendered

```powershell
curl.exe -s http://127.0.0.1:8000/health
curl.exe -s -F "file=@examples/input/alligator_crack_China_MotorBike_000075.jpg" http://127.0.0.1:8000/predict
curl.exe -s -F "file=@examples/input/alligator_crack_China_MotorBike_000075.jpg" http://127.0.0.1:8000/predict/annotated -o annotated.png
```

Example JSON response (`examples/output/longitudinal_crack_China_MotorBike_000076_prediction.json`):

```json
{
  "image_width": 512,
  "image_height": 512,
  "inference_time_ms": 30.023,
  "detections": [
    {
      "class_id": 2,
      "class_name": "alligator_crack",
      "confidence": 0.753509,
      "bbox_xyxy": [3, 341, 201, 406]
    },
    {
      "class_id": 0,
      "class_name": "longitudinal_crack",
      "confidence": 0.67746,
      "bbox_xyxy": [13, 214, 512, 347]
    }
  ]
}
```

### Error Handling & Input Limits

- Empty uploads, unreadable/corrupted bytes, unsupported formats, or images exceeding `ROAD_DAMAGE_MAX_IMAGE_PIXELS` (`25,000,000`) return `400 Bad Request`.
- Payloads exceeding `ROAD_DAMAGE_MAX_FILE_SIZE_MB` (`10` MB) return `413 Content Too Large`.
- Unhandled internal errors return `500` without tracebacks or image contents in responses.

## Optional Docker Usage (CPU ONNX Runtime)

Build the lightweight CPU ONNX image and mount local `artifacts/` read-only:

```powershell
docker build -t road-damage-api .
docker run --rm -p 8000:8000 -v "${PWD}/artifacts:/app/artifacts:ro" road-damage-api
```

## Hardware Requirements & Licensing

- **Training**: Tested on NVIDIA GeForce GTX 1660 Ti (6 GB VRAM, `amp=false`, `batch=16`, ~2h08m for 50 epochs on 9,337 images). CPU training is not recommended; use GPU locally or in Colab/cloud with the same `configs/train.yaml`.
- **Inference**: Runs cleanly on CPU via ONNX Runtime (`~35 ms` / image on Core i7-11700F).
- **Dataset License**: RDD2022 is released under **CC BY 4.0** ([Figshare 21431547](https://doi.org/10.6084/m9.figshare.21431547.v1)).
- **Ultralytics License**: Ultralytics YOLOv8 is licensed under **AGPL-3.0** for open-source usage; closed/commercial distribution requires an Ultralytics enterprise license ([ultralytics.com/license](https://www.ultralytics.com/license)).
