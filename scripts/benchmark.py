"""Latency and artifact-size benchmark across ONNX Runtime CPU, PyTorch CPU, and PyTorch GPU."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import time

import cv2
import numpy as np
import onnxruntime as ort
import torch
import ultralytics

from road_damage.inference import (
    BaseRoadDamageDetector,
    OnnxRoadDamageDetector,
    PyTorchRoadDamageDetector,
)
from road_damage.preprocessing import preprocess_bgr_image


def load_sample_images(manifest: Path, max_images: int = 20) -> list[np.ndarray]:
    base = manifest.parent
    imgs: list[np.ndarray] = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        p = Path(line)
        full = p if p.is_absolute() else (base / p).resolve()
        bgr = cv2.imread(str(full))
        if bgr is not None:
            imgs.append(bgr)
        if len(imgs) >= max_images:
            break
    if not imgs:
        raise RuntimeError(f"No readable images found in {manifest}")
    return imgs


def time_detector(
    detector: BaseRoadDamageDetector,
    images: list[np.ndarray],
    warmup: int,
    runs: int,
    sync_cuda: bool = False,
) -> dict:
    tensors = [preprocess_bgr_image(im, target_size=detector.imgsz)[0] for im in images]

    for i in range(warmup):
        detector.predict_bgr(images[i % len(images)])
        if sync_cuda:
            torch.cuda.synchronize()

    e2e_ms: list[float] = []
    raw_ms: list[float] = []

    for i in range(runs):
        im = images[i % len(images)]
        t0 = time.perf_counter()
        detector.predict_bgr(im)
        if sync_cuda:
            torch.cuda.synchronize()
        e2e_ms.append((time.perf_counter() - t0) * 1000.0)

        t_arr = tensors[i % len(tensors)]
        t1 = time.perf_counter()
        detector.predict_raw(t_arr)
        if sync_cuda:
            torch.cuda.synchronize()
        raw_ms.append((time.perf_counter() - t1) * 1000.0)

    e2e_arr = np.asarray(e2e_ms, dtype=np.float64)
    raw_arr = np.asarray(raw_ms, dtype=np.float64)
    return {
        "runtime": detector.runtime_name,
        "runs": runs,
        "warmup": warmup,
        "e2e_mean_ms": round(float(e2e_arr.mean()), 2),
        "e2e_p50_ms": round(float(np.percentile(e2e_arr, 50)), 2),
        "e2e_p95_ms": round(float(np.percentile(e2e_arr, 95)), 2),
        "e2e_fps": round(float(1000.0 / e2e_arr.mean()), 2),
        "forward_mean_ms": round(float(raw_arr.mean()), 2),
        "forward_p50_ms": round(float(np.percentile(raw_arr, 50)), 2),
        "forward_p95_ms": round(float(np.percentile(raw_arr, 95)), 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark PyTorch vs ONNX Runtime latency.")
    parser.add_argument("--pt-weights", type=Path, default=Path("artifacts/models/yolov8n_rdd2022_best.pt"))
    parser.add_argument("--onnx-weights", type=Path, default=Path("artifacts/models/yolov8n_rdd2022.onnx"))
    parser.add_argument("--test-manifest", type=Path, default=Path("data/yolo/test.txt"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--report-json", type=Path, default=Path("reports/benchmark.json"))
    parser.add_argument("--report-md", type=Path, default=Path("reports/onnx_benchmark.md"))
    args = parser.parse_args()

    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".cache/ultralytics").resolve()))
    images = load_sample_images(args.test_manifest, max_images=20)

    results: dict[str, dict] = {}
    onnx_cpu = OnnxRoadDamageDetector(args.onnx_weights, imgsz=args.imgsz, providers=["CPUExecutionProvider"])
    results["onnx_cpu"] = time_detector(onnx_cpu, images, args.warmup, args.runs, sync_cuda=False)

    pt_cpu = PyTorchRoadDamageDetector(args.pt_weights, imgsz=args.imgsz, device="cpu")
    results["pytorch_cpu"] = time_detector(pt_cpu, images, args.warmup, args.runs, sync_cuda=False)

    if torch.cuda.is_available():
        pt_gpu = PyTorchRoadDamageDetector(args.pt_weights, imgsz=args.imgsz, device="0")
        results["pytorch_gpu"] = time_detector(pt_gpu, images, args.warmup, args.runs, sync_cuda=True)

    payload = {
        "imgsz": args.imgsz,
        "artifact_sizes_mb": {
            "pytorch_pt": round(args.pt_weights.stat().st_size / (1024 * 1024), 3),
            "onnx_fp32": round(args.onnx_weights.stat().st_size / (1024 * 1024), 3),
        },
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_threads": os.cpu_count(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "onnxruntime": ort.__version__,
            "ultralytics": ultralytics.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "benchmarks": results,
    }

    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    env = payload["environment"]
    sizes = payload["artifact_sizes_mb"]
    lines = [
        "# ONNX & Inference Latency Benchmark",
        "",
        "## Test Conditions",
        f"- **OS / CPU**: {env['platform']} ({env['cpu_threads']} logical CPUs)",
        f"- **GPU**: {env['gpu'] or 'N/A'}",
        f"- **Runtimes**: PyTorch `{env['torch']}`, ONNX Runtime `{env['onnxruntime']}`, Ultralytics `{env['ultralytics']}`",
        f"- **Input resolution**: `{args.imgsz}x{args.imgsz}` FP32 (`warmup={args.warmup}`, `runs={args.runs}`)",
        f"- **Artifact sizes**: PyTorch `.pt` = **{sizes['pytorch_pt']} MB**, ONNX `.onnx` = **{sizes['onnx_fp32']} MB**",
        "",
        "## Latency Results (End-to-End = Letterbox + Inference + NMS; Forward = Raw Runtime Only)",
        "| Backend | E2E Mean (ms) | E2E P50 (ms) | E2E P95 (ms) | E2E Throughput (FPS) | Forward P50 (ms) | Forward P95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, r in results.items():
        lines.append(
            f"| `{key}` ({r['runtime']}) | {r['e2e_mean_ms']:.2f} | {r['e2e_p50_ms']:.2f} | "
            f"{r['e2e_p95_ms']:.2f} | {r['e2e_fps']:.2f} | {r['forward_p50_ms']:.2f} | {r['forward_p95_ms']:.2f} |"
        )

    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
