"""Export trained YOLOv8 .pt weights to FP32 ONNX (nms=False) and verify parity."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

import cv2
import numpy as np
import onnx
from ultralytics import YOLO

from road_damage.inference import OnnxRoadDamageDetector, PyTorchRoadDamageDetector
from road_damage.preprocessing import preprocess_bgr_image


def box_iou(a: list[int], b: list[int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    ua = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    ub = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return float(inter / (ua + ub - inter)) if (ua + ub - inter) > 0 else 0.0


def resolve_manifest_images(manifest: Path, limit: int) -> list[Path]:
    base = manifest.parent
    paths: list[Path] = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        p = Path(line)
        paths.append(p if p.is_absolute() else (base / p).resolve())
        if len(paths) >= limit:
            break
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Export YOLOv8 to ONNX and verify parity.")
    parser.add_argument("--weights", type=Path, default=Path("artifacts/models/yolov8n_rdd2022_best.pt"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/models/yolov8n_rdd2022.onnx"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--test-manifest", type=Path, default=Path("data/yolo/test.txt"))
    parser.add_argument("--num-compare", type=int, default=25)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--report-json", type=Path, default=Path("reports/onnx_verification.json"))
    args = parser.parse_args()

    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".cache/ultralytics").resolve()))

    model = YOLO(str(args.weights))
    exported_str = model.export(
        format="onnx",
        imgsz=args.imgsz,
        dynamic=False,
        half=False,
        simplify=True,
        opset=args.opset,
        nms=False,
    )
    exported_path = Path(exported_str)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if exported_path.resolve() != args.output.resolve():
        shutil.copy2(exported_path, args.output)

    onnx_model = onnx.load(str(args.output))
    onnx.checker.check_model(onnx_model)

    ort_detector = OnnxRoadDamageDetector(
        model_path=args.output,
        imgsz=args.imgsz,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        providers=["CPUExecutionProvider"],
    )
    pt_detector = PyTorchRoadDamageDetector(
        model_path=args.weights,
        imgsz=args.imgsz,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        device="cpu",
    )

    test_images = resolve_manifest_images(args.test_manifest, args.num_compare)
    if not test_images:
        raise RuntimeError(f"No images found in {args.test_manifest}")

    raw_max_diffs: list[float] = []
    raw_mean_diffs: list[float] = []
    exact_count_matches = 0
    matched_ious: list[float] = []
    conf_deltas: list[float] = []
    total_pt_dets = 0
    total_ort_dets = 0

    for img_path in test_images:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        tensor, _ = preprocess_bgr_image(bgr, target_size=args.imgsz)
        pt_raw = pt_detector.predict_raw(tensor)
        ort_raw = ort_detector.predict_raw(tensor)
        diff = np.abs(pt_raw - ort_raw)
        raw_max_diffs.append(float(diff.max()))
        raw_mean_diffs.append(float(diff.mean()))

        pt_dets, _ = pt_detector.predict_bgr(bgr)
        ort_dets, _ = ort_detector.predict_bgr(bgr)
        total_pt_dets += len(pt_dets)
        total_ort_dets += len(ort_dets)
        if len(pt_dets) == len(ort_dets):
            exact_count_matches += 1

        used_ort: set[int] = set()
        for pd in pt_dets:
            best_i = 0.0
            best_idx = -1
            for j, od in enumerate(ort_dets):
                if j in used_ort or od.class_id != pd.class_id:
                    continue
                cur = box_iou(pd.bbox_xyxy, od.bbox_xyxy)
                if cur > best_i:
                    best_i = cur
                    best_idx = j
            if best_idx >= 0:
                used_ort.add(best_idx)
                matched_ious.append(best_i)
                conf_deltas.append(abs(pd.confidence - ort_dets[best_idx].confidence))

    report = {
        "pt_weights": str(args.weights),
        "onnx_model": str(args.output),
        "onnx_size_mb": round(args.output.stat().st_size / (1024 * 1024), 3),
        "pt_size_mb": round(args.weights.stat().st_size / (1024 * 1024), 3),
        "opset": args.opset,
        "nms_embedded": False,
        "input_name": ort_detector.input_name,
        "input_shape": ort_detector.input_shape,
        "output_name": ort_detector.output_name,
        "output_shape": ort_detector.output_shape,
        "images_compared": len(raw_max_diffs),
        "raw_tensor_max_abs_diff": round(max(raw_max_diffs), 8),
        "raw_tensor_mean_abs_diff": round(float(np.mean(raw_mean_diffs)), 8),
        "total_pt_detections": total_pt_dets,
        "total_onnx_detections": total_ort_dets,
        "exact_detection_count_matches": exact_count_matches,
        "mean_matched_iou": round(float(np.mean(matched_ious)), 6) if matched_ious else None,
        "max_matched_conf_delta": round(max(conf_deltas), 6) if conf_deltas else None,
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
