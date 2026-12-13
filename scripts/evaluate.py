"""Evaluate trained YOLOv8 weights on val/test split and analyze FP/FN errors."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil

import cv2
import numpy as np
from ultralytics import YOLO
import yaml

from road_damage import CANONICAL_CLASSES, CLASS_ID_TO_NAME
from road_damage.inference import PyTorchRoadDamageDetector


def box_iou_xyxy(box_a: list[int] | np.ndarray, box_b: list[int] | np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def load_manifest_images(dataset_yaml: Path, split: str) -> list[Path]:
    cfg = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    base = (dataset_yaml.parent / cfg["path"]).resolve()
    manifest_path = base / cfg[split]
    images: list[Path] = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        p = Path(line)
        images.append(p if p.is_absolute() else (base / p).resolve())
    return images


def load_gt_boxes(image_path: Path, width: int, height: int) -> list[dict]:
    parts = list(image_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    label_path = Path(*parts).with_suffix(".txt")
    if not label_path.exists():
        return []
    boxes: list[dict] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cid_s, cx_s, cy_s, bw_s, bh_s = line.split()
        cid = int(cid_s)
        cx, cy, bw, bh = float(cx_s) * width, float(cy_s) * height, float(bw_s) * width, float(bh_s) * height
        boxes.append(
            {
                "class_id": cid,
                "bbox_xyxy": [
                    int(round(cx - bw / 2)),
                    int(round(cy - bh / 2)),
                    int(round(cx + bw / 2)),
                    int(round(cy + bh / 2)),
                ],
            }
        )
    return boxes


def draw_error_comparison(
    image_bgr: np.ndarray,
    gt_boxes: list[dict],
    pred_boxes: list[dict],
    out_path: Path,
    subtitle: str,
) -> None:
    """Render GT (green) vs Prediction (red) visual for qualitative error inspection."""
    canvas = image_bgr.copy()
    for gt in gt_boxes:
        x1, y1, x2, y2 = gt["bbox_xyxy"]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (40, 200, 40), 2)
        cv2.putText(
            canvas,
            f"GT:{CLASS_ID_TO_NAME[gt['class_id']]}",
            (max(2, x1), max(16, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (40, 200, 40),
            1,
            cv2.LINE_AA,
        )
    for pred in pred_boxes:
        x1, y1, x2, y2 = pred["bbox_xyxy"]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (40, 40, 240), 2)
        cv2.putText(
            canvas,
            f"P:{CLASS_ID_TO_NAME[pred['class_id']]} {pred['confidence']:.2f}",
            (max(2, x1), min(canvas.shape[0] - 6, y2 + 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (40, 40, 240),
            1,
            cv2.LINE_AA,
        )
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (20, 20, 20), -1)
    cv2.putText(canvas, subtitle, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def analyze_fp_fn(
    weights: Path,
    dataset_yaml: Path,
    split: str,
    imgsz: int,
    conf: float,
    iou: float,
    device: str,
    errors_dir: Path,
) -> dict:
    """Compute per-class TP/FP/FN at operating threshold (conf=0.25) and save error examples."""
    detector = PyTorchRoadDamageDetector(
        model_path=weights,
        imgsz=imgsz,
        conf_threshold=conf,
        iou_threshold=iou,
        device=device,
    )
    images = load_manifest_images(dataset_yaml, split)

    tp_counts: Counter[str] = Counter()
    fp_counts: Counter[str] = Counter()
    fn_counts: Counter[str] = Counter()
    gt_counts: Counter[str] = Counter()

    fp_candidates: list[tuple[float, Path, list[dict], list[dict], int]] = []
    fn_candidates: list[tuple[int, Path, list[dict], list[dict], int]] = []

    for img_path in images:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        gt_boxes = load_gt_boxes(img_path, w, h)
        dets, _ = detector.predict_bgr(bgr)
        pred_boxes = [
            {"class_id": d.class_id, "confidence": d.confidence, "bbox_xyxy": d.bbox_xyxy}
            for d in dets
        ]

        for gt in gt_boxes:
            gt_counts[CLASS_ID_TO_NAME[gt["class_id"]]] += 1

        matched_gt: set[int] = set()
        img_fp_max_conf = 0.0
        img_fp_count = 0

        for pred in pred_boxes:
            best_iou = 0.0
            best_gt_idx = -1
            for g_idx, gt in enumerate(gt_boxes):
                if g_idx in matched_gt or gt["class_id"] != pred["class_id"]:
                    continue
                cur_iou = box_iou_xyxy(pred["bbox_xyxy"], gt["bbox_xyxy"])
                if cur_iou > best_iou:
                    best_iou = cur_iou
                    best_gt_idx = g_idx
            cname = CLASS_ID_TO_NAME[pred["class_id"]]
            if best_iou >= 0.5 and best_gt_idx >= 0:
                matched_gt.add(best_gt_idx)
                tp_counts[cname] += 1
            else:
                fp_counts[cname] += 1
                img_fp_count += 1
                img_fp_max_conf = max(img_fp_max_conf, pred["confidence"])

        img_fn_count = len(gt_boxes) - len(matched_gt)
        for g_idx, gt in enumerate(gt_boxes):
            if g_idx not in matched_gt:
                fn_counts[CLASS_ID_TO_NAME[gt["class_id"]]] += 1

        if img_fp_count > 0:
            fp_candidates.append((img_fp_max_conf, img_path, gt_boxes, pred_boxes, img_fp_count))
        if img_fn_count > 0:
            fn_candidates.append((img_fn_count, img_path, gt_boxes, pred_boxes, img_fn_count))

    fp_candidates.sort(key=lambda x: x[0], reverse=True)
    fn_candidates.sort(key=lambda x: x[0], reverse=True)

    saved_errors: list[str] = []
    if errors_dir.exists():
        shutil.rmtree(errors_dir)
    errors_dir.mkdir(parents=True, exist_ok=True)

    for rank, (max_conf, img_path, gt_boxes, pred_boxes, n_fp) in enumerate(fp_candidates[:3], 1):
        bgr = cv2.imread(str(img_path))
        if bgr is not None:
            out_file = errors_dir / f"fp_{rank}_{img_path.stem}.png"
            draw_error_comparison(
                bgr,
                gt_boxes,
                pred_boxes,
                out_file,
                f"FP Example #{rank} ({img_path.name}): FP={n_fp}, max_conf={max_conf:.2f} | Green=GT, Red=Pred",
            )
            saved_errors.append(str(out_file))

    for rank, (_score, img_path, gt_boxes, pred_boxes, n_fn) in enumerate(fn_candidates[:3], 1):
        bgr = cv2.imread(str(img_path))
        if bgr is not None:
            out_file = errors_dir / f"fn_{rank}_{img_path.stem}.png"
            draw_error_comparison(
                bgr,
                gt_boxes,
                pred_boxes,
                out_file,
                f"FN Example #{rank} ({img_path.name}): FN={n_fn} | Green=GT, Red=Pred",
            )
            saved_errors.append(str(out_file))

    per_class = {}
    for cname in CANONICAL_CLASSES:
        tp = tp_counts[cname]
        fp = fp_counts[cname]
        fn = fn_counts[cname]
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        per_class[cname] = {
            "gt_instances": gt_counts[cname],
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision_at_op_conf": round(p, 4),
            "recall_at_op_conf": round(r, 4),
        }

    return {
        "operating_conf": conf,
        "operating_iou": iou,
        "iou_match_threshold": 0.5,
        "images_evaluated": len(images),
        "per_class": per_class,
        "saved_error_visuals": saved_errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 weights on val or test split.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("configs/dataset.yaml"))
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--iou", type=float, default=0.6)
    parser.add_argument("--op-conf", type=float, default=0.25)
    parser.add_argument("--op-iou", type=float, default=0.45)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report-md", type=Path, default=None)
    args = parser.parse_args()

    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".cache/ultralytics").resolve()))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    yolo_run_dir = args.output_dir / "ultralytics_val"
    if yolo_run_dir.exists():
        shutil.rmtree(yolo_run_dir)

    model = YOLO(str(args.weights))
    metrics = model.val(
        data=str(args.data),
        split=args.split,
        imgsz=args.imgsz,
        iou=args.iou,
        device=args.device,
        project=str(args.output_dir.resolve()),
        name="ultralytics_val",
        exist_ok=True,
        plots=True,
    )

    save_dir = Path(getattr(metrics, "save_dir", yolo_run_dir))
    for plot_name in (
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "BoxPR_curve.png",
        "PR_curve.png",
        "BoxF1_curve.png",
    ):
        src = save_dir / plot_name
        if src.exists():
            shutil.copy2(src, args.output_dir / plot_name)

    box = metrics.box
    precision = float(box.mp)
    recall = float(box.mr)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    per_class_metrics = {}
    for idx, cname in CLASS_ID_TO_NAME.items():
        p_c, r_c, ap50_c, ap_c = box.class_result(idx)
        f1_c = (2 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) > 0 else 0.0
        per_class_metrics[cname] = {
            "class_id": idx,
            "precision": round(float(p_c), 4),
            "recall": round(float(r_c), 4),
            "f1": round(float(f1_c), 4),
            "map50": round(float(ap50_c), 4),
            "map50_95": round(float(ap_c), 4),
        }

    error_summary = analyze_fp_fn(
        weights=args.weights,
        dataset_yaml=args.data,
        split=args.split,
        imgsz=args.imgsz,
        conf=args.op_conf,
        iou=args.op_iou,
        device=args.device,
        errors_dir=args.output_dir / "errors",
    )

    payload = {
        "weights": str(args.weights),
        "dataset": str(args.data),
        "split": args.split,
        "imgsz": args.imgsz,
        "val_iou": args.iou,
        "overall": {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "map50": round(float(box.map50), 4),
            "map50_95": round(float(box.map), 4),
        },
        "per_class": per_class_metrics,
        "error_analysis": error_summary,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if args.report_md is not None:
        ov = payload["overall"]
        lines = [
            f"# Model Evaluation Report (`{args.split}` split)",
            "",
            f"- **Weights**: `{args.weights}`",
            f"- **Dataset config**: `{args.data}` (split: `{args.split}`, images: {error_summary['images_evaluated']})",
            f"- **Input resolution**: `{args.imgsz}x{args.imgsz}`",
            f"- **Note**: Official RDD2022 `test/` has no public annotations; `{args.split}` is the leak-free hold-out split from labeled data.",
            "",
            "## Overall Metrics (Ultralytics `val`)",
            "| Metric | Value |",
            "|---|---:|",
            f"| `mAP@0.5` | **{ov['map50']:.4f}** |",
            f"| `mAP@0.5:0.95` | **{ov['map50_95']:.4f}** |",
            f"| Precision | {ov['precision']:.4f} |",
            f"| Recall | {ov['recall']:.4f} |",
            f"| F1 | {ov['f1']:.4f} |",
            "",
            "## Per-Class Metrics (Ultralytics `val`)",
            "| Class | Precision | Recall | F1 | AP@0.5 | AP@0.5:0.95 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for cname, m in per_class_metrics.items():
            lines.append(
                f"| `{cname}` | {m['precision']:.4f} | {m['recall']:.4f} | "
                f"{m['f1']:.4f} | {m['map50']:.4f} | {m['map50_95']:.4f} |"
            )

        lines.extend(
            [
                "",
                f"## Operating-Point Error Analysis (`conf={args.op_conf}`, `iou={args.op_iou}`, IoU match `>= 0.5`)",
                "| Class | GT Instances | TP | FP | FN | Precision | Recall |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for cname, e in error_summary["per_class"].items():
            lines.append(
                f"| `{cname}` | {e['gt_instances']} | {e['tp']} | {e['fp']} | {e['fn']} | "
                f"{e['precision_at_op_conf']:.4f} | {e['recall_at_op_conf']:.4f} |"
            )

        lines.extend(
            [
                "",
                "## Saved Plots & Error Examples",
                f"- Confusion Matrix: `{args.output_dir / 'confusion_matrix_normalized.png'}`",
                f"- PR Curve: `{args.output_dir / 'BoxPR_curve.png'}`",
                f"- FP/FN visual comparisons ({len(error_summary['saved_error_visuals'])}): `{args.output_dir / 'errors'}`",
            ]
        )
        args.report_md.parent.mkdir(parents=True, exist_ok=True)
        args.report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
