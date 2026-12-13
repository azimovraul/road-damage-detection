"""Select representative test images and generate end-to-end FastAPI examples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import httpx

from road_damage import CANONICAL_CLASSES, CLASS_ID_TO_NAME


def load_manifest_images(manifest: Path) -> list[Path]:
    base = manifest.parent
    out: list[Path] = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        p = Path(line)
        out.append(p if p.is_absolute() else (base / p).resolve())
    return out


def load_gt_classes(image_path: Path) -> set[int]:
    parts = list(image_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    lbl = Path(*parts).with_suffix(".txt")
    if not lbl.exists():
        return set()
    cids = set()
    for line in lbl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cids.add(int(line.split()[0]))
    return cids


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate 5 representative API examples.")
    parser.add_argument("--api-url", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--test-manifest", type=Path, default=Path("data/yolo/test.txt"))
    parser.add_argument("--output-dir", type=Path, default=Path("examples"))
    args = parser.parse_args()

    in_dir = args.output_dir / "input"
    out_dir = args.output_dir / "output"
    for d in (in_dir, out_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    test_images = load_manifest_images(args.test_manifest)
    selected: dict[str, tuple[Path, dict]] = {}

    with httpx.Client(base_url=args.api_url, timeout=30.0) as client:
        # Check health first
        health = client.get("/health")
        health.raise_for_status()

        # Pass 1: look for strong single-class / clear detections for each of the 4 classes and a clean background
        for img_path in test_images:
            if len(selected) == len(CANONICAL_CLASSES) + 1:
                break
            gt_classes = load_gt_classes(img_path)
            raw_bytes = img_path.read_bytes()
            resp = client.post("/predict", files={"file": (img_path.name, raw_bytes, "image/jpeg")})
            resp.raise_for_status()
            data = resp.json()
            dets = data["detections"]

            if not gt_classes and not dets and "no_detection" not in selected:
                selected["no_detection"] = (img_path, data)
                continue

            for cid, cname in CLASS_ID_TO_NAME.items():
                if cname in selected:
                    continue
                matching = [d for d in dets if d["class_id"] == cid and d["confidence"] >= 0.45]
                if matching and (cid in gt_classes):
                    selected[cname] = (img_path, data)
                    break

        # Fallback pass for any remaining missing class with relaxed threshold >= 0.25
        if len(selected) < len(CANONICAL_CLASSES) + 1:
            for img_path in test_images:
                if len(selected) == len(CANONICAL_CLASSES) + 1:
                    break
                raw_bytes = img_path.read_bytes()
                resp = client.post("/predict", files={"file": (img_path.name, raw_bytes, "image/jpeg")})
                resp.raise_for_status()
                data = resp.json()
                dets = data["detections"]
                if not dets and "no_detection" not in selected:
                    selected["no_detection"] = (img_path, data)
                    continue
                for cid, cname in CLASS_ID_TO_NAME.items():
                    if cname not in selected and any(d["class_id"] == cid for d in dets):
                        if all(img_path != v[0] for v in selected.values()):
                            selected[cname] = (img_path, data)
                            break

        manifest_entries: list[dict] = []
        order = [*CANONICAL_CLASSES, "no_detection"]
        for key in order:
            if key not in selected:
                continue
            src_img, pred_json = selected[key]
            in_name = f"{key}_{src_img.name}"
            dst_in = in_dir / in_name
            shutil.copy2(src_img, dst_in)

            raw_bytes = dst_in.read_bytes()
            ann_resp = client.post("/predict/annotated", files={"file": (in_name, raw_bytes, "image/jpeg")})
            ann_resp.raise_for_status()

            out_png = out_dir / f"{key}_{src_img.stem}_annotated.png"
            out_json = out_dir / f"{key}_{src_img.stem}_prediction.json"
            out_png.write_bytes(ann_resp.content)
            out_json.write_text(json.dumps(pred_json, indent=2, ensure_ascii=False), encoding="utf-8")

            manifest_entries.append(
                {
                    "category": key,
                    "source_image": src_img.name,
                    "input_file": str(dst_in.as_posix()),
                    "annotated_png": str(out_png.as_posix()),
                    "prediction_json": str(out_json.as_posix()),
                    "detection_count": len(pred_json["detections"]),
                }
            )

    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest_entries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest_entries, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
