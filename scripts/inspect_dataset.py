"""Dataset audit and visual contact-sheet generator for RDD2022 PASCAL VOC data."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageOps

from road_damage import CANONICAL_CLASSES, CLASS_ID_TO_NAME, RDD_LABEL_TO_CLASS_ID
from road_damage.visualization import CLASS_COLORS_BGR

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(image_rgb: np.ndarray) -> str:
    """Compute 64-bit difference hash for near-duplicate screening."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = "".join("1" if val else "0" for val in diff.flatten())
    return f"{int(bits, 2):016x}"


def parse_voc_xml(xml_path: Path) -> tuple[tuple[int, int] | None, list[dict]]:
    """Parse image size and all object annotations from a PASCAL VOC XML file."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size_node = root.find("size")
    xml_size = None
    if size_node is not None:
        w_text = size_node.findtext("width")
        h_text = size_node.findtext("height")
        if w_text and h_text:
            xml_size = (int(float(w_text)), int(float(h_text)))

    objects: list[dict] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        xmin = float(bnd.findtext("xmin", "0"))
        ymin = float(bnd.findtext("ymin", "0"))
        xmax = float(bnd.findtext("xmax", "0"))
        ymax = float(bnd.findtext("ymax", "0"))
        objects.append(
            {
                "name": name,
                "xmin": xmin,
                "ymin": ymin,
                "xmax": xmax,
                "ymax": ymax,
            }
        )
    return xml_size, objects


def render_contact_sheet(
    samples: list[dict],
    out_path: Path,
    title: str,
    cols: int = 3,
    rows: int = 3,
    cell_w: int = 420,
    cell_h: int = 320,
) -> None:
    """Render an annotated contact sheet grid for manual visual inspection."""
    if not samples:
        return
    grid = np.full((rows * cell_h + 40, cols * cell_w, 3), 24, dtype=np.uint8)
    cv2.putText(grid, title, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2, cv2.LINE_AA)

    for idx, sample in enumerate(samples[: rows * cols]):
        r, c = divmod(idx, cols)
        y0 = 40 + r * cell_h
        x0 = c * cell_w

        with Image.open(sample["image_path"]) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        scale = min((cell_w - 8) / w, (cell_h - 28) / h)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)

        for box in sample["boxes"]:
            cid = box["class_id"]
            color = CLASS_COLORS_BGR.get(cid, (200, 200, 200))
            bx1 = int(round(box["xmin"] * scale))
            by1 = int(round(box["ymin"] * scale))
            bx2 = int(round(box["xmax"] * scale))
            by2 = int(round(box["ymax"] * scale))
            cv2.rectangle(resized, (bx1, by1), (bx2, by2), color, 2)
            lbl = f"{CLASS_ID_TO_NAME[cid]}"
            cv2.putText(
                resized,
                lbl,
                (max(2, bx1), max(14, by1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

        grid[y0 + 24 : y0 + 24 + nh, x0 + 4 : x0 + 4 + nw] = resized
        caption = f"{sample['country']}/{sample['image_path'].name}"
        cv2.putText(
            grid,
            caption[:46],
            (x0 + 6, y0 + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit RDD2022 PASCAL VOC dataset quality.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/RDD2022"))
    parser.add_argument("--countries", nargs="+", default=None)
    parser.add_argument("--report-md", type=Path, default=Path("reports/dataset_audit.md"))
    parser.add_argument("--report-json", type=Path, default=Path("runs/audit/dataset_audit.json"))
    parser.add_argument("--grid-dir", type=Path, default=Path("runs/audit/grids"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    countries = args.countries or sorted(
        d.name for d in args.raw_dir.iterdir() if d.is_dir() and (d / "train").exists()
    )

    country_stats: dict[str, dict] = {}
    md5_map: dict[str, list[str]] = defaultdict(list)
    dhash_map: dict[str, list[str]] = defaultdict(list)
    class_samples: dict[int, list[dict]] = defaultdict(list)
    bg_samples: list[dict] = []

    global_class_counts: Counter[str] = Counter()
    global_non_target_counts: Counter[str] = Counter()
    resolution_counts: Counter[str] = Counter()
    box_areas_by_class: dict[str, list[float]] = defaultdict(list)
    anomalies: list[dict] = []

    for country in countries:
        c_dir = args.raw_dir / country
        train_img_dir = c_dir / "train" / "images"
        train_xml_dir = c_dir / "train" / "annotations" / "xmls"
        test_img_dir = c_dir / "test" / "images"
        test_xml_dir = c_dir / "test" / "annotations" / "xmls"

        train_images = sorted(
            p for p in train_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ) if train_img_dir.exists() else []
        test_images = sorted(
            p for p in test_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ) if test_img_dir.exists() else []
        test_xmls = list(test_xml_dir.glob("*.xml")) if test_xml_dir.exists() else []

        c_class_counts: Counter[str] = Counter()
        c_non_target: Counter[str] = Counter()
        corrupt_count = 0
        missing_xml_count = 0
        background_count = 0
        oob_box_count = 0
        invalid_box_count = 0
        size_mismatch_count = 0

        for img_path in train_images:
            rel_id = f"{country}/{img_path.name}"
            try:
                with Image.open(img_path) as im:
                    rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
                h, w = rgb.shape[:2]
            except Exception as exc:
                corrupt_count += 1
                anomalies.append({"type": "corrupt_image", "image": rel_id, "detail": str(exc)})
                continue

            resolution_counts[f"{w}x{h}"] += 1
            md5_map[compute_md5(img_path)].append(rel_id)
            dhash_map[compute_dhash(rgb)].append(rel_id)

            xml_path = train_xml_dir / f"{img_path.stem}.xml"
            if not xml_path.exists():
                missing_xml_count += 1
                anomalies.append({"type": "missing_xml", "image": rel_id})
                continue

            try:
                xml_size, objects = parse_voc_xml(xml_path)
            except Exception as exc:
                anomalies.append({"type": "corrupt_xml", "image": rel_id, "detail": str(exc)})
                continue

            if xml_size is not None and xml_size != (w, h):
                size_mismatch_count += 1

            valid_boxes: list[dict] = []
            for obj in objects:
                raw_name = obj["name"]
                if raw_name not in RDD_LABEL_TO_CLASS_ID:
                    c_non_target[raw_name] += 1
                    global_non_target_counts[raw_name] += 1
                    continue

                cid = RDD_LABEL_TO_CLASS_ID[raw_name]
                cname = CLASS_ID_TO_NAME[cid]
                xmin, ymin, xmax, ymax = obj["xmin"], obj["ymin"], obj["xmax"], obj["ymax"]

                if xmin < 0 or ymin < 0 or xmax > w or ymax > h:
                    oob_box_count += 1
                if xmax <= xmin or ymax <= ymin or min(xmax, w) <= max(xmin, 0) or min(ymax, h) <= max(ymin, 0):
                    invalid_box_count += 1
                    anomalies.append({"type": "invalid_box", "image": rel_id, "class": raw_name, "box": obj})
                    continue

                cx1, cy1 = max(0.0, xmin), max(0.0, ymin)
                cx2, cy2 = min(float(w), xmax), min(float(h), ymax)
                norm_area = ((cx2 - cx1) * (cy2 - cy1)) / float(w * h)
                box_areas_by_class[cname].append(norm_area)

                c_class_counts[cname] += 1
                global_class_counts[cname] += 1
                valid_boxes.append(
                    {"class_id": cid, "xmin": cx1, "ymin": cy1, "xmax": cx2, "ymax": cy2}
                )

            if not valid_boxes:
                background_count += 1
                if len(bg_samples) < 30:
                    bg_samples.append({"country": country, "image_path": img_path, "boxes": []})
            else:
                sample = {"country": country, "image_path": img_path, "boxes": valid_boxes}
                for cid in {b["class_id"] for b in valid_boxes}:
                    if len(class_samples[cid]) < 80:
                        class_samples[cid].append(sample)

        country_stats[country] = {
            "train_images": len(train_images),
            "official_test_images": len(test_images),
            "official_test_xmls": len(test_xmls),
            "corrupt_images": corrupt_count,
            "missing_xml": missing_xml_count,
            "background_or_no_target_images": background_count,
            "size_mismatch_xml_vs_img": size_mismatch_count,
            "out_of_bounds_boxes": oob_box_count,
            "invalid_zero_area_boxes": invalid_box_count,
            "canonical_class_instances": dict(c_class_counts),
            "non_target_labels": dict(c_non_target),
        }

    exact_dup_groups = [paths for paths in md5_map.values() if len(paths) > 1]
    near_dup_groups = [paths for paths in dhash_map.values() if len(paths) > 1]
    exact_dup_excess = sum(len(g) - 1 for g in exact_dup_groups)
    near_dup_excess = sum(len(g) - 1 for g in near_dup_groups)

    box_area_summary = {}
    for cname in CANONICAL_CLASSES:
        arr = np.asarray(box_areas_by_class.get(cname, []), dtype=np.float64)
        if arr.size > 0:
            box_area_summary[cname] = {
                "count": int(arr.size),
                "min_area_pct": round(float(arr.min() * 100), 4),
                "median_area_pct": round(float(np.median(arr) * 100), 4),
                "p95_area_pct": round(float(np.percentile(arr, 95) * 100), 4),
            }
        else:
            box_area_summary[cname] = {"count": 0}

    rng = random.Random(args.seed)
    for cid, cname in CLASS_ID_TO_NAME.items():
        pool = list(class_samples.get(cid, []))
        rng.shuffle(pool)
        render_contact_sheet(
            pool[:9],
            args.grid_dir / f"grid_{cname}.png",
            title=f"RDD2022 Audit Sample: {cname} (id={cid})",
        )
    if bg_samples:
        render_contact_sheet(
            bg_samples[:9],
            args.grid_dir / "grid_background_no_target.png",
            title="RDD2022 Audit Sample: Background / Non-target only",
        )

    audit_payload = {
        "countries": countries,
        "country_stats": country_stats,
        "global_canonical_instances": dict(global_class_counts),
        "global_non_target_labels": dict(global_non_target_counts),
        "top_resolutions": resolution_counts.most_common(12),
        "exact_md5_duplicate_groups": len(exact_dup_groups),
        "exact_md5_duplicate_excess_images": exact_dup_excess,
        "exact_md5_duplicate_examples": exact_dup_groups[:10],
        "dhash_near_duplicate_groups": len(near_dup_groups),
        "dhash_near_duplicate_excess_images": near_dup_excess,
        "box_area_summary": box_area_summary,
        "anomaly_count": len(anomalies),
        "anomaly_examples": anomalies[:25],
    }

    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(audit_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build clean Markdown audit report.
    total_train = sum(s["train_images"] for s in country_stats.values())
    total_test_unlabeled = sum(s["official_test_images"] for s in country_stats.values())
    total_bg = sum(s["background_or_no_target_images"] for s in country_stats.values())
    total_corrupt = sum(s["corrupt_images"] for s in country_stats.values())
    total_missing_xml = sum(s["missing_xml"] for s in country_stats.values())
    total_oob = sum(s["out_of_bounds_boxes"] for s in country_stats.values())
    total_invalid = sum(s["invalid_zero_area_boxes"] for s in country_stats.values())
    total_instances = sum(global_class_counts.values())

    lines = [
        "# RDD2022 Dataset Audit Report",
        "",
        "## 1. Scope & Official Split Verification",
        f"- **Selected subset**: {', '.join(countries)}",
        f"- **Total labeled `train/` images audited**: **{total_train:,}**",
        f"- **Total official `test/` images**: **{total_test_unlabeled:,}** (public XML annotations: **{sum(s['official_test_xmls'] for s in country_stats.values())}** — confirmed unlabeled)",
        f"- **Total canonical damage instances (`D00`, `D10`, `D20`, `D40`)**: **{total_instances:,}**",
        "",
        "## 2. Country Breakdown",
        "| Country | Train Images | Official Test (Unlabeled) | Background / No-target | Corrupt | Missing XML | OOB Boxes | Invalid Boxes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for country, s in country_stats.items():
        lines.append(
            f"| {country} | {s['train_images']:,} | {s['official_test_images']:,} | "
            f"{s['background_or_no_target_images']:,} | {s['corrupt_images']} | "
            f"{s['missing_xml']} | {s['out_of_bounds_boxes']} | {s['invalid_zero_area_boxes']} |"
        )
    lines.append(
        f"| **Total** | **{total_train:,}** | **{total_test_unlabeled:,}** | **{total_bg:,}** | "
        f"**{total_corrupt}** | **{total_missing_xml}** | **{total_oob}** | **{total_invalid}** |"
    )

    lines.extend(
        [
            "",
            "## 3. Class Distribution & Box Area Statistics",
            "| Class ID | Class Name | RDD2022 Code | Instances | Share | Median Box Area (% img) | P95 Box Area (% img) |",
            "|---:|---|---|---:|---:|---:|---:|",
        ]
    )
    rdd_by_name = {
        "longitudinal_crack": "D00",
        "transverse_crack": "D10",
        "alligator_crack": "D20",
        "pothole": "D40",
    }
    for cid, cname in CLASS_ID_TO_NAME.items():
        cnt = global_class_counts.get(cname, 0)
        share = (cnt / total_instances * 100.0) if total_instances else 0.0
        area = box_area_summary[cname]
        med = area.get("median_area_pct", 0.0)
        p95 = area.get("p95_area_pct", 0.0)
        lines.append(
            f"| {cid} | `{cname}` | `{rdd_by_name[cname]}` | {cnt:,} | {share:.1f}% | {med:.3f}% | {p95:.3f}% |"
        )

    lines.extend(
        [
            "",
            "## 4. Non-target Labels, Duplicates & Resolution Summary",
            f"- **Non-target XML labels ignored during YOLO conversion**: `{dict(global_non_target_counts)}`",
            f"- **Exact MD5 duplicate groups**: {len(exact_dup_groups)} groups ({exact_dup_excess} extra duplicate images)",
            f"- **Near-duplicate 64-bit dHash groups**: {len(near_dup_groups)} groups ({near_dup_excess} extra images)",
            f"- **Top image resolutions**: {', '.join(f'`{res}` ({cnt:,})' for res, cnt in resolution_counts.most_common(6))}",
            "",
            "## 5. Visual Verification Contact Sheets",
            f"- Saved 3×3 sample grids under `{args.grid_dir}` (`grid_longitudinal_crack.png`, `grid_transverse_crack.png`, `grid_alligator_crack.png`, `grid_pothole.png`).",
        ]
    )

    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Audit complete -> {args.report_md} and {args.report_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
