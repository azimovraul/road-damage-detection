"""Idempotent, leak-resistant RDD2022 PASCAL VOC -> YOLO dataset converter."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageOps
import yaml

from road_damage import CANONICAL_CLASSES, CLASS_ID_TO_NAME, RDD_LABEL_TO_CLASS_ID
from road_damage.visualization import CLASS_COLORS_BGR

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass(frozen=True, slots=True)
class ImageRecord:
    country: str
    image_path: Path
    xml_path: Path
    width: int
    height: int
    md5: str
    yolo_boxes: tuple[tuple[int, float, float, float, float], ...]
    dominant_class: str


def natural_sort_key(path: Path) -> tuple:
    parts = re.split(r"(\d+)", path.stem)
    return tuple(int(p) if p.isdigit() else p.lower() for p in parts) + (path.suffix.lower(),)


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def convert_voc_boxes_to_yolo(
    xml_path: Path,
    img_w: int,
    img_h: int,
) -> tuple[tuple[tuple[int, float, float, float, float], ...], int, int]:
    """Convert PASCAL VOC XML objects to normalized YOLO lines; returns (boxes, dropped_invalid, ignored_other)."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    boxes: list[tuple[int, float, float, float, float]] = []
    dropped_invalid = 0
    ignored_other = 0

    for obj in root.findall("object"):
        raw_name = (obj.findtext("name") or "").strip()
        if raw_name not in RDD_LABEL_TO_CLASS_ID:
            ignored_other += 1
            continue
        bnd = obj.find("bndbox")
        if bnd is None:
            dropped_invalid += 1
            continue

        xmin = max(0.0, min(float(img_w), float(bnd.findtext("xmin", "0"))))
        ymin = max(0.0, min(float(img_h), float(bnd.findtext("ymin", "0"))))
        xmax = max(0.0, min(float(img_w), float(bnd.findtext("xmax", "0"))))
        ymax = max(0.0, min(float(img_h), float(bnd.findtext("ymax", "0"))))

        bw = xmax - xmin
        bh = ymax - ymin
        if bw <= 0.0 or bh <= 0.0:
            dropped_invalid += 1
            continue

        cx = max(0.0, min(1.0, (xmin + xmax) / (2.0 * img_w)))
        cy = max(0.0, min(1.0, (ymin + ymax) / (2.0 * img_h)))
        nw = max(0.0, min(1.0, bw / float(img_w)))
        nh = max(0.0, min(1.0, bh / float(img_h)))
        if nw <= 0.0 or nh <= 0.0:
            dropped_invalid += 1
            continue

        boxes.append((RDD_LABEL_TO_CLASS_ID[raw_name], cx, cy, nw, nh))

    return tuple(boxes), dropped_invalid, ignored_other


def assign_stratified_blocks(
    records: list[ImageRecord],
    block_size: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[ImageRecord]]:
    """Group sequential per-country records into blocks and stratify blocks into train/val/test."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    by_country: dict[str, list[ImageRecord]] = defaultdict(list)
    for rec in records:
        by_country[rec.country].append(rec)

    blocks_by_stratum: dict[tuple[str, str], list[list[ImageRecord]]] = defaultdict(list)
    for country in sorted(by_country):
        country_recs = sorted(by_country[country], key=lambda r: natural_sort_key(r.image_path))
        for start in range(0, len(country_recs), block_size):
            block = country_recs[start : start + block_size]
            cls_counter = Counter(b[0] for rec in block for b in rec.yolo_boxes)
            if cls_counter:
                # Prefer rarer classes slightly for stratification stability, otherwise most frequent
                dom = CLASS_ID_TO_NAME[cls_counter.most_common(1)[0][0]]
            else:
                dom = "background"
            blocks_by_stratum[(country, dom)].append(block)

    rng = random.Random(seed)
    splits: dict[str, list[ImageRecord]] = {"train": [], "val": [], "test": []}

    for stratum in sorted(blocks_by_stratum):
        blocks = list(blocks_by_stratum[stratum])
        rng.shuffle(blocks)
        n = len(blocks)
        if n == 1:
            splits["train"].extend(blocks[0])
            continue
        if n == 2:
            splits["train"].extend(blocks[0])
            splits["val"].extend(blocks[1])
            continue

        n_test = max(1, int(round(n * test_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        while n_test + n_val >= n:
            if n_val >= n_test and n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                break
        n_train = n - n_val - n_test

        for b in blocks[:n_train]:
            splits["train"].extend(b)
        for b in blocks[n_train : n_train + n_val]:
            splits["val"].extend(b)
        for b in blocks[n_train + n_val :]:
            splits["test"].extend(b)

    for split_name in splits:
        splits[split_name].sort(key=lambda r: (r.country, natural_sort_key(r.image_path)))
    return splits


def link_or_copy(src: Path, dst: Path) -> None:
    """Create a hardlink on same volume to save disk space, falling back to copy2."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def render_yolo_verification_grid(
    records: list[ImageRecord],
    yolo_dir: Path,
    out_path: Path,
    seed: int,
) -> None:
    """Read back converted YOLO labels from disk and draw them to verify conversion accuracy."""
    labeled = [r for r in records if r.yolo_boxes]
    if not labeled:
        return
    rng = random.Random(seed)
    sample = rng.sample(labeled, min(9, len(labeled)))

    cols, rows, cell_w, cell_h = 3, 3, 420, 320
    grid = np.full((rows * cell_h + 40, cols * cell_w, 3), 24, dtype=np.uint8)
    cv2.putText(
        grid,
        "Converted YOLO Verification (labels read back from .txt)",
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )

    for idx, rec in enumerate(sample):
        r, c = divmod(idx, cols)
        y0 = 40 + r * cell_h
        x0 = c * cell_w
        img_file = yolo_dir / "images" / rec.country / rec.image_path.name
        lbl_file = yolo_dir / "labels" / rec.country / f"{rec.image_path.stem}.txt"

        bgr = cv2.imread(str(img_file))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        scale = min((cell_w - 8) / w, (cell_h - 28) / h)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)

        for line in lbl_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cid_s, cx_s, cy_s, bw_s, bh_s = line.split()
            cid = int(cid_s)
            cx, cy, bw, bh = float(cx_s) * nw, float(cy_s) * nh, float(bw_s) * nw, float(bh_s) * nh
            bx1 = int(round(cx - bw / 2))
            by1 = int(round(cy - bh / 2))
            bx2 = int(round(cx + bw / 2))
            by2 = int(round(cy + bh / 2))
            color = CLASS_COLORS_BGR.get(cid, (200, 200, 200))
            cv2.rectangle(resized, (bx1, by1), (bx2, by2), color, 2)
            cv2.putText(
                resized,
                CLASS_ID_TO_NAME[cid],
                (max(2, bx1), max(14, by1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                1,
                cv2.LINE_AA,
            )

        grid[y0 + 24 : y0 + 24 + nh, x0 + 4 : x0 + 4 + nw] = resized
        cv2.putText(
            grid,
            f"{rec.country}/{rec.image_path.name}"[:46],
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
    parser = argparse.ArgumentParser(description="Convert RDD2022 PASCAL VOC data to YOLO splits.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/RDD2022"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/yolo"))
    parser.add_argument("--dataset-yaml", type=Path, default=Path("configs/dataset.yaml"))
    parser.add_argument("--countries", nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--block-size", type=int, default=25)
    parser.add_argument("--train-ratio", type=float, default=0.75)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--verify-grid", type=Path, default=Path("runs/audit/grids/converted_yolo_sample.png"))
    args = parser.parse_args()

    countries = args.countries or sorted(
        d.name for d in args.raw_dir.iterdir() if d.is_dir() and (d / "train").exists()
    )

    records: list[ImageRecord] = []
    seen_md5s: dict[str, str] = {}
    duplicates_removed = 0
    corrupt_skipped = 0
    missing_xml_skipped = 0
    total_dropped_invalid = 0
    total_ignored_other = 0

    for country in countries:
        img_dir = args.raw_dir / country / "train" / "images"
        xml_dir = args.raw_dir / country / "train" / "annotations" / "xmls"
        if not img_dir.exists():
            raise FileNotFoundError(f"Missing directory: {img_dir}")

        for img_path in sorted(img_dir.iterdir(), key=natural_sort_key):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            xml_path = xml_dir / f"{img_path.stem}.xml"
            if not xml_path.exists():
                missing_xml_skipped += 1
                continue

            try:
                with Image.open(img_path) as im:
                    im = ImageOps.exif_transpose(im)
                    w, h = im.size
                    im.verify()
            except Exception:
                corrupt_skipped += 1
                continue

            if w <= 0 or h <= 0:
                corrupt_skipped += 1
                continue

            md5 = compute_md5(img_path)
            if md5 in seen_md5s:
                duplicates_removed += 1
                continue
            seen_md5s[md5] = f"{country}/{img_path.name}"

            boxes, dropped_invalid, ignored_other = convert_voc_boxes_to_yolo(xml_path, w, h)
            total_dropped_invalid += dropped_invalid
            total_ignored_other += ignored_other

            if boxes:
                dom_cid = Counter(b[0] for b in boxes).most_common(1)[0][0]
                dom = CLASS_ID_TO_NAME[dom_cid]
            else:
                dom = "background"

            records.append(
                ImageRecord(
                    country=country,
                    image_path=img_path,
                    xml_path=xml_path,
                    width=w,
                    height=h,
                    md5=md5,
                    yolo_boxes=boxes,
                    dominant_class=dom,
                )
            )

    splits = assign_stratified_blocks(
        records=records,
        block_size=args.block_size,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    # Rebuild YOLO directory cleanly for idempotency.
    images_root = args.output_dir / "images"
    labels_root = args.output_dir / "labels"
    for sub in (images_root, labels_root):
        if sub.exists():
            shutil.rmtree(sub)
        sub.mkdir(parents=True, exist_ok=True)
    for cache_file in args.output_dir.glob("*.cache"):
        cache_file.unlink()

    manifest_summary: dict[str, dict] = {}
    split_filenames: dict[str, set[str]] = {}
    split_md5s: dict[str, set[str]] = {}

    for split_name, split_recs in splits.items():
        manifest_paths: list[str] = []
        cls_counts: Counter[str] = Counter()
        country_counts: Counter[str] = Counter()
        bg_count = 0
        fnames: set[str] = set()
        md5s: set[str] = set()

        for rec in split_recs:
            rel_img = Path("images") / rec.country / rec.image_path.name
            dst_img = args.output_dir / rel_img
            dst_lbl = labels_root / rec.country / f"{rec.image_path.stem}.txt"

            link_or_copy(rec.image_path, dst_img)
            dst_lbl.parent.mkdir(parents=True, exist_ok=True)
            lines = [
                f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
                for cid, cx, cy, bw, bh in rec.yolo_boxes
            ]
            dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

            manifest_paths.append(f"./{rel_img.as_posix()}")
            country_counts[rec.country] += 1
            if not rec.yolo_boxes:
                bg_count += 1
            for cid, *_rest in rec.yolo_boxes:
                cls_counts[CLASS_ID_TO_NAME[cid]] += 1

            fnames.add(f"{rec.country}/{rec.image_path.name}")
            md5s.add(rec.md5)

        (args.output_dir / f"{split_name}.txt").write_text(
            "\n".join(manifest_paths) + "\n", encoding="utf-8"
        )
        split_filenames[split_name] = fnames
        split_md5s[split_name] = md5s
        manifest_summary[split_name] = {
            "images": len(split_recs),
            "background_images": bg_count,
            "instances": sum(cls_counts.values()),
            "by_country": dict(country_counts),
            "by_class": {cname: cls_counts.get(cname, 0) for cname in CANONICAL_CLASSES},
        }

    # Verify strict zero-leakage and class presence across splits.
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for a, b in pairs:
        if split_filenames[a] & split_filenames[b]:
            raise RuntimeError(f"Filename leakage detected between {a} and {b}!")
        if split_md5s[a] & split_md5s[b]:
            raise RuntimeError(f"MD5 hash leakage detected between {a} and {b}!")
    for split_name, summary in manifest_summary.items():
        for cname in CANONICAL_CLASSES:
            if summary["by_class"][cname] == 0:
                raise RuntimeError(f"Class '{cname}' missing in split '{split_name}'!")

    manifest_payload = {
        "version": "1.0",
        "source": "RDD2022 (Figshare 21431547, CC BY 4.0)",
        "countries": countries,
        "seed": args.seed,
        "block_size": args.block_size,
        "ratios": {
            "train": args.train_ratio,
            "val": args.val_ratio,
            "test": args.test_ratio,
        },
        "class_map": {str(cid): name for cid, name in CLASS_ID_TO_NAME.items()},
        "rdd_label_map": RDD_LABEL_TO_CLASS_ID,
        "cleaning": {
            "duplicates_removed_md5": duplicates_removed,
            "corrupt_skipped": corrupt_skipped,
            "missing_xml_skipped": missing_xml_skipped,
            "dropped_invalid_boxes": total_dropped_invalid,
            "ignored_non_target_boxes": total_ignored_other,
        },
        "splits": manifest_summary,
        "leakage_checks": {
            "filename_overlap": 0,
            "md5_overlap": 0,
        },
    }
    (args.output_dir / "split_manifest.json").write_text(
        json.dumps(manifest_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if args.dataset_yaml is not None:
        rel_path = os.path.relpath(args.output_dir.resolve(), args.dataset_yaml.resolve().parent)
        yaml_payload = {
            "path": Path(rel_path).as_posix(),
            "train": "train.txt",
            "val": "val.txt",
            "test": "test.txt",
            "names": {int(cid): name for cid, name in CLASS_ID_TO_NAME.items()},
        }
        args.dataset_yaml.parent.mkdir(parents=True, exist_ok=True)
        args.dataset_yaml.write_text(
            yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8"
        )

    if args.verify_grid is not None:
        render_yolo_verification_grid(splits["train"], args.output_dir, args.verify_grid, seed=args.seed)

    print(json.dumps(manifest_payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
