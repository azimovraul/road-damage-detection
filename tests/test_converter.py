"""Unit tests for RDD2022 PASCAL VOC -> YOLO conversion and anti-leakage splitting."""

from __future__ import annotations

import json
from pathlib import Path
import sys

from PIL import Image

# Ensure scripts directory is importable for testing converter functions directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import convert_dataset  # noqa: E402


def _write_voc_sample(
    img_dir: Path,
    xml_dir: Path,
    stem: str,
    width: int,
    height: int,
    color: tuple[int, int, int],
    objects: list[tuple[str, int, int, int, int]],
) -> None:
    img_dir.mkdir(parents=True, exist_ok=True)
    xml_dir.mkdir(parents=True, exist_ok=True)
    img_path = img_dir / f"{stem}.jpg"
    Image.new("RGB", (width, height), color=color).save(img_path)

    obj_xml = "\n".join(
        f"""  <object>
    <name>{name}</name>
    <bndbox>
      <xmin>{x1}</xmin>
      <ymin>{y1}</ymin>
      <xmax>{x2}</xmax>
      <ymax>{y2}</ymax>
    </bndbox>
  </object>"""
        for name, x1, y1, x2, y2 in objects
    )
    xml_content = f"""<annotation>
  <size>
    <width>{width}</width>
    <height>{height}</height>
    <depth>3</depth>
  </size>
{obj_xml}
</annotation>
"""
    (xml_dir / f"{stem}.xml").write_text(xml_content, encoding="utf-8")


def test_convert_voc_boxes_clamps_and_filters_invalid(tmp_path: Path) -> None:
    tmp_xml = tmp_path / "voc_test.xml"
    tmp_xml.write_text(
        """<annotation>
  <object><name>D00</name><bndbox><xmin>-10</xmin><ymin>20</ymin><xmax>110</xmax><ymax>60</ymax></bndbox></object>
  <object><name>D40</name><bndbox><xmin>50</xmin><ymin>50</ymin><xmax>50</xmax><ymax>80</ymax></bndbox></object>
  <object><name>D50</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>30</xmax><ymax>30</ymax></bndbox></object>
</annotation>""",
        encoding="utf-8",
    )
    boxes, dropped_invalid, ignored_other = convert_dataset.convert_voc_boxes_to_yolo(
        tmp_xml, img_w=100, img_h=100
    )
    assert len(boxes) == 1
    assert dropped_invalid == 1
    assert ignored_other == 1
    cid, cx, cy, bw, bh = boxes[0]
    assert cid == 0
    assert cx == 0.5 and cy == 0.4 and bw == 1.0 and bh == 0.4


def test_converter_end_to_end_deduplication_and_idempotency(tmp_path: Path, monkeypatch) -> None:
    raw_dir = tmp_path / "raw" / "RDD2022"
    yolo_dir = tmp_path / "yolo"
    ds_yaml = tmp_path / "dataset.yaml"

    # Create 24 unique samples across 2 countries (3 per country/class stratum) + 1 exact duplicate image
    classes = ["D00", "D10", "D20", "D40"]
    for i in range(24):
        country = "Czech" if i < 12 else "India"
        c_img = raw_dir / country / "train" / "images"
        c_xml = raw_dir / country / "train" / "annotations" / "xmls"
        cls_code = classes[i % 4]
        _write_voc_sample(
            c_img,
            c_xml,
            stem=f"{country}_{i:04d}",
            width=640,
            height=480,
            color=((i * 23 + 7) % 255, (i * 59 + 13) % 255, (i * 97 + 29) % 255),
            objects=[(cls_code, 40, 50, 200, 180)],
        )

    # Exact duplicate of Czech_0000 with a different filename
    dup_img = raw_dir / "Czech" / "train" / "images" / "Czech_9999.jpg"
    dup_img.write_bytes((raw_dir / "Czech" / "train" / "images" / "Czech_0000.jpg").read_bytes())
    (raw_dir / "Czech" / "train" / "annotations" / "xmls" / "Czech_9999.xml").write_text(
        (raw_dir / "Czech" / "train" / "annotations" / "xmls" / "Czech_0000.xml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    argv = [
        "convert_dataset.py",
        "--raw-dir",
        str(raw_dir),
        "--output-dir",
        str(yolo_dir),
        "--dataset-yaml",
        str(ds_yaml),
        "--countries",
        "Czech",
        "India",
        "--block-size",
        "1",
        "--seed",
        "42",
        "--verify-grid",
        str(tmp_path / "grid.png"),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    assert convert_dataset.main() == 0

    manifest = json.loads((yolo_dir / "split_manifest.json").read_text(encoding="utf-8"))
    assert manifest["cleaning"]["duplicates_removed_md5"] == 1
    assert manifest["leakage_checks"] == {"filename_overlap": 0, "md5_overlap": 0}
    total_imgs = sum(s["images"] for s in manifest["splits"].values())
    assert total_imgs == 24

    # Idempotent re-run produces exact same manifests
    first_train = (yolo_dir / "train.txt").read_text(encoding="utf-8")
    monkeypatch.setattr(sys, "argv", argv)
    assert convert_dataset.main() == 0
    assert (yolo_dir / "train.txt").read_text(encoding="utf-8") == first_train
