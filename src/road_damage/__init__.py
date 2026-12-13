"""Road damage detection package with canonical RDD2022 label contracts."""

from __future__ import annotations

CANONICAL_CLASSES: tuple[str, ...] = (
    "longitudinal_crack",
    "transverse_crack",
    "alligator_crack",
    "pothole",
)

CLASS_ID_TO_NAME: dict[int, str] = {idx: name for idx, name in enumerate(CANONICAL_CLASSES)}
CLASS_NAME_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CANONICAL_CLASSES)}

# RDD2022 PASCAL VOC object names mapped to canonical zero-indexed YOLO class IDs.
RDD_LABEL_TO_CLASS_ID: dict[str, int] = {
    "D00": 0,
    "D10": 1,
    "D20": 2,
    "D40": 3,
}

RDD_LABEL_TO_CLASS_NAME: dict[str, str] = {
    rdd_code: CLASS_ID_TO_NAME[class_id]
    for rdd_code, class_id in RDD_LABEL_TO_CLASS_ID.items()
}

__all__ = [
    "CANONICAL_CLASSES",
    "CLASS_ID_TO_NAME",
    "CLASS_NAME_TO_ID",
    "RDD_LABEL_TO_CLASS_ID",
    "RDD_LABEL_TO_CLASS_NAME",
]
