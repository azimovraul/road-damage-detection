# Model Card: Road Damage Detector (`yolov8n-rdd2022`)

## 1. Model Overview

- **Model name**: `yolov8n-rdd2022` (baseline `v0.1.0`)
- **Task**: Single-image road pavement damage object detection (4 canonical classes)
- **Architecture**: YOLOv8n (`129` layers, `3,011,628` parameters; `73` fused layers, `8.6` GFLOPs at `640x640`) initialized from COCO-pretrained `yolov8n.pt` (`349/355` transferred parameter tensors)
- **Deployment format**: FP32 ONNX (`opset=17`, `nms=False`, fixed input `[1, 3, 640, 640]`, output `[1, 8, 8400]`, `12.184 MB`) via ONNX Runtime `CPUExecutionProvider`, with PyTorch `.pt` (`6.207 MB`) retained for training/validation

## 2. Canonical Classes

| Class ID | Canonical Name | RDD2022 XML Code | Description |
|---:|---|---|---|
| `0` | `longitudinal_crack` | `D00` | Longitudinal crack along lane or wheel path |
| `1` | `transverse_crack` | `D10` | Transverse crack across lane |
| `2` | `alligator_crack` | `D20` | Interconnected fatigue / crocodile cracking |
| `3` | `pothole` | `D40` | Localized pavement depression / pothole |

Non-target labels present in raw RDD2022 XMLs (`D44`, `Repair`, `D01`, `D11`, `D43`, `D50`, `D0w0`, `1,649` instances total in the selected subset) were logged during audit and excluded during YOLO conversion.

## 3. Dataset, Splits & Anti-Leakage Methodology

- **Source**: RDD2022 — Multi-national Road Damage Dataset released through CRDDC'2022 ([Figshare DOI: 10.6084/m9.figshare.21431547.v1](https://doi.org/10.6084/m9.figshare.21431547.v1)), licensed under **CC BY 4.0**.
- **Selected subset**: 3 street-level countries — `Czech`, `China_MotorBike`, and `India`:
  - **Labeled `train/` images**: `12,512` (`Czech`: `2,829`, `China_MotorBike`: `1,977`, `India`: `7,706`), containing `13,226` canonical instances and `6,283` background/negative images (`0` corrupt images, `0` missing XMLs, `0` exact MD5 duplicates).
  - **Official `test/` images**: `3,168` images (`0` public XML annotations — verified unlabeled).
- **Split construction**: Because official `test/` has no public ground truth, the `12,512` labeled images were partitioned deterministically (`seed=42`) into contiguous per-country sequence blocks (`block_size=25`) stratified by country and dominant class into:
  - `train`: **9,337** images (`4,724` background, `9,826` instances)
  - `val`: **1,900** images (`934` background, `2,081` instances)
  - `test` (hold-out): **1,275** images (`625` background, `1,319` instances)
- **Leakage checks**: `0` filename overlap and `0` MD5 hash overlap across `train`/`val`/`test`. All 4 classes appear in all 3 splits.

## 4. Training Configuration & Environment

- **Hardware**: Intel Core i7-11700F (16 threads, 31.88 GB RAM), NVIDIA GeForce GTX 1660 Ti (6 GB VRAM)
- **Software**: Python `3.11.9`, PyTorch `2.6.0+cu124`, Ultralytics `8.4.236`, ONNX `1.23.2`, ONNX Runtime `1.32.0`
- **Hyperparameters**: `imgsz=640`, `epochs=50`, `patience=15`, `batch=16`, `amp=false`, `seed=42`, `deterministic=true`, `fliplr=0.5`, `flipud=0.0`, `mosaic=0.8` (`close_mosaic=10`), `translate=0.1`, `scale=0.3`, `hsv_h=0.015`, `hsv_s=0.5`, `hsv_v=0.35`.

## 5. Measured Evaluation Results

### Validation (`val`: 1,900 images, 2,081 instances)

| Scope | Precision | Recall | F1 | `mAP@0.5` | `mAP@0.5:0.95` |
|---|---:|---:|---:|---:|---:|
| **All classes** | 0.7146 | 0.5807 | 0.6407 | **0.6480** | **0.3460** |
| `longitudinal_crack` | 0.7148 | 0.6435 | 0.6773 | 0.6937 | 0.3910 |
| `transverse_crack` | 0.7555 | 0.6714 | 0.7109 | 0.7416 | 0.4156 |
| `alligator_crack` | 0.7222 | 0.6508 | 0.6846 | 0.7058 | 0.4023 |
| `pothole` | 0.6660 | 0.3571 | 0.4649 | 0.4510 | 0.1750 |

### Hold-out Test (`test`: 1,275 images, 1,319 instances)

| Scope | Precision | Recall | F1 | `mAP@0.5` | `mAP@0.5:0.95` |
|---|---:|---:|---:|---:|---:|
| **All classes** | 0.6999 | 0.5890 | 0.6397 | **0.6611** | **0.3416** |
| `longitudinal_crack` | 0.6734 | 0.5882 | 0.6280 | 0.6543 | 0.3709 |
| `transverse_crack` | 0.8200 | 0.7135 | 0.7630 | 0.7859 | 0.4312 |
| `alligator_crack` | 0.7261 | 0.6846 | 0.7047 | 0.7433 | 0.3839 |
| `pothole` | 0.5802 | 0.3698 | 0.4517 | 0.4608 | 0.1803 |

### Operating-Point FP/FN Error Analysis (`test`, `conf=0.25`, `iou=0.45`, IoU match `>= 0.5`)

- `longitudinal_crack`: GT `510` -> TP `302`, FP `159`, FN `208` (`P=0.6551`, `R=0.5922`)
- `transverse_crack`: GT `171` -> TP `123`, FP `31`, FN `48` (`P=0.7987`, `R=0.7193`)
- `alligator_crack`: GT `298` -> TP `204`, FP `87`, FN `94` (`P=0.7010`, `R=0.6846`)
- `pothole`: GT `340` -> TP `133`, FP `89`, FN `207` (`P=0.5991`, `R=0.3912`)

## 6. ONNX Parity & Latency Benchmark (`640x640` FP32)

- **Parity (`25` test images, `conf=0.25`, `iou=0.45`)**:
  - Raw tensor `max_abs_diff = 0.00280762`, `mean_abs_diff = 0.00001284`
  - Detection count match: `25/25` (`67/67` detections), `mean_matched_iou = 1.0`, `max_matched_conf_delta = 0.000002`
- **Latency (`warmup=10`, `runs=50`)**:
  - `onnx_cpu` (i7-11700F, 16 threads): **35.56 ms** mean, **34.78 ms** P50, **42.41 ms** P95 (**28.12 FPS** E2E; forward P50 **29.24 ms**)
  - `pytorch_cpu`: **64.47 ms** mean, **63.85 ms** P50, **75.24 ms** P95 (**15.51 FPS** E2E)
  - `pytorch_gpu` (GTX 1660 Ti): **11.77 ms** mean, **11.82 ms** P50, **12.31 ms** P95 (**84.99 FPS** E2E; forward P50 **7.60 ms**)

## 7. Known Limitations & Error Modes

1. **Lower recall on small / clustered potholes (`R=0.3698` on `test`)**: `pothole` median box area in the dataset is only `0.760%` of image area. Visual error inspection (`reports/eval_test/errors/fn_1_India_001722.png`) shows that dense clusters of adjacent potholes are sometimes merged into a single broad prediction box, lowering IoU below `0.5` against individual ground-truth boxes.
2. **Camera-angle ambiguity on crack orientation**: In downward-angled motorbike views (`China_MotorBike`), cracks oriented horizontally across the frame can be annotated as longitudinal (`D00`) relative to road direction while visually resembling transverse cracks (`reports/eval_test/errors/fp_1_China_MotorBike_000909.png`).
3. **Background texture false positives**: In the normalized confusion matrix (`reports/eval_test/confusion_matrix_normalized.png`), background false detections are concentrated in `longitudinal_crack` (`0.36` of background FPs) and `pothole` (`0.35` of background FPs), typically driven by shadows, tar seams, or road repairs.
4. **Geographic scope**: Trained on `Czech`, `China_MotorBike`, and `India` only (`Japan`, `Norway`, `United_States`, and `China_Drone` were excluded in this baseline). Generalization to snow-covered roads or aerial drone imagery is untested.

## 8. Licensing & Ethics

- **Dataset**: RDD2022 is distributed under **CC BY 4.0** (citation of Arya et al., *Geoscience Data Journal* / *CRDDC'2022* required).
- **Training & model code**: Ultralytics YOLOv8 is licensed under **AGPL-3.0** for open-source use; closed-source or commercial deployment requires verifying terms or obtaining an Ultralytics enterprise license ([ultralytics.com/license](https://www.ultralytics.com/license)).
