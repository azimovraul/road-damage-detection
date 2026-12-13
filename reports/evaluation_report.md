# Model Evaluation Report (`test` split)

- **Weights**: `artifacts\models\yolov8n_rdd2022_best.pt`
- **Dataset config**: `configs\dataset.yaml` (split: `test`, images: 1275)
- **Input resolution**: `640x640`
- **Note**: Official RDD2022 `test/` has no public annotations; `test` is the leak-free hold-out split from labeled data.

## Overall Metrics (Ultralytics `val`)
| Metric | Value |
|---|---:|
| `mAP@0.5` | **0.6611** |
| `mAP@0.5:0.95` | **0.3416** |
| Precision | 0.6999 |
| Recall | 0.5890 |
| F1 | 0.6397 |

## Per-Class Metrics (Ultralytics `val`)
| Class | Precision | Recall | F1 | AP@0.5 | AP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|
| `longitudinal_crack` | 0.6734 | 0.5882 | 0.6280 | 0.6543 | 0.3709 |
| `transverse_crack` | 0.8200 | 0.7135 | 0.7630 | 0.7859 | 0.4312 |
| `alligator_crack` | 0.7261 | 0.6846 | 0.7047 | 0.7433 | 0.3839 |
| `pothole` | 0.5802 | 0.3698 | 0.4517 | 0.4608 | 0.1803 |

## Operating-Point Error Analysis (`conf=0.25`, `iou=0.45`, IoU match `>= 0.5`)
| Class | GT Instances | TP | FP | FN | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| `longitudinal_crack` | 510 | 302 | 159 | 208 | 0.6551 | 0.5922 |
| `transverse_crack` | 171 | 123 | 31 | 48 | 0.7987 | 0.7193 |
| `alligator_crack` | 298 | 204 | 87 | 94 | 0.7010 | 0.6846 |
| `pothole` | 340 | 133 | 89 | 207 | 0.5991 | 0.3912 |

## Saved Plots & Error Examples
- Confusion Matrix: `reports\eval_test\confusion_matrix_normalized.png`
- PR Curve: `reports\eval_test\BoxPR_curve.png`
- FP/FN visual comparisons (6): `reports\eval_test\errors`
