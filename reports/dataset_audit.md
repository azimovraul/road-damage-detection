# RDD2022 Dataset Audit Report

## 1. Scope & Official Split Verification
- **Selected subset**: Czech, China_MotorBike, India
- **Total labeled `train/` images audited**: **12,512**
- **Total official `test/` images**: **3,168** (public XML annotations: **0** — confirmed unlabeled)
- **Total canonical damage instances (`D00`, `D10`, `D20`, `D40`)**: **13,226**

## 2. Country Breakdown
| Country | Train Images | Official Test (Unlabeled) | Background / No-target | Corrupt | Missing XML | OOB Boxes | Invalid Boxes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Czech | 2,829 | 709 | 1,757 | 0 | 0 | 0 | 0 |
| China_MotorBike | 1,977 | 500 | 43 | 0 | 0 | 0 | 0 |
| India | 7,706 | 1,959 | 4,483 | 0 | 0 | 0 | 0 |
| **Total** | **12,512** | **3,168** | **6,283** | **0** | **0** | **0** | **0** |

## 3. Class Distribution & Box Area Statistics
| Class ID | Class Name | RDD2022 Code | Instances | Share | Median Box Area (% img) | P95 Box Area (% img) |
|---:|---|---|---:|---:|---:|---:|
| 0 | `longitudinal_crack` | `D00` | 5,221 | 39.5% | 2.212% | 20.079% |
| 1 | `transverse_crack` | `D10` | 1,563 | 11.8% | 1.867% | 16.361% |
| 2 | `alligator_crack` | `D20` | 2,823 | 21.3% | 9.692% | 40.719% |
| 3 | `pothole` | `D40` | 3,619 | 27.4% | 0.760% | 10.238% |

## 4. Non-target Labels, Duplicates & Resolution Summary
- **Non-target XML labels ignored during YOLO conversion**: `{'Repair': 277, 'D44': 1062, 'D01': 179, 'D11': 45, 'D50': 28, 'D43': 57, 'D0w0': 1}`
- **Exact MD5 duplicate groups**: 0 groups (0 extra duplicate images)
- **Near-duplicate 64-bit dHash groups**: 20 groups (28 extra images)
- **Top image resolutions**: `720x720` (7,706), `600x600` (2,829), `512x512` (1,977)

## 5. Visual Verification Contact Sheets
- Saved 3×3 sample grids under `runs\audit\grids` (`grid_longitudinal_crack.png`, `grid_transverse_crack.png`, `grid_alligator_crack.png`, `grid_pothole.png`).
