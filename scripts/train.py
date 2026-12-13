"""Reproducible YOLOv8 training script with metadata logging and artifact export."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil

import torch
import ultralytics
from ultralytics import YOLO
import yaml


def resolve_unique_run_name(project_dir: Path, base_name: str) -> str:
    """Ensure existing experiment directories are never overwritten."""
    candidate = base_name
    suffix = 2
    while (project_dir / candidate / "weights" / "best.pt").exists() or (project_dir / candidate).exists():
        candidate = f"{base_name}_run{suffix}"
        suffix += 1
    return candidate


def main() -> int:
    parser = argparse.ArgumentParser(description="Train YOLOv8 baseline from configs/train.yaml.")
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument(
        "--export-best",
        type=Path,
        default=Path("artifacts/models/yolov8n_rdd2022_best.pt"),
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--name", type=str, default=None)
    args = parser.parse_args()

    # Keep Ultralytics config/cache strictly inside project .cache on D:
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".cache/ultralytics").resolve()))

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.batch is not None:
        cfg["batch"] = args.batch
    if args.workers is not None:
        cfg["workers"] = args.workers
    if args.name is not None:
        cfg["name"] = args.name

    project_dir = Path(cfg.get("project", "runs/train"))
    run_name = resolve_unique_run_name(project_dir, str(cfg.get("name", "yolov8n_rdd2022_baseline")))
    cfg["project"] = str(project_dir.resolve())
    cfg["name"] = run_name

    dataset_cfg_path = Path(cfg["data"])
    dataset_cfg = yaml.safe_load(dataset_cfg_path.read_text(encoding="utf-8"))

    model_weights = cfg.pop("model")
    start_utc = datetime.now(timezone.utc).isoformat()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    print(f"Starting training run '{run_name}' on {gpu_name} (CUDA available={torch.cuda.is_available()})")
    model = YOLO(model_weights)
    results = model.train(exist_ok=False, **cfg)

    save_dir = Path(getattr(results, "save_dir", project_dir / run_name))
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Training completed without producing {best_pt}")

    args.export_best.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, args.export_best)

    metadata = {
        "run_name": run_name,
        "save_dir": str(save_dir),
        "exported_best_pt": str(args.export_best),
        "start_utc": start_utc,
        "end_utc": datetime.now(timezone.utc).isoformat(),
        "train_config": {"model": model_weights, **cfg},
        "dataset_config": dataset_cfg,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "gpu_name": gpu_name,
            "ultralytics": ultralytics.__version__,
        },
    }
    (save_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Training complete. Best weights copied to {args.export_best}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
