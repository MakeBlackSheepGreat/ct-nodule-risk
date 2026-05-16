from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.roi_3d_classifier_training import train_3d_roi_classifier, write_3d_training_plan


def main() -> int:
    parser = argparse.ArgumentParser(description="Train or dry-run the 3D ROI classification baseline.")
    parser.add_argument("--config", default="configs/train/roi_3d_monai_resnet18.yml")
    parser.add_argument("--output", default="artifacts/reports/roi_3d_classifier_training_plan.json")
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--dry-run", action="store_true", default=False)
    args = parser.parse_args()
    training_overrides = {}
    if args.fold is not None:
        training_overrides["fold"] = args.fold
    if args.epochs is not None:
        training_overrides["epochs"] = args.epochs
    if args.batch_size is not None:
        training_overrides["batch_size"] = args.batch_size
    if args.learning_rate is not None:
        training_overrides["learning_rate"] = args.learning_rate
    if args.no_amp:
        training_overrides["amp"] = False

    if args.dry_run:
        plan = write_3d_training_plan(args.config, args.output, dry_run=True)
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    report = train_3d_roi_classifier(args.config, args.output, overrides={"training": training_overrides})
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
