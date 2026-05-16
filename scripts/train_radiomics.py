from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.radiomics_baseline import train_radiomics_baseline


def main() -> int:
    parser = argparse.ArgumentParser(description="Train or dry-run the radiomics LogisticRegression baseline.")
    parser.add_argument("--config", default="configs/train/radiomics_logreg.yml")
    parser.add_argument("--output", default="artifacts/reports/radiomics_baseline.json")
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    training_overrides = {}
    if args.fold is not None:
        training_overrides["fold"] = args.fold
    report = train_radiomics_baseline(args.config, args.output, dry_run=args.dry_run, overrides={"training": training_overrides})
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] in {"completed", "dry_run"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
