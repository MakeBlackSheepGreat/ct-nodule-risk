from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.splits import make_patient_folds, read_csv_rows, write_split_csv
from src.reports.writers import write_json


def main() -> int:
    parser = argparse.ArgumentParser(description="Create patient-level K-fold split assignments.")
    parser.add_argument("--annotations", default="data/interim/annotations/lidc_nodules.csv")
    parser.add_argument("--output", default="data/interim/splits/lidc_patient_5fold.csv")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = read_csv_rows(args.annotations)
    split_rows, summary = make_patient_folds(rows, folds=args.folds, seed=args.seed)
    write_split_csv(args.output, split_rows)
    summary["output_csv"] = args.output
    write_json("artifacts/reports/split_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
