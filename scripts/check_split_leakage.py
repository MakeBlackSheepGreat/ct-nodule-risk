from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.leakage import check_split_file


def main() -> int:
    parser = argparse.ArgumentParser(description="Check patient-level split leakage.")
    parser.add_argument("--split", default="data/interim/splits/lidc_patient_5fold.csv")
    parser.add_argument("--output", default="artifacts/reports/split_leakage_report.json")
    args = parser.parse_args()

    report = check_split_file(args.split, args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report["leakage_detected"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
