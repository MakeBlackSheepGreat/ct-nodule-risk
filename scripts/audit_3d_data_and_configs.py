from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reports.three_d_audit import write_3d_audit_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit 3D ROI spacing, ROI coverage, labels, folds, and config risk.")
    parser.add_argument("--output", default="artifacts/reports/three_d_data_config_audit.json")
    args = parser.parse_args()
    report = write_3d_audit_report(args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
