from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocess.lidc_roi import preprocess_lidc_rois
from src.reports.writers import write_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/preprocess/lidc_roi.yml")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default="artifacts/reports/preprocess_summary.json")
    args = parser.parse_args()
    summary = preprocess_lidc_rois(args.config, limit=args.limit)
    write_json(args.output, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
