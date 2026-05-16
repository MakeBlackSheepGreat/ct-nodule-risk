from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.lidc_roi_volume_dataset import assemble_from_config
from src.reports.writers import write_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data/lidc_roi_3d.yml")
    parser.add_argument("--output", default="artifacts/reports/roi_volume_dataset_summary.json")
    args = parser.parse_args()
    summary = assemble_from_config(args.config)
    write_json(args.output, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
