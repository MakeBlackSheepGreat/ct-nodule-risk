from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocess.lndb_roi import preprocess_lndb_labeled_rois
from src.reports.writers import write_json, write_markdown


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess labeled LNDb nodules into 2.5D ROI npz files.")
    parser.add_argument("--config", default="configs/preprocess/lndb_roi.yml")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    summary = preprocess_lndb_labeled_rois(args.config, limit=args.limit)
    write_json("artifacts/reports/lndb_labeled_roi_preprocess_summary.json", summary)
    write_markdown(
        "artifacts/reports/lndb_labeled_roi_preprocess_summary.md",
        "LDNb Labeled ROI Preprocess Summary",
        {
            "Summary": "\n".join(f"- {key}: {value}" for key, value in summary.items()),
            "Boundary": "LDNb ROI outputs are external frozen evaluation inputs and must not be used in training.",
        },
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
