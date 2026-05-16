from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.lidc_annotations import (
    extract_lidc_annotations,
    summarize_annotations,
    write_annotations_csv,
)
from src.reports.writers import write_json, write_markdown
from src.utils.config import load_yaml


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract LIDC-IDRI XML nodule annotations into a de-identified CSV.")
    parser.add_argument("--config", default="configs/data/lidc_roi.yml")
    parser.add_argument("--xml-root")
    parser.add_argument("--metadata-csv")
    parser.add_argument("--output")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    config = load_yaml(args.config)
    dataset = config.get("dataset", {})
    xml_root = args.xml_root or dataset.get("xml_root", "LIDC-IDRI/tcia-lidc-xml")
    metadata_csv = args.metadata_csv or dataset.get("metadata_csv", "LIDC-IDRI/metadata/metadata.csv")
    output = args.output or "data/interim/annotations/lidc_nodules.csv"
    rows = extract_lidc_annotations(xml_root, metadata_csv, limit=args.limit, root_dir=Path.cwd())
    write_annotations_csv(output, rows)
    summary = summarize_annotations(rows) | {"output_csv": output}
    write_json("artifacts/reports/lidc_annotation_summary.json", summary)
    write_markdown(
        "artifacts/reports/lidc_annotation_summary.md",
        "LIDC Annotation Summary",
        {
            "Summary": "\n".join(f"- {key}: {value}" for key, value in summary.items()),
            "Label Strategy": "LIDC malignancy 1-2 -> binary 0, 4-5 -> binary 1, 3/missing preserved as uncertain.",
        },
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
