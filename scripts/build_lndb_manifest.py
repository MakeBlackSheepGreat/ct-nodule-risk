from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.lndb_manifest import (
    build_lndb_labeled_manifest,
    build_lndb_test_manifest,
    summarize_lndb_labeled_manifest,
    summarize_lndb_manifest,
    write_lndb_labeled_manifest,
    write_lndb_manifest,
)
from src.reports.writers import write_json, write_markdown


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a frozen LDNb external-test manifest.")
    parser.add_argument("--root", default="LDNb")
    parser.add_argument("--source-csv", default=None)
    parser.add_argument("--output", default="data/interim/benchmark/lndb_test_manifest.csv")
    parser.add_argument("--labeled", action="store_true", help="Build a labeled external-style manifest from LNDb train/allNods annotations.")
    parser.add_argument("--label-field", default="Malignancy")
    parser.add_argument("--include-uncertain", action="store_true")
    args = parser.parse_args()

    if args.labeled:
        rows = build_lndb_labeled_manifest(
            args.root,
            args.source_csv,
            label_field=args.label_field,
            include_uncertain=args.include_uncertain,
        )
        write_lndb_labeled_manifest(args.output, rows)
        summary = summarize_lndb_labeled_manifest(rows) | {"output_csv": args.output}
        report_stem = "lndb_labeled_manifest_summary"
        title = "LDNb Labeled Manifest Summary"
        boundary = (
            "LDNb labeled rows are external frozen robustness inputs. They must not be used for "
            "training, threshold selection, or ensemble-weight selection. Full CT direct risk grading "
            "remains blocked until ROI/candidate preprocessing succeeds."
        )
    else:
        rows = build_lndb_test_manifest(args.root, args.source_csv)
        write_lndb_manifest(args.output, rows)
        summary = summarize_lndb_manifest(rows) | {"output_csv": args.output}
        report_stem = "lndb_manifest_summary"
        title = "LDNb Manifest Summary"
        boundary = "LDNb full CT volumes are external frozen inputs and are blocked from direct risk grading until candidate localization is validated."
    write_json(f"artifacts/reports/{report_stem}.json", summary)
    write_markdown(
        f"artifacts/reports/{report_stem}.md",
        title,
        {
            "Summary": "\n".join(f"- {key}: {value}" for key, value in summary.items()),
            "Safety Boundary": boundary,
        },
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
