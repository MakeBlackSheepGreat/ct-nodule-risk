from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.inventory import inspect_dataset_roots
from src.reports.writers import write_json, write_markdown


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect local CT dataset roots.")
    parser.add_argument("--config", default="configs/paths.example.yml")
    args = parser.parse_args()
    report = inspect_dataset_roots(args.config)
    write_json("artifacts/reports/data_inventory.json", report)
    lines = []
    for name, info in report["datasets"].items():
        lines.append(f"- {name}: exists={info['exists']} role={info['role']} counts={info['counts']}")
    write_markdown("artifacts/reports/data_inventory.md", "Data Inventory", {"Datasets": "\n".join(lines)})
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
