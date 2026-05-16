from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.engine.inference import CTNoduleInferenceService
from src.utils.results import compare_prediction_results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/inference/demo.yml")
    parser.add_argument("--manifest", default="data/interim/benchmark/lidc_benchmark_manifest.example.csv")
    parser.add_argument("--limit", type=int, default=1)
    args = parser.parse_args()
    service = CTNoduleInferenceService.from_config(args.config)
    comparisons = []
    with Path(args.manifest).open("r", newline="", encoding="utf-8") as f:
        for index, row in enumerate(csv.DictReader(f)):
            if index >= args.limit:
                break
            demo_result = service.diagnose(row["input_path"]).to_dict()
            benchmark_result = service.diagnose(row["input_path"]).to_dict()
            comparisons.append(compare_prediction_results(demo_result, benchmark_result))
    summary = {"comparison_count": len(comparisons), "matches": all(item["matches"] for item in comparisons)}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["matches"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
