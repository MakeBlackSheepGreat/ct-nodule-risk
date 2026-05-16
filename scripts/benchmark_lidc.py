from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.engine.benchmark import evaluate_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Run batch CT nodule risk benchmark.")
    parser.add_argument("--config", default="configs/inference/demo.yml")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", default="artifacts/reports/lidc_benchmark.json")
    args = parser.parse_args()
    report = evaluate_manifest(args.config, args.manifest, args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
