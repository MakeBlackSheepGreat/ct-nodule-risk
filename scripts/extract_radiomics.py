from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.radiomics import extract_from_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract reproducible ROI radiomics-style features.")
    parser.add_argument("--config", default="configs/train/radiomics_logreg.yml")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    summary = extract_from_config(args.config, limit=args.limit)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
