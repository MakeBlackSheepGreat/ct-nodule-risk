from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reports.writers import write_json
from src.utils.warnings import DISCLAIMER_TEXT


def validate_promotion_evidence(benchmark_report: str | Path, allow_smoke: bool = False) -> dict[str, object]:
    path = Path(benchmark_report)
    if not path.exists():
        return {"eligible": False, "blocking_reasons": ["benchmark_report_missing"]}
    report = json.loads(path.read_text(encoding="utf-8"))
    reasons: list[str] = []
    manifest = report.get("manifest_validation", {})
    if not report.get("config_hash"):
        reasons.append("config_hash_missing")
    if not report.get("threshold_analysis"):
        reasons.append("threshold_analysis_missing")
    if report.get("metric_warnings") and not allow_smoke:
        reasons.append("metric_warnings_present")
    if manifest.get("benchmark_mode") == "smoke" and not allow_smoke:
        reasons.append("smoke_report_not_promotable")
    if manifest.get("label_availability") == "binary" and manifest.get("benchmark_mode") == "formal":
        if not manifest.get("leakage_checked") or manifest.get("leakage_detected"):
            reasons.append("leakage_gate_failed")
    return {
        "eligible": not reasons,
        "blocking_reasons": reasons,
        "benchmark_report": str(path),
        "model_version": report.get("model_version", ""),
        "disclaimer": DISCLAIMER_TEXT,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate evidence before promoting runtime config.")
    parser.add_argument("--benchmark-report", required=True)
    parser.add_argument("--output", default="artifacts/reports/runtime_promotion_check.json")
    parser.add_argument("--allow-smoke", action="store_true")
    args = parser.parse_args()
    result = validate_promotion_evidence(args.benchmark_report, allow_smoke=args.allow_smoke)
    write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["eligible"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
