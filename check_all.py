from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from src.utils.warnings import DISCLAIMER_TEXT


def run_command(command: list[str], failures: list[str]) -> None:
    result = subprocess.run(command, check=False)
    if result.returncode:
        failures.append(" ".join(command))


def require_text(path: Path, text: str, failures: list[str], warnings: list[str], strict: bool) -> None:
    if not path.exists():
        (failures if strict else warnings).append(f"missing {path}")
        return
    content = path.read_text(encoding="utf-8", errors="ignore")
    if text not in content:
        (failures if strict else warnings).append(f"{path} missing required safety text")


def validate_benchmark_report(path: Path, failures: list[str], warnings: list[str], strict: bool) -> None:
    if not path.exists():
        (failures if strict else warnings).append(f"missing benchmark report: {path}")
        return
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        failures.append(f"invalid benchmark report JSON: {path}: {exc}")
        return
    for key in ["run_id", "prediction_csv", "manifest_validation", "failure_summary"]:
        if key not in report:
            failures.append(f"benchmark report missing {key}")
    metrics = report.get("metrics", {})
    metric_warnings = report.get("metric_warnings", [])
    if not metrics and not metric_warnings:
        (failures if strict else warnings).append("benchmark report has neither metrics nor metric_warnings")
    threshold_analysis = report.get("threshold_analysis", {})
    if strict and report.get("manifest_validation", {}).get("label_availability") == "binary" and not threshold_analysis:
        failures.append("strict benchmark report requires threshold_analysis for labeled manifests")
    serialized = json.dumps(report, ensure_ascii=False)
    if "C:\\" in serialized or "PatientName" in serialized:
        failures.append("benchmark report contains local path or PHI-like field")


def validate_manifest_size(path: Path, failures: list[str], warnings: list[str], strict: bool) -> None:
    if not path.exists():
        (failures if strict else warnings).append(f"missing benchmark manifest: {path}")
        return
    row_count = max(0, len(path.read_text(encoding="utf-8").splitlines()) - 1)
    if row_count < 20:
        (failures if strict else warnings).append(f"benchmark smoke manifest has {row_count} rows; expected at least 20")


def validate_disclaimer_coverage(failures: list[str], warnings: list[str], strict: bool) -> None:
    report_candidates = list(Path("artifacts/reports").glob("single_case_*.json"))
    if not report_candidates:
        (failures if strict else warnings).append("missing single-case report artifacts for disclaimer coverage")
    for path in report_candidates[:5]:
        require_text(path, DISCLAIMER_TEXT, failures, warnings, strict)
    demo_manifest = Path("artifacts/release/demo_assets/demo_assets_manifest.json")
    if demo_manifest.exists():
        require_text(demo_manifest, DISCLAIMER_TEXT, failures, warnings, strict)


def validate_candidate_extension(failures: list[str], warnings: list[str], strict: bool) -> None:
    config = Path("configs/inference/candidate_extension.example.yml")
    if not config.exists():
        (failures if strict else warnings).append("missing candidate extension config skeleton")
    full_ct_fixture = Path("tests/fixtures/blocked_full_ct_placeholder.mhd")
    low_quality = Path("tests/fixtures/low_quality_candidate_package")
    if strict:
        if not full_ct_fixture.exists():
            failures.append("missing blocked full CT fixture")
        if not low_quality.exists():
            failures.append("missing low-quality candidate fixture")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true", help="Fail release gate warnings.")
    parser.add_argument("--benchmark-report", default="artifacts/reports/lidc_benchmark.json")
    args = parser.parse_args()
    failures = []
    warnings: list[str] = []
    run_command([sys.executable, "check_env.py", *(["--strict"] if args.strict else [])], failures)
    run_command([sys.executable, "-m", "ruff", "check", "."], failures)
    run_command([sys.executable, "-m", "pytest"], failures)
    validate_manifest_size(Path("data/interim/benchmark/lidc_benchmark_manifest.example.csv"), failures, warnings, args.strict)
    validate_benchmark_report(Path(args.benchmark_report), failures, warnings, args.strict)
    require_text(Path("README.md"), DISCLAIMER_TEXT, failures, warnings, args.strict)
    require_text(Path("README_EN.md"), DISCLAIMER_TEXT, failures, warnings, args.strict)
    validate_disclaimer_coverage(failures, warnings, args.strict)
    validate_candidate_extension(failures, warnings, args.strict)
    compare_script = Path("scripts/compare_demo_benchmark.py")
    if compare_script.exists() and Path("data/interim/benchmark/lidc_benchmark_manifest.example.csv").exists():
        run_command(
            [
                sys.executable,
                str(compare_script),
                "--config",
                "configs/inference/demo.yml",
                "--manifest",
                "data/interim/benchmark/lidc_benchmark_manifest.example.csv",
                "--limit",
                "1",
            ],
            failures,
        )
    elif args.strict:
        failures.append("missing demo/benchmark consistency check script or manifest")
    report = Path("artifacts/reports/final_validation.md")
    report.parent.mkdir(parents=True, exist_ok=True)
    body = ["# Final Validation", "", "STRICT" if args.strict else "STANDARD", ""]
    if failures:
        body.extend(["FAILED", "", "## Failures", "", *[f"- {f}" for f in failures]])
        if warnings:
            body.extend(["", "## Warnings", "", *[f"- {w}" for w in warnings]])
        report.write_text("\n".join(body), encoding="utf-8")
        return 1
    body.append("PASSED")
    if warnings:
        body.extend(["", "## Warnings", "", *[f"- {w}" for w in warnings]])
    report.write_text("\n".join(body) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
