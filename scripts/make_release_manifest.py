from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reports.writers import write_json, write_markdown
from src.utils.paths import safe_relative_path
from src.utils.warnings import DISCLAIMER_TEXT

REQUIRED_RELEASE_SECTIONS = [
    "runtime_config",
    "benchmark_report",
    "environment_snapshot",
    "demo_assets",
    "disclaimer",
]


def build_release_manifest(
    runtime_config: str,
    benchmark_report: str,
    environment_snapshot: str,
    demo_assets: str,
) -> dict[str, object]:
    return {
        "runtime_config": safe_relative_path(runtime_config),
        "benchmark_report": safe_relative_path(benchmark_report),
        "environment_snapshot": safe_relative_path(environment_snapshot),
        "demo_assets": safe_relative_path(demo_assets),
        "disclaimer": DISCLAIMER_TEXT,
        "excluded_files": ["LIDC-IDRI/", "LDNb/", "artifacts/checkpoints/", "configs/paths.local.yml"],
    }


def write_release_manifest(output: str | Path, manifest: dict[str, object]) -> Path:
    output_path = write_json(output, manifest)
    write_markdown(
        Path(output).with_suffix(".md"),
        "Release Manifest",
        {section: str(manifest.get(section, "")) for section in REQUIRED_RELEASE_SECTIONS},
    )
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-config", default="configs/inference/demo.yml")
    parser.add_argument("--benchmark-report", default="artifacts/reports/lidc_benchmark.json")
    parser.add_argument("--environment-snapshot", default="artifacts/reports/env_snapshot.json")
    parser.add_argument("--demo-assets", default="artifacts/release/demo_assets/demo_assets_manifest.json")
    parser.add_argument("--output", default="artifacts/reports/release_manifest.json")
    args = parser.parse_args()
    manifest = build_release_manifest(
        args.runtime_config,
        args.benchmark_report,
        args.environment_snapshot,
        args.demo_assets,
    )
    write_release_manifest(args.output, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
