from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.demo_cases import load_demo_cases
from src.engine.inference import CTNoduleInferenceService
from src.reports.writers import write_json, write_markdown
from src.utils.paths import ensure_dir, safe_relative_path
from src.utils.warnings import DISCLAIMER_TEXT


def export_demo_assets(config: str, manifest: str, output_dir: str | Path) -> dict[str, object]:
    out_dir = ensure_dir(output_dir)
    service = CTNoduleInferenceService.from_config(config)
    package = load_demo_cases(manifest)
    cases = []
    for case in package.case_list:
        result = service.diagnose(case["input_path"]).to_dict()
        cases.append(
            {
                "case_id": case["case_id"],
                "input_path": safe_relative_path(case["input_path"]),
                "status": result["status"],
                "report_path": safe_relative_path(result.get("report_path", "")),
                "allowed_for_release": case.get("allowed_for_release", False),
            }
        )
    payload = {
        "config": safe_relative_path(config),
        "manifest": safe_relative_path(manifest),
        "case_count": len(cases),
        "cases": cases,
        "disclaimer": DISCLAIMER_TEXT,
    }
    manifest_path = out_dir / "demo_assets_manifest.json"
    write_json(manifest_path, payload)
    write_markdown(
        out_dir / "demo_assets_manifest.md",
        "Demo Assets Manifest",
        {
            "Cases": "\n".join(f"- {case['case_id']}: {case['status']}" for case in cases),
            "Disclaimer": DISCLAIMER_TEXT,
        },
    )
    return payload | {"output": safe_relative_path(manifest_path)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/inference/demo.yml")
    parser.add_argument("--manifest", default="data/interim/demo/demo_cases.example.csv")
    parser.add_argument("--output-dir", default="artifacts/release/demo_assets")
    args = parser.parse_args()
    payload = export_demo_assets(args.config, args.manifest, args.output_dir)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
