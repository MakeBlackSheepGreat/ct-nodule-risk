from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.demo_cases import load_demo_cases
from src.engine.inference import CTNoduleInferenceService
from src.reports.writers import write_json


def export_visual_evidence(config: str, manifest: str, output: str, limit: int | None = None) -> dict[str, object]:
    service = CTNoduleInferenceService.from_config(config)
    cases = load_demo_cases(manifest).case_list
    rows = []
    for index, case in enumerate(cases):
        if limit is not None and index >= limit:
            break
        result = service.diagnose(case["input_path"]).to_dict()
        rows.append(
            {
                "case_id": result.get("case_id"),
                "status": result.get("status"),
                "lesion_evidence": result.get("lesion_evidence", {}),
                "explanation_evidence": result.get("explanation_evidence", {}),
                "report_path": result.get("report_path", ""),
            }
        )
    payload = {"case_count": len(rows), "visual_evidence": rows}
    write_json(output, payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/inference/demo.yml")
    parser.add_argument("--manifest", default="data/interim/demo/demo_cases.example.csv")
    parser.add_argument("--output", default="artifacts/visual_evidence/demo_visual_evidence.json")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    payload = export_visual_evidence(args.config, args.manifest, args.output, limit=args.limit)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
