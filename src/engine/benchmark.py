from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.datasets.benchmark_manifest import read_manifest
from src.engine.inference import CTNoduleInferenceService
from src.reports.benchmark import build_benchmark_report, write_benchmark_report
from src.reports.predictions import prediction_row, write_prediction_csv
from src.utils.config import config_hash
from src.utils.paths import benchmark_artifact_paths


def evaluate_manifest(config_path: str | Path, manifest_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    rows, info = read_manifest(manifest_path)
    info["config_hash"] = config_hash(config_path)
    service = CTNoduleInferenceService.from_config(config_path)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    prediction_rows = []
    for row in rows:
        result = service.diagnose(row["input_path"]).to_dict()
        prediction_rows.append(prediction_row(run_id, row, result))
    output = Path(output_path)
    prediction_csv = benchmark_artifact_paths(output)["predictions"]
    write_prediction_csv(prediction_csv, prediction_rows)
    report = build_benchmark_report(
        run_id=run_id,
        config_path=str(config_path),
        manifest_info=info,
        prediction_csv=str(prediction_csv),
        prediction_rows=prediction_rows,
        model_version=service.model_version,
        checkpoint_info=service.checkpoint,
    )
    write_benchmark_report(output, report)
    return report
