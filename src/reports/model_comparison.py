from __future__ import annotations

from typing import Any


def build_model_comparison(reports: list[dict[str, Any]], primary_metric: str = "auc") -> dict[str, Any]:
    rows = []
    for report in reports:
        metrics = report.get("metrics", {})
        rows.append(
            {
                "model_version": report.get("model_version", report.get("model_family", "unknown")),
                "run_id": report.get("run_id", ""),
                primary_metric: metrics.get(primary_metric),
                "metrics": metrics,
                "metric_warnings": report.get("metric_warnings", []),
            }
        )
    ranked = sorted(rows, key=lambda row: (-1.0 if row.get(primary_metric) is None else -float(row[primary_metric])))
    return {"primary_metric": primary_metric, "candidates": ranked, "selected": ranked[0] if ranked else {}}
