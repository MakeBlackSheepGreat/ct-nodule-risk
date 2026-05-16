from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.reports.writers import write_json, write_markdown
from src.utils.config import config_hash
from src.utils.paths import safe_relative_path


def build_experiment_log(
    *,
    run_id: str,
    command: str,
    config_path: str | Path,
    metrics: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
    artifacts: list[str | Path] | None = None,
    checkpoint_path: str | Path | None = None,
    failed_candidates: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "created_at": datetime.now(UTC).isoformat(),
        "command": command,
        "config_path": safe_relative_path(config_path),
        "config_hash": config_hash(config_path) if Path(config_path).exists() else "",
        "metrics": metrics or {},
        "warnings": warnings or [],
        "checkpoint_path": safe_relative_path(checkpoint_path) if checkpoint_path else "",
        "artifacts": [safe_relative_path(path) for path in artifacts or []],
        "failed_candidates": failed_candidates or [],
    }


def write_experiment_log(path: str | Path, log: dict[str, Any]) -> Path:
    output = write_json(path, log)
    write_markdown(
        Path(path).with_suffix(".md"),
        "Experiment Log",
        {
            "Run": f"run_id={log['run_id']}\nconfig_hash={log['config_hash']}",
            "Metrics": f"```json\n{json.dumps(log.get('metrics', {}), ensure_ascii=False, indent=2)}\n```",
            "Warnings": "\n".join(f"- {item}" for item in log.get("warnings", [])) or "- none",
            "Artifacts": "\n".join(f"- {item}" for item in log.get("artifacts", [])) or "- none",
        },
    )
    return output
