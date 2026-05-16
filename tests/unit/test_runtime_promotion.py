import json
from pathlib import Path

from scripts.promote_runtime_config import validate_promotion_evidence


def test_runtime_promotion_blocks_smoke_report_without_override(tmp_path: Path):
    report = tmp_path / "benchmark.json"
    report.write_text(
        json.dumps(
            {
                "config_hash": "abc",
                "model_version": "m1",
                "threshold_analysis": {"selected_threshold": 0.5},
                "metric_warnings": ["smoke manifest metrics are not formal"],
                "manifest_validation": {"benchmark_mode": "smoke", "label_availability": "binary"},
            }
        ),
        encoding="utf-8",
    )
    result = validate_promotion_evidence(report)
    assert result["eligible"] is False
    assert "smoke_report_not_promotable" in result["blocking_reasons"]
    assert validate_promotion_evidence(report, allow_smoke=True)["eligible"] is True
