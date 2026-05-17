from src.reports.single_case import build_single_case_report
from src.reports.validators import validate_single_case_report


def test_single_case_report_validator_accepts_builder_output():
    report = build_single_case_report(
        {
            "case_id": "c1",
            "status": "completed",
            "model_version": "m1",
            "risk_category": "low",
            "warnings": [],
        }
    )
    assert report["confidence_definition"].startswith("Probability-to-threshold")
    assert report["pretrained_model_source"]["pretraining_dataset"] == "ImageNet-1k"
    assert validate_single_case_report(report) == []
