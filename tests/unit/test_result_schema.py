from src.utils.schemas import PredictionResult
from src.utils.warnings import STATUS_COMPLETED, warning


def test_prediction_result_contains_contract_fields():
    result = PredictionResult(
        status=STATUS_COMPLETED,
        risk_probability=0.7,
        risk_category="high",
        confidence=0.4,
        threshold=0.5,
        warnings=[warning("visual_evidence_unavailable")],
        timing_ms={"total": 1.0},
        resource_summary={"device": "cpu"},
    )
    data = result.to_dict()
    for key in [
        "status",
        "model_version",
        "risk_probability",
        "risk_category",
        "warnings",
        "timing_ms",
        "resource_summary",
        "disclaimer_shown",
    ]:
        assert key in data
    assert data["status"] == "completed"
