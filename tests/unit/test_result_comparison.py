from src.utils.results import compare_prediction_results


def test_prediction_result_comparison_uses_probability_tolerance():
    left = {
        "status": "completed",
        "case_id": "c1",
        "model_version": "m1",
        "risk_probability": 0.5000001,
        "risk_category": "medium",
        "threshold": 0.5,
        "preprocessing_summary": {"input_type": "roi_image"},
        "warnings": [],
    }
    right = dict(left)
    right["risk_probability"] = 0.5000002
    assert compare_prediction_results(left, right)["matches"] is True
