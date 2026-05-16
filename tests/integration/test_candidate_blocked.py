from src.engine.inference import CTNoduleInferenceService


def test_low_quality_candidate_package_is_blocked():
    service = CTNoduleInferenceService.from_config("configs/inference/demo.yml")
    result = service.diagnose("tests/fixtures/low_quality_candidate_package").to_dict()
    assert result["status"] == "quality_blocked"
    assert result["risk_category"] == "unavailable"
    assert any(warning["code"] == "quality_blocked" for warning in result["warnings"])
