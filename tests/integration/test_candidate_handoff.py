from src.engine.inference import CTNoduleInferenceService


def test_candidate_package_hands_off_to_shared_classifier():
    service = CTNoduleInferenceService.from_config("configs/inference/demo.yml")
    result = service.diagnose("tests/fixtures/accepted_candidate_package").to_dict()
    assert result["status"] == "completed"
    assert result["lesion_evidence"]["type"] == "candidate_package"
    assert result["risk_probability"] is not None
