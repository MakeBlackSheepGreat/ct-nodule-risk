from src.engine.inference import CTNoduleInferenceService


def test_demo_runtime_config_loads_for_shared_entry_points():
    service = CTNoduleInferenceService.from_config("configs/inference/demo.yml")
    assert service.model_version == "roi-2p5d-convnext-small-segmask-fold0-demo-v1"
    assert service.threshold == 0.4
