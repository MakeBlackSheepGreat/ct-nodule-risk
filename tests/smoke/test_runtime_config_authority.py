from src.engine.inference import CTNoduleInferenceService


def test_demo_runtime_config_loads_for_shared_entry_points():
    service = CTNoduleInferenceService.from_config("configs/inference/demo.yml")
    assert service.model_version == "roi-2p5d-convnext-small-segmask-mainline-mixup-blend"
    assert service.threshold == 0.3
    assert len(service.config["runtime"]["model_members"]) == 2
    assert service.config["runtime"]["member_weights"] == [0.5, 0.5]
