from src.utils.config import config_hash, load_yaml


def test_demo_config_loads():
    config = load_yaml("configs/inference/demo.yml")
    assert config["runtime"]["model_version"]
    assert config["runtime"]["model_family"] == "roi_2p5d_convnext_small_segmask"
    assert config["runtime"]["input_channels"] == 6
    assert config["runtime"]["base_input_channels"] == 5
    assert config["runtime"]["classification_mask_channel_enabled"] is True
    assert len(config["runtime"]["model_members"]) == 2
    assert config["runtime"]["member_weights"] == [0.5, 0.5]
    assert "convnext_small.fb_in1k" in config["runtime"]["classification_note"]
    assert len(config["runtime"]["tta_views"]) == 6
    assert config_hash("configs/inference/demo.yml")
