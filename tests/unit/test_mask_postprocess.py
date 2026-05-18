import numpy as np

from src.preprocess.mask_postprocess import (
    largest_connected_component,
    mask_quality_features,
    postprocess_mask_channel,
)


def test_mask_quality_features_detects_invalid_area_and_fragmentation():
    small = np.zeros((16, 16), dtype=np.float32)
    small[2:4, 2:4] = 1.0
    features = mask_quality_features(small, min_area_px=8, max_area_px=128, min_lcc_ratio=0.9)

    assert features["area_px"] == 4
    assert features["too_small"] is True
    assert features["valid"] is False

    fragmented = np.zeros((16, 16), dtype=np.float32)
    fragmented[2:6, 2:6] = 1.0
    fragmented[10:14, 10:14] = 1.0
    features = mask_quality_features(fragmented, min_area_px=8, max_area_px=128, min_lcc_ratio=0.9)

    assert features["component_count"] == 2
    assert features["fragmented"] is True


def test_largest_connected_component_keeps_only_main_blob():
    mask = np.zeros((16, 16), dtype=np.float32)
    mask[1:3, 1:3] = 1.0
    mask[8:14, 8:14] = 1.0

    result = largest_connected_component(mask)

    assert int(result.sum()) == 36
    assert result[10, 10] == 1.0
    assert result[1, 1] == 0.0


def test_postprocess_mask_channel_supports_invalid_policies():
    mask = np.zeros((16, 16), dtype=np.float32)
    mask[1:3, 1:3] = 1.0

    zeroed, zero_summary = postprocess_mask_channel(
        mask,
        {"min_area_px": 8, "max_area_px": 128, "invalid_policy": "zero_invalid_mask"},
    )
    lcc, lcc_summary = postprocess_mask_channel(
        mask,
        {"min_area_px": 8, "max_area_px": 128, "invalid_policy": "largest_component_invalid_mask"},
    )

    assert int(zeroed.sum()) == 0
    assert zero_summary["action"] == "zero_invalid_mask"
    assert int(lcc.sum()) == 4
    assert lcc_summary["action"] == "largest_component_invalid_mask"
