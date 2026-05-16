import torch

from src.preprocess.augmentation import apply_augmentation, augmentation_config


def test_light_augmentation_preserves_shape_and_label_contract():
    image = torch.ones((5, 224, 224), dtype=torch.float32) * 0.5
    cfg = augmentation_config(
        {
            "enabled": True,
            "affine": True,
            "rotation_degrees": 7,
            "translate_px": 4,
            "scale_min": 0.95,
            "scale_max": 1.05,
            "intensity": True,
            "brightness": 0.08,
            "contrast": 0.08,
            "noise_sigma": 0.015,
            "slice_dropout": True,
            "slice_dropout_prob": 0.15,
        }
    )
    augmented = apply_augmentation(image, cfg)
    assert augmented.shape == image.shape
    assert float(augmented.min()) >= 0.0
    assert float(augmented.max()) <= 1.0
