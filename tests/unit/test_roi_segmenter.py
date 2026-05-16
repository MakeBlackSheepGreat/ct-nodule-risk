from pathlib import Path

import numpy as np

from scripts.train_roi_segmenter import _load_rows
from src.models.roi_segmenter import extract_2p5d_slice_stack, select_mask_center_slice


def test_extract_2p5d_slice_stack_uses_mask_weighted_center():
    image = np.zeros((1, 9, 32, 32), dtype=np.float32)
    mask = np.zeros_like(image, dtype=np.float32)
    for z_index in range(9):
        image[0, z_index] = z_index / 8.0
    mask[0, 5:7, 12:20, 12:20] = 1.0

    stack, center_mask, z_index = extract_2p5d_slice_stack(image, mask, channels=5)

    assert z_index in {5, 6}
    assert stack.shape == (5, 32, 32)
    assert center_mask.shape == (1, 32, 32)
    assert float(center_mask.sum()) > 0


def test_select_mask_center_slice_falls_back_to_middle_for_empty_mask():
    mask = np.zeros((8, 16, 16), dtype=np.uint8)

    assert select_mask_center_slice(mask) == 4


def test_roi_segmenter_loader_respects_patient_level_fold_split():
    dataset = Path("data/processed/metadata/lidc_roi_volume_1mm_dataset.csv")
    if not dataset.exists():
        return

    train_rows, val_rows, summary = _load_rows(dataset, fold=0)
    train_patients = {row["patient_id"] for row in train_rows}
    val_patients = {row["patient_id"] for row in val_rows}

    assert train_rows
    assert val_rows
    assert train_patients.isdisjoint(val_patients)
    assert summary["leakage_detected"] is False
