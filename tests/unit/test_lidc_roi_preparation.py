import csv
from pathlib import Path

import numpy as np

from src.datasets.lidc_roi_dataset import assemble_roi_dataset
from src.datasets.lidc_roi_volume_dataset import assemble_roi_volume_dataset
from src.preprocess.lidc_roi import (
    SliceRecord,
    crop_stack_around_roi,
    save_roi_outputs,
    sort_slice_records,
    window_hu,
)
from src.preprocess.lidc_roi_3d import (
    _dedupe_clean_rows,
    contour_mask_from_annotation,
    crop_volume_around_roi,
    resample_volume_to_spacing,
    save_volume_outputs,
    spacing_summary,
)


def test_hu_window_and_roi_crop_shape(tmp_path: Path):
    volume = np.arange(5 * 16 * 16, dtype=np.float32).reshape(5, 16, 16)
    windowed = window_hu(volume, center=300, width=600)
    crop = crop_stack_around_roi(windowed, center_x=8, center_y=8, center_z_index=2, image_size=8, channels=3)
    assert crop.shape == (3, 8, 8)
    assert crop.min() >= 0.0
    assert crop.max() <= 1.0
    npz_path = tmp_path / "roi.npz"
    png_path = tmp_path / "roi.png"
    save_roi_outputs(npz_path, png_path, crop, {"case_id": "c1"})
    assert npz_path.exists()
    assert png_path.exists()


def test_slice_sorting_uses_z_then_instance():
    records = [
        SliceRecord(Path("b.dcm"), instance_number=2, z_position=2.0),
        SliceRecord(Path("a.dcm"), instance_number=1, z_position=1.0),
    ]
    assert [record.path.name for record in sort_slice_records(records)] == ["a.dcm", "b.dcm"]


def test_roi_dataset_assembly_filters_processed_rows(tmp_path: Path):
    metadata = tmp_path / "lidc_roi_preprocessed.csv"
    with metadata.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["case_id", "patient_id", "nodule_id", "label", "npz_path", "png_path", "status", "warnings"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "case_id": "c1",
                "patient_id": "p1",
                "nodule_id": "n1",
                "label": "1",
                "npz_path": "data/processed/roi_npz/n1.npz",
                "png_path": "data/processed/roi_png/n1.png",
                "status": "processed",
                "warnings": "",
            }
        )
        writer.writerow({"case_id": "c2", "patient_id": "p2", "nodule_id": "n2", "label": "", "status": "skipped"})
    output = tmp_path / "dataset.csv"
    summary = assemble_roi_dataset(metadata, output)
    assert summary["row_count"] == 1
    assert output.exists()


def test_3d_volume_crop_and_save_shape(tmp_path: Path):
    volume = np.arange(6 * 16 * 16, dtype=np.float32).reshape(6, 16, 16)
    windowed = window_hu(volume, center=300, width=600)
    crop = crop_volume_around_roi(
        windowed,
        center_x=8,
        center_y=8,
        center_z_index=3,
        patch_depth=4,
        patch_height=8,
        patch_width=8,
    )
    assert crop.shape == (1, 4, 8, 8)
    assert crop.min() >= 0.0
    assert crop.max() <= 1.0
    npz_path = tmp_path / "roi_volume.npz"
    png_path = tmp_path / "roi_volume.png"
    save_volume_outputs(npz_path, png_path, crop, {"case_id": "c1"})
    assert npz_path.exists()
    assert png_path.exists()


def test_3d_spacing_summary_uses_z_and_pixel_spacing():
    records = [
        SliceRecord(Path("a.dcm"), instance_number=1, z_position=0.0, pixel_spacing=(0.7, 0.8)),
        SliceRecord(Path("b.dcm"), instance_number=2, z_position=2.5, pixel_spacing=(0.7, 0.8)),
        SliceRecord(Path("c.dcm"), instance_number=3, z_position=5.0, pixel_spacing=(0.7, 0.8)),
    ]
    summary = spacing_summary(records)
    assert summary["spacing_z_mm"] == 2.5
    assert summary["spacing_y_mm"] == 0.7
    assert summary["spacing_x_mm"] == 0.8


def test_roi_volume_dataset_assembly_filters_processed_rows(tmp_path: Path):
    metadata = tmp_path / "lidc_roi_volume_preprocessed.csv"
    with metadata.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "case_id",
                "patient_id",
                "nodule_id",
                "label",
                "npz_path",
                "png_path",
                "status",
                "warnings",
                "depth",
                "height",
                "width",
                "spacing_z_mm",
                "spacing_y_mm",
                "spacing_x_mm",
                "target_spacing_z_mm",
                "target_spacing_y_mm",
                "target_spacing_x_mm",
                "original_spacing_z_mm",
                "original_spacing_y_mm",
                "original_spacing_x_mm",
                "slice_thickness_mm",
                "mask_present",
                "mask_voxel_count",
                "coverage_status",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "case_id": "c1",
                "patient_id": "p1",
                "nodule_id": "n1",
                "label": "1",
                "npz_path": "data/processed/roi_volume_npz/n1.npz",
                "png_path": "data/processed/roi_volume_png/n1.png",
                "status": "processed",
                "warnings": "",
                "depth": "64",
                "height": "128",
                "width": "128",
                "spacing_z_mm": "1.0",
                "spacing_y_mm": "1.0",
                "spacing_x_mm": "1.0",
                "target_spacing_z_mm": "1.0",
                "target_spacing_y_mm": "1.0",
                "target_spacing_x_mm": "1.0",
                "original_spacing_z_mm": "2.5",
                "original_spacing_y_mm": "0.7",
                "original_spacing_x_mm": "0.7",
                "slice_thickness_mm": "1.0",
                "mask_present": "True",
                "mask_voxel_count": "25",
                "coverage_status": "covered",
            }
        )
        writer.writerow({"case_id": "c2", "patient_id": "p2", "nodule_id": "n2", "label": "", "status": "skipped"})
    output = tmp_path / "volume_dataset.csv"
    summary = assemble_roi_volume_dataset(metadata, output)
    assert summary["row_count"] == 1
    assert output.exists()


def test_3d_resample_to_spacing_changes_shape_and_mask_order():
    image = np.ones((4, 8, 8), dtype=np.float32)
    mask = np.zeros((4, 8, 8), dtype=np.uint8)
    mask[1:3, 2:6, 2:6] = 1
    resampled_image = resample_volume_to_spacing(image, (2.0, 1.0, 1.0), (1.0, 1.0, 1.0))
    resampled_mask = resample_volume_to_spacing(mask, (2.0, 1.0, 1.0), (1.0, 1.0, 1.0), is_mask=True)
    assert resampled_image.shape[0] == 8
    assert resampled_mask.shape == resampled_image.shape
    assert set(np.unique(resampled_mask)).issubset({0, 1})
    assert int(resampled_mask.sum()) > int(mask.sum())


def test_3d_contour_mask_from_edge_map_polygon():
    records = [
        SliceRecord(Path("a.dcm"), instance_number=1, z_position=0.0),
        SliceRecord(Path("b.dcm"), instance_number=2, z_position=1.0),
    ]
    roi_slices = [{"z": 1.0, "points": [(2, 2), (6, 2), (6, 6), (2, 6)]}]
    mask = contour_mask_from_annotation(roi_slices, (2, 10, 10), records)
    assert mask.shape == (2, 10, 10)
    assert int(mask[1].sum()) > 0
    assert int(mask[0].sum()) == 0


def test_duplicate_nodule_id_conflict_blocks_formal_preprocess():
    rows = [
        {"nodule_id": "n1", "binary_label": "0"},
        {"nodule_id": "n1", "binary_label": "1"},
        {"nodule_id": "n2", "binary_label": "1"},
        {"nodule_id": "n2", "binary_label": "1"},
    ]
    clean, summary = _dedupe_clean_rows(rows)
    assert [row["nodule_id"] for row in clean] == ["n2"]
    assert summary["duplicate_rows_removed"] == 1
    assert summary["label_conflicts"][0]["nodule_id"] == "n1"


def test_roi_volume_dataset_gate_rejects_non_1mm_spacing(tmp_path: Path):
    metadata = tmp_path / "lidc_roi_volume_preprocessed.csv"
    fieldnames = [
        "case_id",
        "patient_id",
        "nodule_id",
        "label",
        "npz_path",
        "png_path",
        "status",
        "warnings",
        "depth",
        "height",
        "width",
        "spacing_z_mm",
        "spacing_y_mm",
        "spacing_x_mm",
        "mask_present",
        "mask_voxel_count",
        "coverage_status",
    ]
    with metadata.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "case_id": "c1",
                "patient_id": "p1",
                "nodule_id": "n1",
                "label": "1",
                "npz_path": "data/processed/roi_volume_1mm_npz/n1.npz",
                "png_path": "data/processed/roi_volume_1mm_png/n1.png",
                "status": "processed",
                "warnings": "",
                "depth": "64",
                "height": "128",
                "width": "128",
                "spacing_z_mm": "2.5",
                "spacing_y_mm": "1.0",
                "spacing_x_mm": "1.0",
                "mask_present": "True",
                "mask_voxel_count": "10",
                "coverage_status": "covered",
            }
        )
    output = tmp_path / "volume_dataset.csv"
    try:
        assemble_roi_volume_dataset(metadata, output)
    except ValueError as exc:
        assert "non-1mm spacing" in str(exc)
    else:
        raise AssertionError("formal 3D dataset gate accepted non-1mm spacing")
