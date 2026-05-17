from pathlib import Path

import numpy as np
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

from src.engine.inference import CTNoduleInferenceService


def _write_dicom(path: Path, pixels: np.ndarray, instance: int) -> None:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.Modality = "CT"
    ds.PatientID = "fixture_patient"
    ds.StudyInstanceUID = "1.2.826.0.1.3680043.8.498.1"
    ds.SeriesInstanceUID = "1.2.826.0.1.3680043.8.498.2"
    ds.InstanceNumber = instance
    ds.ImagePositionPatient = [0.0, 0.0, float(instance)]
    ds.PixelSpacing = [1.0, 1.0]
    ds.SliceThickness = 1.0
    ds.RescaleSlope = 1.0
    ds.RescaleIntercept = 0.0
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1
    ds.PixelData = pixels.astype(np.int16).tobytes()
    ds.save_as(path, write_like_original=False)


def test_dicom_series_route_returns_candidate_report(tmp_path):
    series_dir = tmp_path / "series"
    series_dir.mkdir()
    for index in range(5):
        pixels = np.full((64, 64), -850, dtype=np.int16)
        pixels[28:36, 28:36] = 40
        _write_dicom(series_dir / f"{index:03d}.dcm", pixels, index + 1)

    service = CTNoduleInferenceService.from_config("configs/inference/demo.yml")
    report = service.diagnose_dicom_series(series_dir, output_dir=tmp_path / "runtime", max_candidates=2)

    assert report["status"] == "completed"
    assert report["candidate_count"] >= 1
    assert report["candidate_results"][0]["preview_path"]
    with Image.open(report["candidate_results"][0]["preview_path"]) as preview:
        assert preview.size == (768, 768)
    assert Path(report["candidate_results"][0]["roi_path"]).exists()
    assert Path(report["candidate_results"][0]["classification_input_path"]).exists()
    assert report["candidate_results"][0]["classification_input_channels"] == 6
    assert report["candidate_results"][0]["classification_mask_channel_enabled"] is True
    assert Path(report["candidate_results"][0]["mask_preview_path"]).exists()
    assert report["candidate_results"][0]["candidate_id"].startswith("dicom_candidate_")
    assert report["candidate_results"][0]["candidate_label"].startswith("第 ")
    assert "x" in report["candidate_results"][0]["candidate_label"]
    assert report["candidate_results"][0]["center_slice_file"]["dicom_filename"].endswith(".dcm")
    assert report["candidate_results"][0]["candidate_slice_files"]
    assert report["candidate_results"][0]["neighbor_slice_files"]
    assert report["series_summary"]["candidate_method"] == "lung_aware_connected_component_v1"
    assert report["risk_probability"] is not None
    assert report["confidence_definition"].startswith("Probability-to-threshold")
    assert report["pretrained_model_source"]["license"] == "Apache-2.0"
    assert any(item["code"] == "heuristic_candidate_detection" for item in report["warnings"])


def test_lung_aware_candidate_localization_stays_near_synthetic_nodule(tmp_path):
    series_dir = tmp_path / "series_known_center"
    series_dir.mkdir()
    for index in range(9):
        pixels = np.full((96, 96), -1000, dtype=np.int16)
        pixels[18:78, 16:45] = -780
        pixels[18:78, 51:80] = -780
        if 3 <= index <= 5:
            yy, xx = np.ogrid[:96, :96]
            nodule = (yy - 48) ** 2 + (xx - 58) ** 2 <= 5**2
            pixels[nodule] = 45
        _write_dicom(series_dir / f"{index:03d}.dcm", pixels, index + 1)

    service = CTNoduleInferenceService.from_config("configs/inference/demo.yml")
    report = service.diagnose_dicom_series(series_dir, output_dir=tmp_path / "runtime_known", max_candidates=2)
    center = report["candidate_results"][0]["center_zyx"]
    center_file = report["candidate_results"][0]["center_slice_file"]

    assert abs(center[0] - 4) <= 2
    assert abs(center[1] - 48) <= 8
    assert abs(center[2] - 58) <= 8
    assert center_file["display_index"] == center[0] + 1
    assert center_file["instance_number"] == center[0] + 1
