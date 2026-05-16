from pathlib import Path

import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

from app.main import _prepare_dicom_source, _uploaded_paths, analyze_dicom_series_path


def _write_dicom(path: Path, pixels: np.ndarray, instance: int) -> None:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.Modality = "CT"
    ds.PatientID = "demo_fixture_patient"
    ds.StudyInstanceUID = "1.2.826.0.1.3680043.8.498.11"
    ds.SeriesInstanceUID = "1.2.826.0.1.3680043.8.498.12"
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


def _make_series(tmp_path: Path) -> Path:
    series_dir = tmp_path / "series"
    series_dir.mkdir()
    for index in range(5):
        pixels = np.full((64, 64), -850, dtype=np.int16)
        pixels[28:36, 28:36] = 40
        _write_dicom(series_dir / f"{index:03d}.dcm", pixels, index + 1)
    return series_dir


def test_demo_dicom_single_file_upload_is_normalized(tmp_path: Path):
    series_dir = _make_series(tmp_path)
    source = series_dir / "000.dcm"

    normalized_dir = _prepare_dicom_source(_uploaded_paths(str(source)))

    assert normalized_dir.exists()
    assert len(list(normalized_dir.glob("*.dcm"))) == 1


def test_demo_dicom_directory_upload_is_normalized_from_gradio_filedata_dicts(tmp_path: Path):
    series_dir = _make_series(tmp_path)
    uploaded = [{"path": str(path), "name": path.name} for path in sorted(series_dir.glob("*.dcm"))]

    normalized_dir = _prepare_dicom_source(_uploaded_paths(uploaded))

    assert normalized_dir.exists()
    assert len(list(normalized_dir.glob("*.dcm"))) == 5


def test_demo_dicom_directory_upload_accepts_uploadbutton_value_shape(tmp_path: Path):
    series_dir = _make_series(tmp_path)
    uploaded = [
        {
            "files": [
                {"path": str(path), "name": path.name}
                for path in sorted(series_dir.glob("*.dcm"))
            ]
        }
    ]

    normalized_dir = _prepare_dicom_source(_uploaded_paths(uploaded))

    assert normalized_dir.exists()
    assert len(list(normalized_dir.glob("*.dcm"))) == 5


def test_demo_dicom_example_returns_completed_report(tmp_path: Path):
    series_dir = _make_series(tmp_path)

    result = analyze_dicom_series_path(str(series_dir))

    assert result["status"] == "completed"
    assert result["candidate_count"] >= 1
    assert result["primary_preview_path"]
    assert result["candidate_results"][0]["mask_preview_path"]
    if Path("artifacts/checkpoints/roi-2p5d-unet-segmenter_fold0_best.pt").exists():
        assert result["candidate_results"][0]["segmentation_preview_path"]
