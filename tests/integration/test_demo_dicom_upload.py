import uuid
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

from app.api import create_app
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


def test_api_dicom_payload_includes_candidate_visuals(tmp_path: Path):
    series_dir = _make_series(tmp_path)
    client = TestClient(create_app("configs/inference/demo.yml"))
    files = [
        ("files", (path.name, path.read_bytes(), "application/dicom"))
        for path in sorted(series_dir.glob("*.dcm"))
    ]

    response = client.post("/api/analyze/dicom", files=files)

    assert response.status_code == 200
    payload = response.json()
    first_candidate = payload["result"]["candidate_results"][0]
    first_candidate_id = first_candidate["candidate_id"]
    assert first_candidate_id.startswith("dicom_candidate_")
    assert first_candidate["candidate_label"].startswith("第 ")
    assert "x" in first_candidate["candidate_label"]
    assert first_candidate_id in payload["candidate_visuals"]
    assert payload["candidate_visuals"][first_candidate_id]["main"].startswith("data:image/png;base64,")
    assert first_candidate["center_slice_file"]["dicom_filename"].endswith(".dcm")
    assert first_candidate["neighbor_slice_files"]


def test_api_report_download_is_limited_to_report_dir(tmp_path: Path):
    client = TestClient(create_app("configs/inference/demo.yml"))
    outside_report = tmp_path / "outside.json"
    outside_report.write_text("{}", encoding="utf-8")

    denied = client.get("/api/report", params={"path": str(outside_report)})

    assert denied.status_code == 404

    report_dir = Path("artifacts/reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"pytest_report_{uuid.uuid4().hex}.json"
    report_path.write_text('{"ok": true}', encoding="utf-8")
    try:
        allowed = client.get("/api/report", params={"path": str(report_path)})
        assert allowed.status_code == 200
        assert allowed.json() == {"ok": True}
    finally:
        report_path.unlink(missing_ok=True)


def test_api_demo_routes_are_not_exposed():
    client = TestClient(create_app("configs/inference/demo.yml"))

    assert client.get("/api/demo-cases").status_code == 404
    assert client.post("/api/analyze/demo/lidc_idri_0001").status_code in {404, 405}
