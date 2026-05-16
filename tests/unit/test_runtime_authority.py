from pathlib import Path

from app.components.result_panels import diagnosis_markdown
from app.components.viewer_panels import slice_gallery
from app.main import _cached_dicom_report, _export_report_payload


def test_ui_does_not_define_threshold_or_risk_mapping_logic():
    api_source = Path("app/api.py").read_text(encoding="utf-8")
    frontend_source = Path("frontend/src/main.tsx").read_text(encoding="utf-8")

    assert "risk_mapping" not in api_source
    assert "risk_mapping" not in frontend_source
    assert "CTNoduleInferenceService" in api_source


def test_demo_ui_has_no_fake_form_controls():
    app_source = Path("app/main.py").read_text(encoding="utf-8")
    frontend_source = Path("frontend/src/main.tsx").read_text(encoding="utf-8")
    style_source = Path("frontend/src/styles.css").read_text(encoding="utf-8")
    combined = app_source + frontend_source + style_source

    assert "fake-select" not in combined
    assert "fake-slider" not in combined
    assert "fake-input" not in combined
    assert "mode-tabs" not in combined


def test_batch_mode_is_marked_disabled_not_clickable():
    source = Path("frontend/src/main.tsx").read_text(encoding="utf-8")

    assert "批量分析（未启用）" in source
    assert "modeStatus" in source
    assert "aria-disabled=\"true\"" in source


def test_unimplemented_viewer_tools_are_disabled_or_removed():
    source = Path("frontend/src/main.tsx").read_text(encoding="utf-8")

    assert "tool-row" not in source
    assert "layer-switch-row" not in source
    assert "专业阅片工具未启用" in source
    assert "aria-disabled=\"true\"" in source


def test_low_risk_copy_does_not_claim_high_malignancy():
    html = diagnosis_markdown(
        {
            "status": "completed",
            "risk_probability": 0.24,
            "risk_category": "low",
            "confidence": 0.32,
            "model_version": "test",
            "timing_ms": {"total": 1200},
            "series_summary": {"shape_zyx": [133, 512, 512]},
        }
    )

    assert "低风险" in html
    assert "恶性可能性较低" in html
    assert "恶性可能性高" not in html


def test_empty_result_does_not_show_fake_probability_confidence_or_elapsed():
    html = diagnosis_markdown()

    assert "78.6%" not in html
    assert "0.92" not in html
    assert "1.28 s" not in html
    assert "--" in html


def test_slice_gallery_uses_primary_candidate_z_center():
    gallery = slice_gallery(
        {
            "series_summary": {"slice_count": 133},
            "primary_candidate_id": "c1",
            "candidate_results": [{"candidate_id": "c1", "center_zyx": [73, 236, 183]}],
        },
        "preview.png",
    )

    assert [label for _path, label in gallery] == ["71", "72", "73", "74", "75"]


def test_cached_dicom_report_prefers_case_id(tmp_path, monkeypatch):
    report_dir = tmp_path / "artifacts" / "reports"
    report_dir.mkdir(parents=True)
    preview = tmp_path / "preview.png"
    preview.write_bytes(b"not-a-real-png-but-existing")
    (report_dir / "dicom_series_case_a.json").write_text(
        (
            '{"candidate_results":[{"candidate_id":"c1","preview_path":"'
            + str(preview).replace("\\", "\\\\")
            + '"}],"primary_candidate_id":"c1"}'
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    report = _cached_dicom_report("case_a", input_path="some.deep.uid.path")

    assert report is not None
    assert report["primary_candidate_id"] == "c1"


def test_export_report_payload_handles_available_and_missing_report(tmp_path):
    report_path = tmp_path / "report.json"
    report_path.write_text("{}", encoding="utf-8")

    path, ok_html, visible = _export_report_payload(report_path)
    missing_path, warn_html, missing_visible = _export_report_payload(tmp_path / "missing.json")

    assert path == str(report_path)
    assert visible is True
    assert "已准备" in ok_html
    assert missing_path is None
    assert missing_visible is False
    assert "暂无可导出" in warn_html
