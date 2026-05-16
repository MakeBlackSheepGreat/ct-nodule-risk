from app.main import analyze_demo_case


def test_demo_single_case_fixture_returns_completed_result():
    result = analyze_demo_case("fixture_roi_001")
    assert result["status"] == "completed"
    assert result["report_path"]
    assert result["disclaimer_shown"] is True
