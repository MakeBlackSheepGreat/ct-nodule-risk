from app.main import analyze_file


def test_demo_blocks_full_ct_placeholder():
    result = analyze_file("tests/fixtures/blocked_full_ct_placeholder.mhd")
    assert result["status"] == "quality_blocked"
    assert result["risk_category"] == "unavailable"
    assert any(warning["code"] == "not_roi_input" for warning in result["warnings"])
