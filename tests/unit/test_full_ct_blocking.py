from src.preprocess.input_validation import detect_input_type, validate_input


def test_full_ct_placeholder_is_detected_and_blocked():
    assert detect_input_type("tests/fixtures/blocked_full_ct_placeholder.mhd") == "volume_file"
    result = validate_input("tests/fixtures/blocked_full_ct_placeholder.mhd")
    assert result.accepted is False
    assert result.status == "quality_blocked"
    assert any(item["code"] == "not_roi_input" for item in result.warnings)
