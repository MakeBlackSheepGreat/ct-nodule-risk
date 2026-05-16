from src.preprocess.input_validation import detect_input_type, validate_input


def test_detect_full_ct_volume_as_not_roi():
    assert detect_input_type("scan.mhd") == "volume_file"


def test_detect_roi_image():
    assert detect_input_type("roi.png") == "roi_image"


def test_accepts_roi_and_candidate_packages():
    roi_package = validate_input("tests/fixtures/accepted_roi_package")
    candidate_package = validate_input("tests/fixtures/accepted_candidate_package")
    assert roi_package.accepted is True
    assert roi_package.input_type == "roi_package"
    assert candidate_package.accepted is True
    assert candidate_package.input_type == "candidate_package"


def test_rejects_invalid_and_blocks_full_ct_placeholder():
    invalid = validate_input("tests/fixtures/invalid_input.txt")
    full_ct = validate_input("tests/fixtures/blocked_full_ct_placeholder.mhd")
    assert invalid.accepted is False
    assert invalid.status == "invalid_input"
    assert full_ct.accepted is False
    assert full_ct.status == "quality_blocked"
