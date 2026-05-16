from src.preprocess.candidate_package import load_candidate_manifest, validate_candidate_manifest
from src.preprocess.candidate_quality import candidate_quality_errors


def test_candidate_quality_accepts_fixture_package():
    manifest = load_candidate_manifest("tests/fixtures/accepted_candidate_package")
    assert candidate_quality_errors(manifest) == []
    assert validate_candidate_manifest(manifest) == []


def test_candidate_quality_blocks_low_quality_package():
    manifest = load_candidate_manifest("tests/fixtures/low_quality_candidate_package")
    errors = candidate_quality_errors(manifest)
    assert "candidate_confidence_low" in errors
    assert "candidate_roi_or_mask_missing" in errors
    assert "candidate_geometry_invalid" in errors
