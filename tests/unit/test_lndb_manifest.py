from pathlib import Path

from src.datasets.lndb_manifest import (
    build_lndb_labeled_manifest,
    build_lndb_test_manifest,
    clean_binary_label_from_score,
    summarize_lndb_labeled_manifest,
    summarize_lndb_manifest,
)


def test_lndb_manifest_uses_frozen_unlabeled_volume_inputs(tmp_path: Path):
    root = tmp_path / "LDNb"
    (root / "data0").mkdir(parents=True)
    (root / "data0" / "LNDb-0006.mhd").write_text("ObjectType = Image\n", encoding="utf-8")
    (root / "testNodules.csv").write_text(
        "LNDbID,FindingID,x,y,z\n6,1,-28.2,-93.7,30\n",
        encoding="utf-8",
    )
    rows = build_lndb_test_manifest(root)
    assert rows[0]["case_id"] == "lndb_0006"
    assert rows[0]["patient_id"] == "lndb_0006"
    assert rows[0]["input_type"] == "volume_file"
    assert rows[0]["permitted_use"] == "external_frozen"
    assert rows[0]["label"] == ""
    assert rows[0]["input_path"].endswith("LNDb-0006.mhd")
    summary = summarize_lndb_manifest(rows)
    assert summary["label_availability"] == "none"
    assert summary["direct_risk_grading"] == "blocked_until_candidate_localization"


def test_lndb_clean_binary_label_mapping_is_strict():
    assert clean_binary_label_from_score("1.0") == ("0", "clean_binary")
    assert clean_binary_label_from_score("2") == ("0", "clean_binary")
    assert clean_binary_label_from_score("4.0") == ("1", "clean_binary")
    assert clean_binary_label_from_score("5") == ("1", "clean_binary")
    assert clean_binary_label_from_score("3.0") == ("", "uncertain_or_fractional_label_excluded")
    assert clean_binary_label_from_score("2.5") == ("", "uncertain_or_fractional_label_excluded")
    assert clean_binary_label_from_score("") == ("", "label_missing")


def test_lndb_labeled_manifest_uses_external_frozen_boundary(tmp_path: Path):
    root = tmp_path / "LDNb"
    (root / "data0").mkdir(parents=True)
    (root / "data0" / "LNDb-0001.mhd").write_text("ObjectType = Image\n", encoding="utf-8")
    (root / "allNods.csv").write_text(
        "LNDbID,FindingID,x,y,z,Malignancy\n"
        "1,1,-44.2,-119.0,-37.5,1.0\n"
        "1,2,25.8,-126.9,-45.5,4.0\n"
        "1,3,25.8,-126.9,-45.5,3.0\n",
        encoding="utf-8",
    )
    rows = build_lndb_labeled_manifest(root)
    assert len(rows) == 2
    assert {row["label"] for row in rows} == {"0", "1"}
    assert {row["permitted_use"] for row in rows} == {"external_labeled_frozen"}
    assert all(row["input_type"] == "volume_file" for row in rows)
    summary = summarize_lndb_labeled_manifest(rows)
    assert summary["label_availability"] == "binary"
    assert summary["direct_risk_grading"] == "blocked_until_candidate_roi_preprocessing"
