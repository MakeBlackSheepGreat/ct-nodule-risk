from src.datasets.leakage import leakage_report
from src.datasets.splits import make_patient_folds


def test_patient_folds_keep_patient_in_one_fold():
    rows = [
        {"case_id": "c1", "patient_id": "p1"},
        {"case_id": "c2", "patient_id": "p1"},
        {"case_id": "c3", "patient_id": "p2"},
        {"case_id": "c4", "patient_id": "p3"},
    ]
    split_rows, summary = make_patient_folds(rows, folds=2, seed=7)
    assert summary["strategy"] == "patient_level_kfold"
    p1_folds = {row["fold"] for row in split_rows if row["patient_id"] == "p1"}
    assert len(p1_folds) == 1
    assert leakage_report(split_rows)["leakage_detected"] is False


def test_leakage_report_flags_cross_fold_patient():
    rows = [
        {"case_id": "c1", "patient_id": "p1", "fold": "0"},
        {"case_id": "c2", "patient_id": "p1", "fold": "1"},
        {"case_id": "c3", "patient_id": "p2", "fold": "1"},
    ]
    report = leakage_report(rows)
    assert report["leakage_detected"] is True
    assert report["leaked_patients"] == {"p1": ["0", "1"]}
