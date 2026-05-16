from src.reports.failures import summarize_failures


def test_failure_summary_limits_duplicate_case_ids():
    rows = [
        {"case_id": "c1", "status": "quality_blocked"},
        {"case_id": "c1", "status": "quality_blocked"},
        {"case_id": "c2", "status": "completed"},
    ]
    summary = summarize_failures(rows)
    assert summary["failed_count"] == 2
    assert summary["failed_case_count"] == 1
    assert summary["failed_case_ids_sample"] == ["c1"]
    assert summary["failed_case_ids_truncated"] is False
