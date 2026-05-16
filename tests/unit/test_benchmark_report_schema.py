from src.reports.benchmark import build_benchmark_report


def test_benchmark_report_has_required_fields():
    report = build_benchmark_report(
        "run1",
        "configs/inference/demo.yml",
        {"manifest_path": "m.csv", "manifest_hash": "abc", "config_hash": "def"},
        "pred.csv",
        [],
        "model",
    )
    for key in ["run_id", "config_hash", "manifest_hash", "prediction_csv", "repeatability_tolerance"]:
        assert key in report
