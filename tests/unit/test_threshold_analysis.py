from scripts.run_convnext_small_three_stage_ablation import _candidate_threshold
from src.metrics.classification import binary_metrics, pr_curve_points, roc_curve_points
from src.metrics.thresholds import choose_threshold_by_f1, threshold_analysis


def test_threshold_analysis_includes_auc_curves_and_sweep():
    y_true = [0, 0, 1, 1]
    y_score = [0.1, 0.3, 0.7, 0.9]
    metrics = binary_metrics(y_true, y_score, threshold=0.5)
    analysis = threshold_analysis(y_true, y_score, selected_threshold=0.5)
    assert metrics["auc"] == 1.0
    assert metrics["average_precision"] == 1.0
    assert analysis["source"] == "runtime_config_fixed_threshold"
    assert analysis["selected_threshold"] == 0.5
    assert analysis["sweep"]
    assert roc_curve_points(y_true, y_score)
    assert pr_curve_points(y_true, y_score)


def test_threshold_selection_modes():
    y_true = [0, 0, 1, 1]
    y_score = [0.1, 0.4, 0.6, 0.9]
    assert choose_threshold_by_f1(y_true, y_score) in {0.45, 0.5, 0.55, 0.6}
    assert _candidate_threshold(y_true, y_score, "fixed", 0.5) == 0.5
    assert 0.05 <= _candidate_threshold(y_true, y_score, "youden", 0.5) <= 0.95
    assert 0.05 <= _candidate_threshold(y_true, y_score, "high_sensitivity", 0.5) <= 0.95
