from src.metrics.classification import binary_metrics


def test_binary_metrics_include_required_fields():
    metrics = binary_metrics([0, 1, 1, 0], [0.1, 0.8, 0.6, 0.4], threshold=0.5)
    assert metrics["confusion_matrix"] == [[2, 0], [0, 2]]
    assert metrics["sensitivity"] == 1.0
    assert metrics["specificity"] == 1.0
