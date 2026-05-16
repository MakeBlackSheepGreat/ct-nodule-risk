from src.metrics.calibration import apply_calibration, brier_score, fit_platt


def test_platt_calibration_is_serializable_and_bounded():
    y_true = [0, 0, 1, 1]
    y_score = [0.1, 0.2, 0.8, 0.9]
    calibration = fit_platt(y_true, y_score)
    calibrated = apply_calibration(y_score, calibration)
    assert calibration["method"] == "platt"
    assert set(calibration) >= {"a", "b", "status"}
    assert all(0.0 <= item <= 1.0 for item in calibrated)
    assert calibrated == sorted(calibrated)


def test_brier_score_prefers_better_probabilities():
    assert brier_score([0, 1], [0.1, 0.9]) < brier_score([0, 1], [0.4, 0.6])
