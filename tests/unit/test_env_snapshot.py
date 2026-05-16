from check_env import EXPECTED_CONDA_ENV, detected_conda_env, snapshot


def test_env_snapshot_records_expected_conda_env(monkeypatch):
    monkeypatch.setenv("CONDA_DEFAULT_ENV", EXPECTED_CONDA_ENV)
    report = snapshot()
    assert report["expected_conda_env"] == "PN-RISK"
    assert report["conda_env"] == "PN-RISK"
    assert report["conda_env_matches"] is True


def test_env_detection_accepts_prefix_name(monkeypatch):
    monkeypatch.setenv("CONDA_DEFAULT_ENV", "base")
    monkeypatch.setattr("sys.prefix", f"C:/Users/example/.conda/envs/{EXPECTED_CONDA_ENV}")
    report = detected_conda_env()
    assert report["active_prefix_name"] == EXPECTED_CONDA_ENV
    assert report["conda_env_matches"] is True
