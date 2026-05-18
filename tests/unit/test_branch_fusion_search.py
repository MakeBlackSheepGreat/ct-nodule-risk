from pathlib import Path

from scripts.run_branch_fusion_search import _baseline_index, _best, _search_indices


def test_branch_fusion_best_uses_internal_priority_before_external():
    candidates = [
        {
            "id": "external_better_but_internal_worse",
            "promotion_passed": True,
            "internal_lidc": {"metrics": {"auc": 0.8400, "average_precision": 0.8000}},
            "external_lndb": {"metrics": {"auc": 0.9000, "f1": 0.6200}},
        },
        {
            "id": "internal_better",
            "promotion_passed": True,
            "internal_lidc": {"metrics": {"auc": 0.8450, "average_precision": 0.7900}},
            "external_lndb": {"metrics": {"auc": 0.8800, "f1": 0.6000}},
        },
    ]

    best = _best(candidates)

    assert best is not None
    assert best["id"] == "internal_better"


def test_branch_fusion_best_uses_internal_average_precision_as_tiebreaker():
    candidates = [
        {
            "id": "higher_internal_ap",
            "promotion_passed": True,
            "internal_lidc": {"metrics": {"auc": 0.8450, "average_precision": 0.8100}},
            "external_lndb": {"metrics": {"auc": 0.8750, "f1": 0.5900}},
        },
        {
            "id": "lower_internal_ap",
            "promotion_passed": True,
            "internal_lidc": {"metrics": {"auc": 0.8450, "average_precision": 0.8000}},
            "external_lndb": {"metrics": {"auc": 0.8900, "f1": 0.6200}},
        },
    ]

    best = _best(candidates)

    assert best is not None
    assert best["id"] == "higher_internal_ap"


def test_branch_fusion_baseline_index_uses_configured_branch():
    branch_ids = ["a", "current_6ch_mainline", "b"]
    config = {"search": {"baseline_branch_id": "current_6ch_mainline"}}

    assert _baseline_index(branch_ids, config) == 1


def test_branch_fusion_search_indices_skip_excluded_branches():
    branch_ids = ["current_6ch_mainline", "five_ch_a", "five_ch_b"]
    config = {
        "branches": [
            {"id": "current_6ch_mainline", "include_in_search": False},
            {"id": "five_ch_a"},
            {"id": "five_ch_b"},
        ]
    }

    assert _search_indices(branch_ids, config) == [1, 2]


def test_branch_fusion_config_can_override_prediction_cache_dir(tmp_path: Path, monkeypatch):
    from scripts import run_branch_fusion_search as mod

    calls: list[Path] = []

    def fake_read_branch_rows(branch, folds):
        row = {"sample_id": "case-001", "input_path": "dummy.npz", "label": 1, "fold": 0}
        return [row], [row]

    def fake_branch_scores(*, branch, rows, defaults, cache_dir, dataset_id, fold_specific):
        calls.append(cache_dir)
        return [0.9]

    monkeypatch.setattr(mod, "_read_branch_rows", fake_read_branch_rows)
    monkeypatch.setattr(mod, "_branch_scores", fake_branch_scores)

    config = {
        "data": {"folds": [0]},
        "defaults": {},
        "experiment": {"output_dir": str(tmp_path / "out")},
        "cache": {"prediction_cache_dir": str(tmp_path / "shared-cache")},
        "branches": [
            {"id": "branch_a", "members": [{"fold": 0}]},
            {"id": "branch_b", "members": [{"fold": 0}]},
        ],
    }

    _, _, internal, external, branch_ids = mod._aligned_branch_matrices(config)

    assert internal.shape == (1, 2)
    assert external.shape == (1, 2)
    assert branch_ids == ["branch_a", "branch_b"]
    assert calls
    assert all(path == tmp_path / "shared-cache" for path in calls)
