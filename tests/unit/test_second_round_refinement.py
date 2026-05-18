from pathlib import Path

from scripts.run_second_round_refinement import (
    _apply_best_to_runtime,
    _normalize_old_candidate,
    _second_round_gate,
    _summary_rows,
)


def test_second_round_gate_allows_internal_auc_drop_within_tolerance():
    baseline = {
        "internal_lidc": {"metrics": {"auc": 0.84}},
        "external_lndb": {"metrics": {"auc": 0.86, "f1": 0.60, "sensitivity": 0.70}},
    }
    candidate = {
        "internal_lidc": {"metrics": {"auc": 0.76}},
        "external_lndb": {"metrics": {"auc": 0.861, "f1": 0.60, "sensitivity": 0.68}},
    }

    ok, reason = _second_round_gate(
        candidate,
        baseline,
        internal_auc_tolerance=0.10,
        sensitivity_drop_tolerance=0.03,
    )

    assert ok is True
    assert reason == "passed"


def test_second_round_gate_rejects_external_auc_regression_even_with_internal_tolerance():
    baseline = {
        "internal_lidc": {"metrics": {"auc": 0.84}},
        "external_lndb": {"metrics": {"auc": 0.86, "f1": 0.60, "sensitivity": 0.70}},
    }
    candidate = {
        "internal_lidc": {"metrics": {"auc": 0.75}},
        "external_lndb": {"metrics": {"auc": 0.859, "f1": 0.61, "sensitivity": 0.70}},
    }

    ok, reason = _second_round_gate(
        candidate,
        baseline,
        internal_auc_tolerance=0.10,
        sensitivity_drop_tolerance=0.03,
    )

    assert ok is False
    assert reason == "external_lndb_auc_below_baseline"


def test_normalize_old_candidate_marks_missing_5fold_as_blocked():
    baseline = {
        "internal_lidc": {"metrics": {"auc": 0.84}},
        "external_lndb": {"metrics": {"auc": 0.86}},
    }
    candidate = {
        "id": "mixup_fold0",
        "changed_factor": "mixup_only",
        "members": [{"id": "m0", "fold": 0}],
        "internal_lidc": {"metrics": {"auc": 0.85}},
        "external_lndb": {"metrics": {"auc": 0.87, "f1": 0.61}},
    }

    row = _normalize_old_candidate(
        source_report=Path("artifacts/reports/segmask_mainline_optimization/training_ablation_summary.json"),
        source_stage="training_ablation",
        candidate=candidate,
        baseline=baseline,
    )

    assert row["status"] == "blocked_missing_5fold"
    assert row["available_fold_count"] == 1
    assert row["requires_full_5fold_rerun"] is True
    assert row["promotion_reason"] == "missing_full_5fold_only_1_fold_available"


def test_apply_best_to_runtime_preserves_candidate_member_weights():
    runtime = {
        "model_version": "roi-mainline",
        "threshold": 0.3,
        "model_members": [{"id": "old0", "fold": 0, "checkpoint_path": "old0.pt", "channels": 6}],
    }
    stage = {
        "stage": "mixup_5fold",
        "best": {
            "id": "mixup_blend_5fold",
            "threshold": 0.28,
            "calibration": {"method": "platt", "a": 0.9, "b": -0.2},
            "members": [
                {"id": "f0a", "fold": 0, "checkpoint_path": "a.pt", "channels": 6},
                {"id": "f0b", "fold": 0, "checkpoint_path": "b.pt", "channels": 6},
            ],
            "member_weights": [0.5, 0.5],
            "training_variant": {"id": "mixup_recipe_5fold", "training": {"mixup_alpha": 0.2}},
        },
    }

    updated = _apply_best_to_runtime(runtime, stage)

    assert updated["threshold"] == 0.28
    assert updated["member_weights"] == [0.5, 0.5]
    assert updated["threshold_source"] == "mixup_5fold:mixup_blend_5fold"
    assert updated["training_context"]["variant_id"] == "mixup_recipe_5fold"


def test_summary_rows_marks_only_best_passing_candidate_as_merged():
    stages = [
        {
            "stage": "mixup_5fold",
            "baseline": {
                "internal_lidc": {"metrics": {"auc": 0.84}},
                "external_lndb": {"metrics": {"auc": 0.86, "f1": 0.60, "sensitivity": 0.70}},
            },
            "best": {"id": "b"},
            "candidates": [
                {
                    "id": "a",
                    "changed_factor": "full_5fold_base_recipe",
                    "promotion_passed": True,
                    "promotion_reason": "passed",
                    "status": "completed",
                    "internal_lidc": {"metrics": {"auc": 0.845}},
                    "external_lndb": {"metrics": {"auc": 0.861, "f1": 0.60, "sensitivity": 0.70}},
                },
                {
                    "id": "b",
                    "changed_factor": "full_5fold_mixup_blend",
                    "promotion_passed": True,
                    "promotion_reason": "passed",
                    "status": "completed",
                    "internal_lidc": {"metrics": {"auc": 0.846}},
                    "external_lndb": {"metrics": {"auc": 0.862, "f1": 0.61, "sensitivity": 0.70}},
                },
            ],
        }
    ]

    rows = _summary_rows(stages)

    assert rows[0]["decision"] == "passed_not_selected"
    assert rows[0]["runtime_effect"] == "report_only"
    assert rows[1]["decision"] == "merged"
    assert rows[1]["runtime_effect"] == "updates_runtime"
