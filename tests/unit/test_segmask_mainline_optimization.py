from __future__ import annotations

from scripts.run_segmask_mainline_optimization import (
    _find_variant,
    _gate,
    _rows,
    _runtime_from_best,
)
from src.utils.config import load_yaml


def test_segmask_mainline_config_defines_sequential_training_variants():
    config = load_yaml("configs/experiments/segmask_mainline_optimization.yml")
    assert config["experiment"]["runtime_config"] == "configs/inference/demo.yml"
    assert config["model"]["channels"] == 6
    variant_ids = [item["id"] for item in config["training_variants"]]
    assert variant_ids[:3] == ["focal_loss", "balanced_sampler", "label_smoothing"]
    assert "swa" in variant_ids


def test_gate_rejects_external_regressions():
    baseline = {
        "internal_lidc": {"metrics": {"auc": 0.84}},
        "external_lndb": {"metrics": {"auc": 0.85, "f1": 0.58, "sensitivity": 0.56}},
    }
    candidate = {
        "internal_lidc": {"metrics": {"auc": 0.85}},
        "external_lndb": {"metrics": {"auc": 0.86, "f1": 0.57, "sensitivity": 0.50}},
    }
    ok, reason = _gate(candidate, baseline, calibration_stage=False, sensitivity_drop_tolerance=0.03)
    assert ok is False
    assert reason == "external_f1_below_baseline"


def test_find_variant_supports_formalization_selection():
    config = load_yaml("configs/experiments/segmask_mainline_optimization.yml")
    variant = _find_variant(config, "balanced_sampler")
    assert variant["changed_factor"] == "sampler_only"


def test_runtime_updates_with_best_candidate():
    runtime = {
        "model_version": "roi-2p5d-convnext-small-segmask-fold0-demo-v1",
        "threshold": 0.4,
        "model_members": [{"id": "fold0", "fold": 0, "checkpoint_path": "a.pt", "channels": 6}],
    }
    stage = {
        "stage": "training_ablation",
        "best": {
            "id": "cutmix",
            "threshold": 0.42,
            "calibration": {"method": "platt", "a": 1.1, "b": -0.2},
            "members": [{"id": "fold0", "fold": 0, "checkpoint_path": "b.pt", "channels": 6}],
            "member_weights": [0.25, 0.75],
            "training_variant": {"id": "cutmix", "training": {"cutmix_alpha": 0.2}},
        },
    }
    updated = _runtime_from_best(runtime, stage, "mainline-trained")
    assert updated["model_version"] == "roi-2p5d-convnext-small-segmask-mainline-trained"
    assert updated["threshold"] == 0.42
    assert updated["threshold_source"] == "training_ablation:cutmix"
    assert updated["model_members"][0]["checkpoint_path"] == "b.pt"
    assert updated["member_weights"] == [0.25, 0.75]
    assert updated["training_context"]["variant_id"] == "cutmix"


def test_summary_rows_record_merge_and_drop_decisions():
    stages = [
        {
            "stage": "operating_point",
            "baseline": {
                "internal_lidc": {"metrics": {"auc": 0.84}},
                "external_lndb": {"metrics": {"auc": 0.85}},
            },
            "best": {"id": "identity_fixed"},
            "candidates": [
                {
                    "id": "identity_fixed",
                    "changed_factor": "threshold_calibration_only",
                    "internal_lidc": {"metrics": {"auc": 0.84}},
                    "external_lndb": {
                        "metrics": {"auc": 0.86, "f1": 0.59, "sensitivity": 0.56, "specificity": 0.94}
                    },
                    "promotion_passed": True,
                    "promotion_reason": "passed",
                }
            ],
        }
    ]
    rows = _rows(stages)
    assert rows[0]["decision"] == "merged"
    assert rows[0]["runtime_effect"] == "updates_runtime"
    assert rows[0]["lndb_auc_delta"] == 0.010000000000000009


def test_summary_rows_do_not_mark_non_best_passed_candidates_as_merged():
    stages = [
        {
            "stage": "candidate_operating_point",
            "baseline": {
                "internal_lidc": {"metrics": {"auc": 0.84}},
                "external_lndb": {"metrics": {"auc": 0.85}},
            },
            "best": {"id": "mixup_platt_best_f1"},
            "candidates": [
                {
                    "id": "mixup_identity_best_f1",
                    "changed_factor": "mixup_only_operating_point_rescue",
                    "internal_lidc": {"metrics": {"auc": 0.84}},
                    "external_lndb": {
                        "metrics": {"auc": 0.86, "f1": 0.59, "sensitivity": 0.56, "specificity": 0.94}
                    },
                    "promotion_passed": True,
                    "promotion_reason": "passed",
                },
                {
                    "id": "mixup_platt_best_f1",
                    "changed_factor": "mixup_only_operating_point_rescue",
                    "internal_lidc": {"metrics": {"auc": 0.84}},
                    "external_lndb": {
                        "metrics": {"auc": 0.87, "f1": 0.60, "sensitivity": 0.57, "specificity": 0.94}
                    },
                    "promotion_passed": True,
                    "promotion_reason": "passed",
                },
            ],
        }
    ]
    rows = _rows(stages)
    assert rows[0]["decision"] == "passed_not_selected"
    assert rows[0]["runtime_effect"] == "report_only"
    assert rows[1]["decision"] == "merged"
