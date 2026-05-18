from scripts.run_mainline_four_point_optimization import (
    _apply_best_to_runtime,
    _gate,
    _summary_rows,
)


def test_four_point_gate_rejects_external_f1_regression():
    baseline = {
        "internal_lidc": {"metrics": {"auc": 0.84}},
        "external_lndb": {"metrics": {"auc": 0.86, "f1": 0.60, "sensitivity": 0.65}},
    }
    candidate = {
        "internal_lidc": {"metrics": {"auc": 0.85}},
        "external_lndb": {"metrics": {"auc": 0.87, "f1": 0.59, "sensitivity": 0.65}},
    }

    ok, reason = _gate(candidate, baseline, calibration_stage=False, sensitivity_drop_tolerance=0.03)

    assert ok is False
    assert reason == "external_f1_below_baseline"


def test_apply_best_to_runtime_records_mask_and_fusion_updates():
    runtime = {
        "model_version": "mainline",
        "threshold_source": "baseline",
        "input_channels": 6,
        "model_members": [{"id": "m0", "fold": 0, "timm_name": "convnext_small.fb_in1k"}],
    }
    stage = {
        "stage": "logit_fusion",
        "best": {
            "id": "logit_stack_l2",
            "fusion": {"method": "logit_stack", "coefficients": [0.4, 0.6], "intercept": 0.1},
            "calibration": {"method": "identity", "status": "stacking_output_probability"},
        },
    }

    updated = _apply_best_to_runtime(runtime, stage)

    assert updated["model_version"] == "mainline-logit_fusion"
    assert updated["threshold_source"] == "logit_fusion:logit_stack_l2"
    assert updated["fusion"]["method"] == "logit_stack"
    assert updated["calibration"]["status"] == "stacking_output_probability"


def test_summary_rows_marks_only_best_as_merged():
    stages = [
        {
            "stage": "quality_gate",
            "baseline": {
                "internal_lidc": {"metrics": {"auc": 0.84, "f1": 0.70}},
                "external_lndb": {"metrics": {"auc": 0.86, "f1": 0.60, "sensitivity": 0.65, "specificity": 0.90}},
            },
            "best": {"id": "b"},
            "candidates": [
                {
                    "id": "a",
                    "changed_factor": "mask_quality_gate_only",
                    "promotion_passed": True,
                    "promotion_reason": "passed",
                    "internal_lidc": {"metrics": {"auc": 0.85, "f1": 0.71}},
                    "external_lndb": {"metrics": {"auc": 0.87, "f1": 0.61, "sensitivity": 0.65, "specificity": 0.90}},
                },
                {
                    "id": "b",
                    "changed_factor": "mask_quality_gate_only",
                    "promotion_passed": True,
                    "promotion_reason": "passed",
                    "internal_lidc": {"metrics": {"auc": 0.86, "f1": 0.72}},
                    "external_lndb": {"metrics": {"auc": 0.88, "f1": 0.62, "sensitivity": 0.66, "specificity": 0.90}},
                },
            ],
        }
    ]

    rows = _summary_rows(stages)

    assert rows[0]["decision"] == "dropped"
    assert rows[1]["decision"] == "merged"
