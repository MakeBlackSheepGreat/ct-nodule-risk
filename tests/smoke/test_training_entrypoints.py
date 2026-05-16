from pathlib import Path

from src.models.roi_3d_classifier_training import MAINLINE_3D_MODEL_FAMILY, build_3d_training_plan
from src.models.roi_classifier_training import MAINLINE_MODEL_FAMILY, build_training_plan


def test_training_configs_exist():
    assert Path("configs/train/radiomics_logreg.yml").exists()
    assert Path("configs/train/roi_2p5d_resnet18.yml").exists()
    assert Path("configs/train/roi_2p5d_convnext_tiny.yml").exists()
    assert Path("configs/train/roi_3d_monai_resnet18.yml").exists()
    assert Path("configs/experiments/all_paper_models_fold0.yml").exists()
    assert Path("configs/experiments/3d_models_fold0.yml").exists()
    assert Path("configs/experiments/convnext_family_fold0.yml").exists()


def test_roi_classifier_training_plan_dry_run_is_available():
    plan = build_training_plan("configs/train/roi_2p5d_convnext_tiny.yml", dry_run=True)
    assert plan["model_family"] == MAINLINE_MODEL_FAMILY
    assert plan["selected_role"] == "mainline_classification_model"
    assert "candidate_route" in plan


def test_3d_roi_classifier_training_plan_dry_run_is_available():
    plan = build_3d_training_plan("configs/train/roi_3d_monai_resnet18.yml", dry_run=True)
    assert plan["model_family"] == MAINLINE_3D_MODEL_FAMILY
    assert plan["patch_shape"] == [1, 64, 128, 128]
    assert "blocking_reasons" in plan
