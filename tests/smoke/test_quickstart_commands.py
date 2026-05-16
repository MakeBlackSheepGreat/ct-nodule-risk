from pathlib import Path


def test_quickstart_commands_reference_existing_entrypoints():
    readme = Path("README_EN.md").read_text(encoding="utf-8")
    for path in [
        "check_env.py",
        "scripts\\extract_lidc_annotations.py",
        "scripts\\preprocess_lidc.py",
        "scripts\\preprocess_lidc_3d.py",
        "scripts\\make_roi_dataset.py",
        "scripts\\make_roi_volume_dataset.py",
        "scripts\\audit_3d_data_and_configs.py",
        "scripts\\train_roi_3d_classifier.py",
        "scripts\\train_3d_models_fold0.py",
        "scripts\\train_all_paper_models_fold0.py",
        "scripts\\train_convnext_family_fold0.py",
        "scripts\\evaluate_auc_optimization.py",
        "scripts\\evaluate_convnext_small_ablation_lidc_lndb.py",
        "scripts\\preprocess_lndb_roi.py",
        "scripts\\train_convnext_small_5fold.py",
        "scripts\\benchmark_lidc.py",
        "check_all.py",
    ]:
        assert path in readme
    for path in [
        "check_env.py",
        "scripts/extract_lidc_annotations.py",
        "scripts/preprocess_lidc.py",
        "scripts/preprocess_lidc_3d.py",
        "scripts/make_roi_dataset.py",
        "scripts/make_roi_volume_dataset.py",
        "scripts/audit_3d_data_and_configs.py",
        "scripts/train_roi_3d_classifier.py",
        "scripts/train_3d_models_fold0.py",
        "scripts/train_all_paper_models_fold0.py",
        "scripts/train_convnext_family_fold0.py",
        "scripts/evaluate_auc_optimization.py",
        "scripts/evaluate_convnext_small_ablation_lidc_lndb.py",
        "scripts/preprocess_lndb_roi.py",
        "scripts/train_convnext_small_5fold.py",
        "scripts/benchmark_lidc.py",
        "check_all.py",
    ]:
        assert Path(path).exists()
