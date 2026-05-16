# Reproducible CT Nodule Risk System

This project implements the pulmonary nodule route of Topic 3: intelligent classification, lesion localization evidence, and quantitative analysis for chest CT. The goal is a reproducible research prototype with a local demo and a batch benchmark, not a standalone checkpoint.

Fixed safety disclaimer:

```text
Research prototype only. This result is not a clinical diagnosis and must not replace physician review.
```

## Current Status

| Area | Status | Conclusion |
| --- | --- | --- |
| Demo / Benchmark | React/TypeScript demo and benchmark are runnable | The demo calls `CTNoduleInferenceService` through FastAPI; benchmark still uses `configs/inference/demo.yml` directly |
| Project mainline runtime | 2.5D ROI ConvNeXt-Small plus ROI mask as the sixth channel | `roi-2p5d-convnext-small-segmask-mainline-mixup-blend` is the current demo mainline: original 6-channel fold0 plus mixup fold0, 50/50 weighted |
| 2.5D single models | Fold0 sweep completed | ConvNeXt-Small fold0 AUC `0.8183` |
| 2.5D robustness | ConvNeXt-Small 5-fold completed | AUC mean `0.8262`, std `0.0079` |
| 6-channel mainline optimization | Operating point merged; mixup blend merged | Direct mixup was not enough, but a 50/50 original + mixup blend passed the gate and is now runtime |
| 3D data | Formal 1mm ROI volume gate passed | Uniform spacing, shape, contour masks, and no leakage |
| 3D models | Two fold0 models completed | ResNet18 AUC `0.7777`, DenseNet121 AUC `0.7422`; later training was stopped |
| ROI segmenter | Fold0 lightweight U-Net training completed | LIDC contour-derived ROI mask Dice `0.8491`; wired into demo visualization |
| ROI mask classification ablation | Fold0 + LDNb frozen validation completed | The 6-channel mask model improved fold0 internal and LDNb labeled AUC over the same-source 5-channel control and is now the project mainline |
| DICOM demo input | Single `.dcm` and DICOM folder upload are supported | The demo now shows lung-aware candidate localization, trained ROI segmentation, candidate-mask previews, and Grad-CAM before the 2.5D mainline classifier; locations require human review |
| Full CT direct grading | Still not a formal claim | Full-volume direct grading is not claimed without a validated candidate detection or segmentation gate |
| LDNb external validation | labeled ROI frozen evaluation completed | Current mixup-blend demo: AUC `0.8726`, F1 `0.6069`, sensitivity `0.6471`, specificity `0.9241`; `503` labeled ROI rows |

LDNb labeled results are external-style robustness validation only. They are not used for training, threshold selection, ensemble weighting, or reverse tuning. LDNb test has no labels, so it cannot produce AUC/F1. No result is clinical evidence.

## Quick Start

Use the `PN-RISK` Conda environment:

```powershell
conda env create -f environment.yml
conda activate PN-RISK

python check_env.py --strict
python -m ruff check .
python -m pytest tests\smoke\test_quickstart_commands.py tests\unit\test_config_loading.py -q
```

Start the backend API:

```powershell
python app\main.py --config configs\inference\demo.yml --host 127.0.0.1 --port 8000
```

Start the React/TypeScript frontend:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173/`. In development, Vite proxies `/api/*` to `127.0.0.1:8000`; after `npm run build`, the backend also serves `frontend/dist` as the static frontend.

Run the smoke benchmark:

```powershell
python scripts\benchmark_lidc.py `
  --config configs\inference\demo.yml `
  --manifest data\interim\benchmark\lidc_benchmark_manifest.example.csv `
  --output artifacts\reports\lidc_benchmark.json
```

Note: `artifacts/reports/lidc_benchmark.json` is a smoke benchmark artifact and has been rerun with the current 6-channel demo runtime. It checks the entry point and report pipeline only; it is not a formal performance claim.

## Architecture

```text
app/                         # FastAPI API, runtime adapter, and compatibility launcher
frontend/                    # React + TypeScript + Vite frontend
configs/                     # Data, preprocess, train, inference, and experiment configs
src/                         # Shared library code
scripts/                     # CLI entry points
tests/                       # Unit / integration / smoke / fixtures
docs/                        # Research, architecture, privacy, reporting, performance docs
data/                        # Local manifests and generated data products
artifacts/                   # Local reports, checkpoints, release files, visual evidence
packaging/                   # Packaging notes and exclusion list
```

Core boundaries:

- The React frontend only handles upload, state, and rendering; probability, risk category, candidate selection, warnings, and report paths come from the FastAPI backend.
- The FastAPI backend and benchmark both call `src.engine.inference.CTNoduleInferenceService`.
- UI code does not duplicate thresholding, risk mapping, candidate selection, warnings, or reporting logic.
- `configs/inference/demo.yml` is the promoted runtime authority.
- DICOM inputs must pass through candidate localization first; the current demo uses lung-aware heuristic candidate localization, candidate-mask overlays, and Grad-CAM heatmaps, and clearly marks the result as review-required.

## Data And Labels

| Dataset | Local Role | Current Use | Summary |
| --- | --- | --- | --- |
| LIDC-IDRI | train / internal validation | ROI classification, 3D ROI volume, patient-level 5-fold | local copy has `243851` DICOM and `1319` XML files |
| LDNb test | frozen external test | unlabeled frozen inference, submission-format and quality checks | manifest has `2900` rows and `58` cases; no AUC/F1 |
| LDNb labeled | external-style robustness | labeled external validation from `allNods.csv` / `trainNodules_gt.csv` | `503` ROI rows, label 0: `435`, label 1: `68`; frozen evaluation only |

Current clean-binary label rule:

```text
malignancy 1/2 -> label 0
malignancy 4/5 -> label 1
malignancy 3 or missing -> excluded from clean-binary training
```

### 2.5D ROI Dataset

| Item | Value |
| --- | --- |
| Samples | `4354` |
| Patients | `827` |
| Labels | label 0: `2677`; label 1: `1677` |
| Folds | fold0: `834`; fold1: `836`; fold2: `918`; fold3: `876`; fold4: `890` |
| Shape | `(5, 224, 224)` |
| Meaning | five CT slices around the nodule center, HU-windowed and normalized |
| Metadata | `data/processed/metadata/lidc_roi_dataset.csv` |

### Formal 1mm 3D ROI Volume Dataset

| Item | Value |
| --- | --- |
| Audit status | `passed_formal_3d_gate` |
| Samples | `4209` |
| Patients | `825` |
| Labels | label 0: `2582`; label 1: `1627` |
| Folds | fold0: `796`; fold1: `825`; fold2: `908`; fold3: `869`; fold4: `811` |
| Shape | `(1, 64, 128, 128)` |
| Spacing | z/y/x all resampled to `1.0 mm` |
| Mask | 3D masks derived from LIDC XML `edgeMap` contours |
| Audit report | `artifacts/reports/three_d_data_config_audit.json` |

The formal 3D pipeline requested `4254` clean-binary samples, processed `4209`, and skipped `45`. Skips were mainly insufficient XML contour coordinates, a few masks outside the patch, and a few missing DICOM series. The old `data/processed/roi_volume_npz/` directory belongs to the pre-fix exploratory 3D data and is no longer formal evidence.

### ROI Mask Classification Ablation Datasets

To test whether ROI segmentation improves classification, this round generated same-source 2.5D inputs from the formal 1mm 3D ROI dataset:

| Dataset | Metadata | Samples | Input shape | Mask source |
| --- | --- | ---: | --- | --- |
| LIDC 5-channel control | `data/processed/metadata/lidc_roi_2p5d_from_3d_dataset.csv` | `4209` | `(5,224,224)` | no mask |
| LIDC 6-channel mask | `data/processed/metadata/lidc_roi_2p5d_segmask_dataset.csv` | `4209` | `(6,224,224)` | LIDC XML `edgeMap` contour-derived mask |
| LDNb 6-channel mask | `data/processed/metadata/lndb_labeled_roi_segmask_preprocessed.csv` | `503` | `(6,224,224)` | frozen ROI U-Net predicted mask |

Build report: `artifacts/reports/segmask_classification/segmask_dataset_build_report.json`. The current demo runtime now runs the ROI segmenter on each candidate ROI and appends the binary mask as the sixth classification channel.

## Runtime Mainline

Current demo runtime config, synchronized with `configs/inference/demo.yml`:

```yaml
runtime:
  model_version: roi-2p5d-convnext-small-segmask-mainline-mixup-blend
  model_family: roi_2p5d_convnext_small_segmask
  input_channels: 6
  base_input_channels: 5
  candidate_roi_channels: 5
  candidate_localization_method: lung_aware_connected_component_v1
  segmentation_enabled: true
  segmenter_model_family: roi_2p5d_unet_segmenter
  segmenter_checkpoint: artifacts/checkpoints/roi-2p5d-unet-segmenter_fold0_best.pt
  segmenter_threshold: 0.5
  classification_mask_channel_enabled: true
  classification_mask_channel_source: "roi_2p5d_unet_segmenter_binary_mask"
  threshold: 0.3
  threshold_source: "candidate_blend:mixup_blend0.50_platt_best_f1"
  tta_views:
    - {name: identity, crop_pct: 0.90}
    - {name: hflip, crop_pct: 0.90}
    - {name: identity, crop_pct: 0.95}
    - {name: hflip, crop_pct: 0.95}
    - {name: identity, crop_pct: 1.00}
    - {name: hflip, crop_pct: 1.00}
  calibration:
    method: platt
    a: 0.8642214634316767
    b: -0.5131094687465018
    status: fitted_lidc_oof_only
  model_members:
    - id: convnext_small_segmask_fold0
      fold: 0
      timm_name: convnext_small.fb_in1k
      checkpoint_path: artifacts/checkpoints/roi-convnext-small-segmask_20260515T154203Z_fold0.pt
      channels: 6
    - id: roi-convnext-small-segmask_20260516T161954Z_fold0
      fold: 0
      timm_name: convnext_small.fb_in1k
      checkpoint_path: artifacts/checkpoints/roi-convnext-small-segmask_20260516T161954Z_fold0.pt
      channels: 6
  member_weight_source: "candidate_blend"
  member_weights:
    - 0.5
    - 0.5
```

Why this is the mainline:

- ConvNeXt-Small is the best fold0 single downloadable backbone on the current 2.5D ROI pipeline.
- ConvNeXt-Small completed 5-fold internal validation and is more stable than the previous ConvNeXt-Tiny run.
- The current demo runtime uses threshold `0.3` from `candidate_blend:mixup_blend0.50_platt_best_f1`; calibration is Platt fitted on LIDC OOF-style scores only.
- DICOM candidate localization uses `lung_aware_connected_component_v1`. It generates reviewable candidate ROIs and warnings, but it is not a full-CT direct classifier.
- ROI segmentation visualization now uses a fold0 2.5D U-Net trained on LIDC contour-derived masks. It segments ROI crops and is not a full CT candidate detector.
- Per the current demo request, the runtime now uses a 6-channel ROI mask classifier: five CT slices plus one binary mask generated by the ROI U-Net.
- This is the project mainline for the demo system. The 5-channel 5-fold model remains a historical baseline for comparison.
- Direct mixup was not promoted because its fixed-threshold F1 dropped, but a 50/50 original + mixup blend passed the gate: LDNb AUC improves from `0.8509` to `0.8726` while F1, sensitivity, and specificity stay at the operating-point baseline.
- The repaired 3D pipeline is valid, but 3D model evidence is incomplete and remains outside the mainline.

### ROI Segmenter

This round adds a lightweight 2.5D ROI U-Net segmenter to replace the demo's previous visualization-only reliance on heuristic masks. The architecture follows the U-Net encoder-decoder and skip-connection design and adopts nnU-Net-style configuration discipline at this ROI scale.

| Item | Value |
| --- | --- |
| Training entry | `python scripts\train_roi_segmenter.py --config configs\train\roi_2p5d_unet_segmenter.yml` |
| Training data | `data/processed/metadata/lidc_roi_volume_1mm_dataset.csv` |
| Input | five 1mm ROI slices around the nodule center, shape `(5,128,128)` |
| Target | LIDC XML `edgeMap` contour-derived center-slice mask |
| Split | patient-level fold0, train fold1-4, validation fold0 |
| Checkpoint | `artifacts/checkpoints/roi-2p5d-unet-segmenter_fold0_best.pt` |
| Report | `artifacts/reports/roi_segmenter/roi_2p5d_unet_segmenter_fold0_report.json` |
| Best epoch | `6 / 8` |
| Fold0 Dice | `0.8491` |
| Fold0 IoU | `0.7518` |
| Fold0 Precision | `0.8456` |
| Fold0 Recall | `0.8882` |

Boundary: this is an ROI segmentation model, not a full CT nodule detector. It improves lesion-region display for candidate ROI crops, while DICOM folder upload still needs a validated detection/segmentation quality gate before full CT claims.

### ROI Mask As Classification Input: Fold0 Ablation

Reports:

```text
scripts/make_segmask_roi_dataset.py
scripts/run_segmask_classification_ablation.py
configs/train/roi_2p5d_convnext_small_from_3d.yml
configs/train/roi_2p5d_convnext_small_segmask.yml
artifacts/reports/segmask_classification/segmask_ablation_fold0_summary.json
artifacts/reports/segmask_classification/segmask_ablation_fold0_summary.md
artifacts/reports/lndb_labeled_benchmark_segmask_demo.json
```

Only one variable changed in this test: ConvNeXt-Small input changed from five CT slices to five CT slices plus one ROI mask channel. To avoid mixing sample-set effects, a same-source 5-channel fold0 control was trained before the 6-channel mask model.

| Model | Eval mode | Dataset | AUC | Accuracy | Sensitivity | Specificity | F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5-channel control | runtime TTA | LIDC fold0 | 0.8248 | 0.7249 | 0.8297 | 0.6533 | 0.7099 |
| 6-channel mask | runtime TTA | LIDC fold0 | 0.8452 | 0.7739 | 0.7276 | 0.8055 | 0.7231 |
| 5-channel control | runtime TTA | LDNb labeled | 0.8336 | 0.8270 | 0.6765 | 0.8506 | 0.5140 |
| 6-channel mask before operating-point tuning | runtime TTA | LDNb labeled | 0.8509 | 0.8926 | 0.5588 | 0.9448 | 0.5846 |

Conclusion: adding the ROI mask channel improved AUC and F1 on both fold0 internal validation and frozen LDNb labeled validation, and it strongly improved specificity. The tradeoff before threshold tuning was lower sensitivity. It is now the formal mainline for this demo project. After operating-point tuning and the mixup blend merge, LDNb labeled AUC is `0.8726`, F1 is `0.6069`, sensitivity is `0.6471`, and specificity remains high at `0.9241`.

## 2.5D Results

Only key results are listed here. Full rankings, checkpoints, confusion matrices, and exact values are in `artifacts/reports/`.

### Fold0 Backbone Screen

Reports:

```text
artifacts/reports/downloadable_single_model_fold0_comparison_20260513.json
artifacts/reports/downloadable_single_model_fold0_comparison_20260513.md
artifacts/reports/fold0_sweep/
```

| Rank | Model | Backbone | AUC | Accuracy | Sensitivity | Specificity | F1 |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | ConvNeXt-Small | `convnext_small.fb_in1k` | 0.8183 | 0.7650 | 0.6761 | 0.8299 | 0.7083 |
| 2 | ConvNeXt-Tiny | `convnext_tiny` | 0.7937 | 0.7206 | 0.6932 | 0.7407 | 0.6768 |
| 3 | ResNeXt50-32x4d | `resnext50_32x4d.a1_in1k` | 0.7853 | 0.7206 | 0.6477 | 0.7739 | 0.6618 |
| 4 | ConvNeXt-Nano | `convnext_nano.in12k_ft_in1k` | 0.7825 | 0.7206 | 0.7528 | 0.6971 | 0.6946 |
| 5 | DenseNet121 | `densenet121.ra_in1k` | 0.7804 | 0.7350 | 0.6506 | 0.7967 | 0.6745 |

Other screened models include EfficientNetV2-T, ResNet18, MobileNetV3-Small, EfficientNet-B0, Swin-Tiny, Radiomics Logistic Regression, and FocalNet-Tiny. They currently trail the ConvNeXt mainline, and several models collapse to one-class predictions under the fixed 0.5 threshold.

### ConvNeXt / ConvNeXt V2 Screen

Reports:

```text
docs/research/convnext_family_research.md
configs/experiments/convnext_family_fold0.yml
artifacts/reports/convnext_family_fold0_comparison.json
artifacts/reports/convnext_family_fold0/
```

| Rank | Model | Backbone | AUC | Main finding |
| ---: | --- | --- | ---: | --- |
| 1 | ConvNeXt-Small FB | `convnext_small.fb_in1k` | 0.8183 | current demo backbone reference |
| 2 | ConvNeXt-Tiny FB | `convnext_tiny.fb_in1k` | 0.8112 | useful ensemble member |
| 3 | ConvNeXt-Femto | `convnext_femto.d1_in1k` | 0.8106 | stable small model |
| 4 | ConvNeXt-Tiny IN12K | `convnext_tiny.in12k_ft_in1k` | 0.8000 | candidate |
| 5 | ConvNeXt-Atto | `convnext_atto.d2_in1k` | 0.7999 | lightweight candidate |
| 7-15 | ConvNeXt V2 / other variants | multiple FCMAE or lightweight variants | 0.4483-0.6128 | mostly one-class collapse at fixed threshold |

Standard small ConvNeXt variants are currently more stable on this ROI task. ConvNeXt V2 should be revisited with lower learning rates, frozen-backbone warmup, best-checkpoint selection, and threshold sweep.

### AUC Optimization Candidate

Reports:

```text
docs/research/auc_optimization_research.md
configs/experiments/auc_optimization_fold0.yml
artifacts/reports/auc_optimization_fold0_comparison.json
```

| Rank | Candidate | Type | AUC | Accuracy | Sensitivity | Specificity | F1 |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Top-2 mean | ConvNeXt-Small FB + ConvNeXt-Tiny FB TTA soft-vote | 0.8355 | 0.7614 | 0.6080 | 0.8734 | 0.6826 |
| 2 | Top-4 mean | Top-4 ConvNeXt TTA soft-vote | 0.8319 | 0.7722 | 0.6562 | 0.8568 | 0.7086 |
| 3 | Top-3 mean | Top-3 ConvNeXt TTA soft-vote | 0.8314 | 0.7698 | 0.6477 | 0.8589 | 0.7037 |
| 4 | ConvNeXt-Tiny FB | single + TTA | 0.8285 | 0.7566 | 0.6080 | 0.8651 | 0.6783 |
| 5 | ConvNeXt-Small FB | single + TTA | 0.8227 | 0.7662 | 0.6222 | 0.8714 | 0.6919 |

The fold0 TTA plus soft-vote screen shows ConvNeXt-family fusion potential, but the current demo runtime does not use the Top-2 mixed-model ensemble. This section is kept as historical optimization evidence for the 5-channel reference route.

### ConvNeXt-Small 5-Fold

Reports:

```text
configs/experiments/convnext_small_5fold.yml
artifacts/reports/convnext_small_5fold_summary.json
artifacts/reports/convnext_small_5fold/
```

| Fold | AUC | Accuracy | Sensitivity | Specificity | F1 | Best Epoch AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.8183 | 0.7650 | 0.6761 | 0.8299 | 0.7083 | 0.8198 |
| 1 | 0.8346 | 0.7811 | 0.6304 | 0.8755 | 0.6893 | 0.8509 |
| 2 | 0.8361 | 0.7876 | 0.7329 | 0.8193 | 0.7170 | 0.8535 |
| 3 | 0.8248 | 0.7603 | 0.7017 | 0.7996 | 0.7017 | 0.8415 |
| 4 | 0.8173 | 0.6303 | 0.8949 | 0.4861 | 0.6308 | 0.8512 |

Summary:

- AUC mean `0.8262`, std `0.0079`
- Accuracy mean `0.7449`, std `0.0581`
- Sensitivity mean `0.7272`, std `0.0903`
- Specificity mean `0.7621`, std `0.1402`
- F1 mean `0.6894`, std `0.0307`
- Best-epoch AUC mean `0.8434`, std `0.0125`

ConvNeXt-Small is stable by AUC, but fold4 has low specificity at the fixed 0.5 threshold. Threshold sweep, calibration, and operating-point selection are required before runtime freeze.

## 3D Data And Models

Formal 3D route:

```text
configs/preprocess/lidc_roi_3d.yml
configs/data/lidc_roi_3d.yml
artifacts/reports/three_d_data_config_audit.json
```

Audit findings:

- `spacing_uniform=true`
- `target_shape_uniform=true`
- `coverage_all_covered=true`
- `mask_all_present_nonempty=true`
- no duplicate `input_path`
- no duplicate `sample_id`
- no patient leakage
- 50 sampled NPZ files had valid shape, masks, labels, and volume ranges

Fold0 3D training reports:

```text
configs/experiments/3d_models_fold0.yml
artifacts/reports/3d_models_fold0_comparison.json
artifacts/reports/3d_models_fold0/
```

| Model | Status | AUC | Accuracy | Sensitivity | Specificity | F1 | Note |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| MONAI 3D ResNet18 | completed | 0.7777 | 0.7060 | 0.7461 | 0.6786 | 0.6732 | best epoch 10 |
| MONAI 3D DenseNet121 | completed | 0.7422 | 0.7060 | 0.3158 | 0.9725 | 0.4658 | conservative at fixed 0.5 threshold |
| M3Net-style 3D | interrupted | n/a | n/a | n/a | n/a | n/a | partial checkpoint only, no terminal report |
| GC-WIR / LNMSNet / SegResNet / MedicalNet / nnU-Net | not started | n/a | n/a | n/a | n/a | n/a | training stopped before these routes |

Current 3D conclusion: the data is now credible, but model evidence is incomplete. `MONAI 3D ResNet18` is close to strong 2.5D models, but it lacks 5-fold validation, threshold sweep, error analysis, and LDNb external review.

## Demo And Benchmark

The demo has been rebuilt as a screenshot-style clinical imaging panel matching the provided reference:

- The top bar uses a lung icon, long Chinese title, English subtitle, model card, dataset card, and tool icons.
- The left side keeps two fixed cards: `Data Import And Model Settings` and `Analysis Result And Risk Assessment`; it still supports a single `.dcm`, a DICOM folder, and local demo cases.
- The right side is now candidate navigation plus the selected candidate view: a candidate-location rail and Top candidate list on the left, and the selected candidate image in the main panel. Viewer tools and the 3D placeholder have been removed.
- The evidence row shows segmentation and Grad-CAM only; the bottom row shows risk-factor bars, model probability distribution, and inference log, followed by a candidate-details expander.
- The UI only renders the result returned by `CTNoduleInferenceService.diagnose_dicom_series()` and does not duplicate thresholding, grading, warning, or candidate-selection logic.
- The current demo runtime is `roi-2p5d-convnext-small-segmask-mainline-mixup-blend`: five 2.5D CT ROI slices plus one ROI U-Net mask channel are passed to two ConvNeXt-Small members with 50/50 weights, then Platt calibration and the `0.3` operating threshold are applied.
- DICOM candidate localization is still lung-aware heuristic localization. ROI U-Net is candidate-ROI segmentation evidence and Grad-CAM is classifier attention; the current UI does not provide full viewer tooling or 3D reconstruction, and it is not a full-CT detection or true 3D segmentation claim.

Benchmark supports fixed-manifest batch inference, per-sample prediction CSV, AUC, Accuracy, Sensitivity, Specificity, Precision, F1, confusion matrix, ROC, PR, threshold analysis, failure summary, artifact manifest, and demo-vs-benchmark consistency checks.

## 2.5D Ablation And LDNb External Validation

The optimization framework is single-factor ablation: each experiment changes one technique only, evaluates on LIDC patient-level folds, then runs frozen robustness validation on LDNb labeled ROI.

Boundaries:

- LIDC is the only training and internal tuning source.
- LDNb labeled is external validation only; it must not tune thresholds, ensemble weights, or model selection.
- LDNb test has no labels, so it cannot report AUC, Accuracy, Sensitivity, Specificity, or F1.
- If LDNb volumes cannot be reliably cropped into ROI inputs, the candidate can only report LIDC internal metrics.

New entry points:

```powershell
python scripts\build_lndb_manifest.py --labeled --output data\interim\benchmark\lndb_labeled_manifest.csv
python scripts\preprocess_lndb_roi.py --config configs\preprocess\lndb_roi.yml
python scripts\evaluate_convnext_small_ablation_lidc_lndb.py --config configs\experiments\convnext_small_ablation_lidc_lndb.yml
```

Ablation reports:

```text
artifacts/reports/convnext_small_ablation_lidc_lndb_summary.json
artifacts/reports/convnext_small_ablation_lidc_lndb_summary.md
artifacts/reports/convnext_small_ablation_lidc_lndb_summary.csv
```

Current ablation conclusion:

| Stage | Candidate | Only Changed Factor | LIDC AUC | LDNb labeled AUC | LDNb labeled F1 | Result |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Threshold / calibration | `platt_youden` | threshold + Platt calibration | 0.8204 | 0.8659 | 0.5821 | promoted |
| Light augmentation | `aug_mild_intensity` | mild intensity augmentation | 0.8387 | 0.8781 | 0.5954 | promoted |
| Training schedule | `sched_longer_earlystop` | longer schedule + early stopping | 0.8387 | 0.8781 | 0.5954 | promoted |
| Rejected candidates | `aug_combined_light`, `sched_warmup_cosine`, `sched_discriminative_lr` | combined or stronger schedules | n/a | n/a | n/a | rejected |

The project runtime authority is `configs/inference/demo.yml`; the 5-channel 5-fold route remains a comparison baseline.

Consistency check:

```powershell
python scripts\compare_demo_benchmark.py `
  --config configs\inference\demo.yml `
  --manifest data\interim\benchmark\lidc_benchmark_manifest.example.csv `
  --limit 1
```

## Reproduction Commands

2.5D data pipeline:

```powershell
python scripts\inspect_data.py --config configs\paths.example.yml
python scripts\extract_lidc_annotations.py --config configs\data\lidc_roi.yml
python scripts\make_split.py --annotations data\interim\annotations\lidc_nodules.csv
python scripts\check_split_leakage.py --split data\interim\splits\lidc_patient_5fold.csv
python scripts\preprocess_lidc.py --config configs\preprocess\lidc_roi.yml
python scripts\make_roi_dataset.py --config configs\data\lidc_roi.yml
```

Formal 1mm 3D data pipeline:

```powershell
python scripts\preprocess_lidc_3d.py --config configs\preprocess\lidc_roi_3d.yml
python scripts\make_roi_volume_dataset.py --config configs\data\lidc_roi_3d.yml
python scripts\audit_3d_data_and_configs.py
```

LDNb external validation data pipeline:

```powershell
python scripts\build_lndb_manifest.py --labeled --output data\interim\benchmark\lndb_labeled_manifest.csv
python scripts\preprocess_lndb_roi.py --config configs\preprocess\lndb_roi.yml
```

Training and experiments:

```powershell
python scripts\train_roi_classifier.py --config configs\train\roi_2p5d_convnext_small.yml
python scripts\train_roi_3d_classifier.py --config configs\train\roi_3d_monai_resnet18.yml --dry-run
python scripts\train_convnext_family_fold0.py --config configs\experiments\convnext_family_fold0.yml
python scripts\evaluate_auc_optimization.py --config configs\experiments\auc_optimization_fold0.yml
python scripts\evaluate_convnext_small_ablation_lidc_lndb.py --config configs\experiments\convnext_small_ablation_lidc_lndb.yml
python scripts\train_convnext_small_5fold.py --config configs\experiments\convnext_small_5fold.yml
python scripts\train_3d_models_fold0.py --config configs\experiments\3d_models_fold0.yml
python scripts\train_all_paper_models_fold0.py --config configs\experiments\all_paper_models_fold0.yml
```

Quality gates:

```powershell
python check_env.py --strict
python check_all.py --strict
python -m ruff check .
python -m pytest
```

`check_all.py --strict` runs the full pytest suite and is slower than documentation-level checks.

## Archived Experiments

Old 15 paper-route reports are retained under:

```text
artifacts/reports/paper_models_fold0_comparison.json
artifacts/reports/paper_models_fold0/
```

These are exploratory records. Old 3D routes used pre-fix 3D data or proxy masks, so they are not formal 3D evidence. The 2.5D paper routes are useful architecture references, but none currently beat the ConvNeXt mainline. Detection or segmentation routes such as LN-DETR and nnU-Net require proper labels or external workflows.

## Data And Git Boundary

Do not commit:

- `LIDC-IDRI/`
- `LDNb/`
- `data/processed/`
- `artifacts/`
- `artifacts/checkpoints/`
- `configs/paths.local.yml`
- `.agents/`
- `.specify/`
- `AGENTS.md`
- `specs/`
- raw CT data, uploads, model weights, local paths, generated reports, and release bundles

## Known Issues

1. The current project mainline is the 6-channel segmask runtime in `configs/inference/demo.yml`; the 5-channel route is kept as a historical comparison baseline.
2. The 6-channel training-side ablations in `artifacts/reports/segmask_mainline_optimization_summary.md` are all report-only drops; future experiments should keep the same strict single-factor gate.
3. ConvNeXt V2 direct fine-tuning mostly collapsed to one-class predictions and needs a different training strategy.
4. The 3D data is valid, but 3D model evidence is incomplete.
5. LDNb test is unlabeled and cannot report AUC/F1; LDNb labeled must first be converted into ROI and used only as frozen external robustness validation.

## Next Steps

1. Re-run or extend benchmark artifacts only after the runtime gate changes again.
2. If more 2.5D optimization is needed, add new single-factor candidates instead of mixing variables.
3. Keep Top-2 ConvNeXt soft-vote, ConvNeXt V2, and 3D as separate branches until there is stronger evidence.
