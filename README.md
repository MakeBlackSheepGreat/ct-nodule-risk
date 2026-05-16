# CT 肺结节风险分级系统

本项目面向胸部 CT 肺结节的智能分类作为主线场景。目标不是单独训练一个模型，而是交付一个可以演示、可以批量测试、可以复现实验过程的肺结节风险分级研究原型。

固定安全声明：

```text
Research prototype only. This result is not a clinical diagnosis and must not replace physician review.
```

## 当前状态


| 模块              | 状态                                                                           | 结论                                                                                                        |
| ----------------- | ------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------- |
| Demo / Benchmark  | React/TypeScript Demo 与 benchmark 均有可运行入口                              | Demo 通过 FastAPI 调用 `CTNoduleInferenceService`，benchmark 继续直接复用 `configs/inference/demo.yml`       |
| 当前 demo runtime | 2.5D ROI ConvNeXt-Small + ROI mask 第 6 通道                                  | 已按要求合入 `roi-2p5d-convnext-small-segmask-fold0-demo-v1`；这是 fold0 demo candidate，不冒充 5-fold 正式主线 |
| 2.5D 单模型       | 已完成 fold0 多模型筛选                                                        | ConvNeXt-Small fold0 AUC`0.8183`                                                                            |
| 2.5D 稳定性       | 已完成 ConvNeXt-Small 5-fold                                                   | AUC mean`0.8262`，std `0.0079`                                                                              |
| 单因素 AUC 优化   | 已完成三阶段 LIDC/LDNb 消融验证                                                | 阈值/校准、轻量增强、训练策略均完成，分别合入`platt_youden`、`aug_mild_intensity`、`sched_longer_earlystop` |
| 3D 数据           | 正式 1mm ROI volume gate 已通过                                                | spacing、shape、mask、泄漏检查均通过                                                                        |
| 3D 模型           | 只完成两个 fold0 模型                                                          | ResNet18 AUC`0.7777`，DenseNet121 AUC `0.7422`；后续训练已按要求中断                                        |
| ROI 分割模型      | 已完成 fold0 轻量 U-Net 训练                                                   | LIDC contour-derived ROI mask 验证 Dice`0.8491`，已接入 demo 可视化                                         |
| ROI mask 分类消融 | 已完成 fold0 + LDNb 冻结验证                                                   | 6 通道 mask 候选在 fold0 内部和 LDNb labeled AUC 均高于同源 5 通道对照，现已合入 demo 展示 UI |
| DICOM Demo 输入   | 已支持单个`.dcm` 与 DICOM 文件夹上传                                           | 当前显示肺野候选定位、训练型 ROI 分割、候选掩膜和 Grad-CAM，再调用 2.5D 主线模型；定位结果必须人工复核      |
| Full CT 直接分级  | 仍不作为正式结论                                                               | 未经过验证的候选检测或分割质量门时，不宣称完整 CT 直接风险分级                                              |
| LDNb 外部验证     | labeled ROI 已完成冻结评估                                                     | 当前 6 通道 demo：AUC `0.8509`，F1 `0.5846`；`503` 个 labeled ROI，test split 无标签不算 AUC/F1 |

LDNb labeled 结果只作为 external-style robustness validation，不参与训练、阈值选择、ensemble 权重或反向调参；LDNb test split 无标签，不能计算 AUC/F1。所有结果都不是临床诊断证据。

## 快速开始

推荐使用 Conda 环境 `PN-RISK`。本机常用命令如下：

```powershell
conda env create -f environment.yml
conda activate PN-RISK

python check_env.py --strict
python -m ruff check .
python -m pytest tests\smoke\test_quickstart_commands.py tests\unit\test_config_loading.py -q
```

启动后端 API：

```powershell
python app\main.py --config configs\inference\demo.yml --host 127.0.0.1 --port 8000
```

启动 React/TypeScript 前端：

```powershell
cd frontend
npm install
npm run dev
```

浏览器打开 `http://127.0.0.1:5173/`。开发模式下 Vite 会把 `/api/*` 代理到 `127.0.0.1:8000`；执行 `npm run build` 后，后端也会自动挂载 `frontend/dist` 作为静态前端。

运行示例 benchmark：

```powershell
python scripts\benchmark_lidc.py `
  --config configs\inference\demo.yml `
  --manifest data\interim\benchmark\lidc_benchmark_manifest.example.csv `
  --output artifacts\reports\lidc_benchmark.json
```

注意：`artifacts/reports/lidc_benchmark.json` 是 smoke benchmark 产物，已经按当前 6 通道 demo runtime 重跑；它只用于入口和报告链路检查，不作为正式性能声明。

## 系统结构

```text
app/                         # FastAPI API、运行时适配和兼容启动入口
frontend/                    # React + TypeScript + Vite 前端
configs/                     # 数据、预处理、训练、推理、实验配置
src/                         # 共享核心代码
scripts/                     # 命令行入口
tests/                       # unit / integration / smoke / fixtures
docs/                        # 研究、架构、隐私、报告、性能文档
data/                        # 本地数据 manifest 与生成数据
artifacts/                   # 本地报告、checkpoint、release、visual evidence
packaging/                   # 打包说明与排除清单
```

核心边界：

- React 前端只处理上传、状态和展示；风险概率、分级、候选选择、warning 和报告路径均来自 FastAPI 后端。
- FastAPI 后端和 benchmark 都调用 `src.engine.inference.CTNoduleInferenceService`。
- UI 不复制阈值、风险映射、候选选择、warning 或报告逻辑。
- `configs/inference/demo.yml` 是当前 promoted runtime authority。
- DICOM 输入必须先经过候选定位路径；当前 demo 使用肺野内启发式候选定位、候选掩膜叠加和 Grad-CAM 热力图，并明确提示“需要复核”，不把完整 CT 直接当作 ROI 分类。

## 数据与标签

### 数据源


| 数据集       | 本地角色                    | 当前用途                                                     | 规模摘要                                                  |
| ------------ | --------------------------- | ------------------------------------------------------------ | --------------------------------------------------------- |
| LIDC-IDRI    | train / internal validation | ROI 分类、3D ROI volume、patient-level 5-fold                | 本地含`243851` 个 DICOM、`1319` 个 XML                    |
| LDNb test    | frozen external test        | 无标签冻结推理、提交格式和质量检查                           | 本地 manifest`2900` 行、`58` 个 case；不计算 AUC/F1       |
| LDNb labeled | external-style robustness   | 使用`allNods.csv` / `trainNodules_gt.csv` 构建有标签外部验证 | `503` 个 ROI，label 0: `435`，label 1: `68`；只做冻结评估 |

原始数据、processed data、checkpoint、用户上传和生成报告均为本地产物，不应提交到 GitHub。

### 标签规则

当前正式训练使用 LIDC reader malignancy clean binary 标签：

```text
malignancy 1/2 -> label 0
malignancy 4/5 -> label 1
malignancy 3 或缺失 -> 不进入 clean binary 训练
```

所有正式训练、验证和模型比较都使用 patient-level split，避免同一患者跨 fold 泄漏。

### 2.5D ROI 数据集


| 项目      | 内容                                                                |
| --------- | ------------------------------------------------------------------- |
| 样本数    | `4354`                                                              |
| 患者数    | `827`                                                               |
| 标签分布  | label 0:`2677`；label 1: `1677`                                     |
| fold 分布 | fold0:`834`；fold1: `836`；fold2: `918`；fold3: `876`；fold4: `890` |
| 样本形状  | `(5, 224, 224)`                                                     |
| 样本含义  | 结节中心附近 5 张 CT slice，HU window 后归一化                      |
| metadata  | `data/processed/metadata/lidc_roi_dataset.csv`                      |

### 正式 1mm 3D ROI Volume 数据集


| 项目      | 内容                                                                |
| --------- | ------------------------------------------------------------------- |
| 审计状态  | `passed_formal_3d_gate`                                             |
| 样本数    | `4209`                                                              |
| 患者数    | `825`                                                               |
| 标签分布  | label 0:`2582`；label 1: `1627`                                     |
| fold 分布 | fold0:`796`；fold1: `825`；fold2: `908`；fold3: `869`；fold4: `811` |
| 样本形状  | `(1, 64, 128, 128)`                                                 |
| spacing   | z/y/x 全部重采样到`1.0 mm`                                          |
| mask      | LIDC XML`edgeMap` contour-derived 3D mask                           |
| 审计报告  | `artifacts/reports/three_d_data_config_audit.json`                  |

3D 预处理请求 clean-binary 样本 `4254` 个，成功处理 `4209` 个，跳过 `45` 个。跳过原因主要是 XML contour 坐标不足、少量 mask 超出 patch、少量 DICOM series 缺失。旧目录 `data/processed/roi_volume_npz/` 属于未统一 spacing 的探索数据，不作为正式 3D 性能依据。

### ROI Mask 分类消融数据集

为了检查“引入 ROI 分割是否提升分类”，本轮从正式 1mm 3D ROI 数据重新生成了一组同源 2.5D 分类输入：

| 数据集 | metadata | 样本 | 输入形状 | mask 来源 |
| --- | --- | ---: | --- | --- |
| LIDC 5 通道对照 | `data/processed/metadata/lidc_roi_2p5d_from_3d_dataset.csv` | `4209` | `(5,224,224)` | 不使用 mask |
| LIDC 6 通道 mask | `data/processed/metadata/lidc_roi_2p5d_segmask_dataset.csv` | `4209` | `(6,224,224)` | LIDC XML `edgeMap` contour-derived mask |
| LDNb 6 通道 mask | `data/processed/metadata/lndb_labeled_roi_segmask_preprocessed.csv` | `503` | `(6,224,224)` | 冻结 ROI U-Net 预测 mask |

生成报告：`artifacts/reports/segmask_classification/segmask_dataset_build_report.json`。当前 demo runtime 会对 DICOM 候选 ROI 先运行 ROI 分割器，再把二值 mask 追加为第 6 通道进行分类。

## 当前主线模型

当前 runtime 配置：

```yaml
runtime:
  model_version: roi-2p5d-convnext-small-segmask-fold0-demo-v1
  model_family: roi_2p5d_convnext_small_segmask
  input_channels: 6
  base_input_channels: 5
  classification_mask_channel_enabled: true
  threshold: 0.4
  threshold_source: "segmask_fold0_candidate_reuses_v6_operating_threshold"
  tta_views:
    - {name: identity, crop_pct: 0.90}
    - {name: hflip, crop_pct: 0.90}
    - {name: identity, crop_pct: 0.95}
    - {name: hflip, crop_pct: 0.95}
    - {name: identity, crop_pct: 1.00}
    - {name: hflip, crop_pct: 1.00}
  calibration:
    method: identity
    status: disabled_for_fold0_segmask_demo_candidate
  model_members:
    - fold0 ConvNeXt-Small 6-channel ROI mask checkpoint
```

主线选择理由：

- 在当前 2.5D ROI 数据链路中，ConvNeXt-Small 是 fold0 单模型 AUC 最好的可下载 backbone。
- ConvNeXt-Small 已完成 5-fold 内部验证，AUC 波动明显小于旧 ConvNeXt-Tiny。
- 单因素消融显示，阈值/校准、轻量增强、训练策略三阶段都通过了各自的外部优先门槛，因此已顺序合入 runtime。
- 当前 runtime 的阈值来自 `platt_youden`，轻量增强采用 `aug_mild_intensity`，训练策略采用 `sched_longer_earlystop`。
- ROI 分割可视化来自 fold0 训练的 2.5D U-Net，输入 5 张中心 slice，输出中心 slice mask；它服务于 ROI 可视化，不是 full CT 候选检测器。
- 按当前需求，demo runtime 已改为 6 通道 ROI mask 分类候选：前 5 通道是 CT slice，第 6 通道是 ROI U-Net 生成的二值 mask。
- 这个合入只改变 demo 展示与交互主线；正式 5-fold reference 仍是 `roi-2p5d-convnext-small-5fold-tta-mainline-v6`，直到 6 通道模型完成 5-fold、校准和外部复核。
- 3D 数据虽然已经修正，但 3D 模型训练还不完整，暂不替代 2.5D 主线。

### ROI 分割模型

本轮新增一个轻量 2.5D ROI U-Net 分割模型，用于替代 demo 中“只靠启发式候选掩膜”的显示方式。模型依据 U-Net 的 encoder-decoder + skip connection 设计，并参考 nnU-Net 的数据驱动配置纪律，但当前只做本项目 ROI 规模的轻量实现。


| 项目            | 内容                                                                                       |
| --------------- | ------------------------------------------------------------------------------------------ |
| 训练入口        | `python scripts\train_roi_segmenter.py --config configs\train\roi_2p5d_unet_segmenter.yml` |
| 训练数据        | `data/processed/metadata/lidc_roi_volume_1mm_dataset.csv`                                  |
| 输入            | 结节中心附近 5 张 1mm ROI slice，shape`(5,128,128)`                                        |
| 目标            | LIDC XML`edgeMap` contour-derived 中心 slice mask                                          |
| split           | patient-level fold0，train fold1-4，val fold0                                              |
| checkpoint      | `artifacts/checkpoints/roi-2p5d-unet-segmenter_fold0_best.pt`                              |
| 报告            | `artifacts/reports/roi_segmenter/roi_2p5d_unet_segmenter_fold0_report.json`                |
| best epoch      | `6 / 8`                                                                                    |
| fold0 Dice      | `0.8491`                                                                                   |
| fold0 IoU       | `0.7518`                                                                                   |
| fold0 Precision | `0.8456`                                                                                   |
| fold0 Recall    | `0.8882`                                                                                   |

边界说明：这个模型是 ROI 分割模型，不是 full CT nodule detector。它可以让候选 ROI 的病灶区域显示更接近 LIDC 标注，但 DICOM 文件夹上传时，最前面的候选生成仍需要检测/分割质量门进一步验证。

### ROI Mask 参与分类的 Fold0 消融与 Demo 合入

报告：

```text
scripts/make_segmask_roi_dataset.py
scripts/run_segmask_classification_ablation.py
configs/train/roi_2p5d_convnext_small_from_3d.yml
configs/train/roi_2p5d_convnext_small_segmask.yml
artifacts/reports/segmask_classification/segmask_ablation_fold0_summary.json
artifacts/reports/segmask_classification/segmask_ablation_fold0_summary.md
artifacts/reports/lndb_labeled_benchmark_segmask_demo.json
```

本轮只改变一个变量：ConvNeXt-Small 输入从 5 张 CT slice 变为 5 张 CT slice + 1 张 ROI mask。为避免和旧 2.5D 样本集混淆，重新训练了同源 5 通道 fold0 对照模型，再训练 6 通道 mask 模型。

| 模型 | 评估模式 | 数据集 | AUC | Accuracy | Sensitivity | Specificity | F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5 通道对照 | runtime TTA | LIDC fold0 | 0.8248 | 0.7249 | 0.8297 | 0.6533 | 0.7099 |
| 6 通道 mask | runtime TTA | LIDC fold0 | 0.8452 | 0.7739 | 0.7276 | 0.8055 | 0.7231 |
| 5 通道对照 | runtime TTA | LDNb labeled | 0.8336 | 0.8270 | 0.6765 | 0.8506 | 0.5140 |
| 6 通道 mask | runtime TTA | LDNb labeled | 0.8509 | 0.8926 | 0.5588 | 0.9448 | 0.5846 |

结论：ROI mask 通道在 fold0 内部验证和 LDNb labeled 冻结外部验证上都提升了 AUC 与 F1，并明显提高 specificity；代价是 sensitivity 下降。按当前要求已合入 demo runtime 和展示 UI，但仍标注为 fold0 demo candidate，不作为最终 5-fold 正式性能声明。当前 demo 合入后重新跑 LDNb labeled 外部验证：AUC `0.8509`、Accuracy `0.8926`、Sensitivity `0.5588`、Specificity `0.9448`、F1 `0.5846`。

## 2.5D 实验结果

README 只保留关键结果。完整排序、checkpoint、混淆矩阵和精确数值见 `artifacts/reports/` 下的 JSON/CSV/Markdown 报告。

### Fold0 Backbone 筛选

报告：

```text
artifacts/reports/downloadable_single_model_fold0_comparison_20260513.json
artifacts/reports/downloadable_single_model_fold0_comparison_20260513.md
artifacts/reports/fold0_sweep/
```


| 排名 | 模型            | Backbone                      |    AUC | Accuracy | Sensitivity | Specificity |     F1 |
| ---: | --------------- | ----------------------------- | -----: | -------: | ----------: | ----------: | -----: |
|    1 | ConvNeXt-Small  | `convnext_small.fb_in1k`      | 0.8183 |   0.7650 |      0.6761 |      0.8299 | 0.7083 |
|    2 | ConvNeXt-Tiny   | `convnext_tiny`               | 0.7937 |   0.7206 |      0.6932 |      0.7407 | 0.6768 |
|    3 | ResNeXt50-32x4d | `resnext50_32x4d.a1_in1k`     | 0.7853 |   0.7206 |      0.6477 |      0.7739 | 0.6618 |
|    4 | ConvNeXt-Nano   | `convnext_nano.in12k_ft_in1k` | 0.7825 |   0.7206 |      0.7528 |      0.6971 | 0.6946 |
|    5 | DenseNet121     | `densenet121.ra_in1k`         | 0.7804 |   0.7350 |      0.6506 |      0.7967 | 0.6745 |

其他已筛选模型包括 EfficientNetV2-T、ResNet18、MobileNetV3-Small、EfficientNet-B0、Swin-Tiny、Radiomics Logistic Regression 和 FocalNet-Tiny。后几类模型在当前配置下低于 ConvNeXt 主线，部分模型在固定 0.5 阈值下出现单类输出。

### ConvNeXt / ConvNeXt V2 筛选

报告：

```text
docs/research/convnext_family_research.md
configs/experiments/convnext_family_fold0.yml
artifacts/reports/convnext_family_fold0_comparison.json
artifacts/reports/convnext_family_fold0/
```


| 排名 | 模型                   | Backbone                      |           AUC | 主要现象                 |
| ---: | ---------------------- | ----------------------------- | ------------: | ------------------------ |
|    1 | ConvNeXt-Small FB      | `convnext_small.fb_in1k`      |        0.8183 | 当前 runtime 主线        |
|    2 | ConvNeXt-Tiny FB       | `convnext_tiny.fb_in1k`       |        0.8112 | 可用于 ensemble          |
|    3 | ConvNeXt-Femto         | `convnext_femto.d1_in1k`      |        0.8106 | 小模型表现稳定           |
|    4 | ConvNeXt-Tiny IN12K    | `convnext_tiny.in12k_ft_in1k` |        0.8000 | 可作为候选               |
|    5 | ConvNeXt-Atto          | `convnext_atto.d2_in1k`       |        0.7999 | 轻量候选                 |
| 7-15 | ConvNeXt V2 / 其他变体 | 多个 FCMAE 或轻量变体         | 0.4483-0.6128 | 多数在固定阈值下单类坍缩 |

结论：当前 ROI 任务上普通 ConvNeXt 小型家族更稳定。ConvNeXt V2 后续应使用更低学习率、冻结 backbone warmup、best-checkpoint 选择和 threshold sweep 重新评估，不能仅根据当前直接 fine-tune 结果下结论。

### AUC 优化候选

报告：

```text
docs/research/auc_optimization_research.md
configs/experiments/auc_optimization_fold0.yml
artifacts/reports/auc_optimization_fold0_comparison.json
```


| 排名 | 候选              | 类型                                                |    AUC | Accuracy | Sensitivity | Specificity |     F1 |
| ---: | ----------------- | --------------------------------------------------- | -----: | -------: | ----------: | ----------: | -----: |
|    1 | Top-2 mean        | ConvNeXt-Small FB + ConvNeXt-Tiny FB，TTA soft-vote | 0.8355 |   0.7614 |      0.6080 |      0.8734 | 0.6826 |
|    2 | Top-4 mean        | Top-4 ConvNeXt，TTA soft-vote                       | 0.8319 |   0.7722 |      0.6562 |      0.8568 | 0.7086 |
|    3 | Top-3 mean        | Top-3 ConvNeXt，TTA soft-vote                       | 0.8314 |   0.7698 |      0.6477 |      0.8589 | 0.7037 |
|    4 | ConvNeXt-Tiny FB  | single + TTA                                        | 0.8285 |   0.7566 |      0.6080 |      0.8651 | 0.6783 |
|    5 | ConvNeXt-Small FB | single + TTA                                        | 0.8227 |   0.7662 |      0.6222 |      0.8714 | 0.6919 |

TTA + soft-vote fold0 结果证明 ConvNeXt 系列有融合潜力，但当前 runtime 没有采用 Top-2 混合模型。已经采用的是更克制的 ConvNeXt-Small 5-fold + crop-sweep TTA 单因素方案。

### ConvNeXt-Small 5-Fold

报告：

```text
configs/experiments/convnext_small_5fold.yml
artifacts/reports/convnext_small_5fold_summary.json
artifacts/reports/convnext_small_5fold/
```


| Fold |    AUC | Accuracy | Sensitivity | Specificity |     F1 | Best Epoch AUC |
| ---- | -----: | -------: | ----------: | ----------: | -----: | -------------: |
| 0    | 0.8183 |   0.7650 |      0.6761 |      0.8299 | 0.7083 |         0.8198 |
| 1    | 0.8346 |   0.7811 |      0.6304 |      0.8755 | 0.6893 |         0.8509 |
| 2    | 0.8361 |   0.7876 |      0.7329 |      0.8193 | 0.7170 |         0.8535 |
| 3    | 0.8248 |   0.7603 |      0.7017 |      0.7996 | 0.7017 |         0.8415 |
| 4    | 0.8173 |   0.6303 |      0.8949 |      0.4861 | 0.6308 |         0.8512 |

汇总：

- AUC mean `0.8262`，std `0.0079`
- Accuracy mean `0.7449`，std `0.0581`
- Sensitivity mean `0.7272`，std `0.0903`
- Specificity mean `0.7621`，std `0.1402`
- F1 mean `0.6894`，std `0.0307`
- Best-epoch AUC mean `0.8434`，std `0.0125`

解释：ConvNeXt-Small 的 AUC 稳定性较好，但 fold4 在固定 0.5 阈值下 specificity 明显偏低。后续要把 threshold sweep、校准和 operating point 选择作为 runtime 冻结前的必要步骤。

## 3D 数据与模型状态

### 正式 3D 数据 gate

正式 3D 路线已经从早期 exploratory 数据切换为 1mm 物理 spacing 数据：

```text
configs/preprocess/lidc_roi_3d.yml
configs/data/lidc_roi_3d.yml
artifacts/reports/three_d_data_config_audit.json
```

审计结论：

- `spacing_uniform=true`
- `target_shape_uniform=true`
- `coverage_all_covered=true`
- `mask_all_present_nonempty=true`
- 无重复 `input_path`
- 无重复 `sample_id`
- 无 patient leakage
- 50 个 NPZ 抽样检查无坏 shape、无空 mask、无异常 label

### 3D Fold0 训练

报告：

```text
configs/experiments/3d_models_fold0.yml
artifacts/reports/3d_models_fold0_comparison.json
artifacts/reports/3d_models_fold0/
```


| 模型                                                | 状态        |    AUC | Accuracy | Sensitivity | Specificity |     F1 | 说明                                |
| --------------------------------------------------- | ----------- | -----: | -------: | ----------: | ----------: | -----: | ----------------------------------- |
| MONAI 3D ResNet18                                   | completed   | 0.7777 |   0.7060 |      0.7461 |      0.6786 | 0.6732 | best epoch 10                       |
| MONAI 3D DenseNet121                                | completed   | 0.7422 |   0.7060 |      0.3158 |      0.9725 | 0.4658 | 固定 0.5 阈值偏保守                 |
| M3Net-style 3D                                      | interrupted |    n/a |      n/a |         n/a |         n/a |    n/a | 只有 partial checkpoint，无终态报告 |
| GC-WIR / LNMSNet / SegResNet / MedicalNet / nnU-Net | not started |    n/a |      n/a |         n/a |         n/a |    n/a | 用户中断后未继续训练                |

当前 3D 结论：数据已经可信，但模型证据仍不足。`MONAI 3D ResNet18` 接近 2.5D 强模型，但还没有 5-fold、threshold sweep、错误分析和 LDNb 外部复核，不能替代当前 2.5D 主线。

## Demo 与 Benchmark

Demo 当前按参考图重构为截图式临床影像面板：

- 顶部固定为肺部图标、中文长标题、英文副标题、模型卡、数据集卡和工具图标。
- 左侧固定两张主卡：`数据导入与模型设置`、`分析结果与风险评估`；保留单个 `.dcm`、DICOM 文件夹和本地示例入口。
- 右侧固定为主 CT 阅片区：左侧竖向切片缩略图，中间主候选切片，右侧工具栏和图层控制。
- 中部三张解释图：结节分割结果、Grad-CAM 热力图、三维重建占位视图；底部三张卡：风险因素条形图、模型概率分布、推理日志。
- UI 只渲染 `CTNoduleInferenceService.diagnose_dicom_series()` 返回的结果，不在前端复制阈值、分级、warning 或候选选择逻辑。
- 当前 demo runtime 是 `roi-2p5d-convnext-small-segmask-fold0-demo-v1`：5 张 2.5D CT ROI 切片加 1 张 ROI U-Net mask 作为第 6 通道，再进入 ConvNeXt-Small 分类器。
- DICOM 候选定位仍是肺野内启发式候选定位，ROI U-Net 是候选 ROI 分割证据，Grad-CAM 是分类注意力图；三维重建区是演示占位，不构成 full CT 端到端检测或真实 3D 分割声明。

Benchmark 支持：

- 固定 manifest 批量推理
- per-sample prediction CSV
- AUC、Accuracy、Sensitivity、Specificity、Precision、F1、confusion matrix
- ROC、PR、threshold analysis
- failure summary 与 artifact manifest
- demo-vs-benchmark 一致性检查

常用命令：

```powershell
python scripts\compare_demo_benchmark.py `
  --config configs\inference\demo.yml `
  --manifest data\interim\benchmark\lidc_benchmark_manifest.example.csv `
  --limit 1
```

## 2.5D 消融与 LDNb 外部验证

本轮优化框架固定为单因素消融：每个实验只改变一种技术，先用 LIDC 内部 patient-level fold 评估，再用 LDNb labeled ROI 做冻结外部鲁棒性检查。

边界：

- LIDC 是唯一训练和内部调参来源。
- LDNb labeled 只用于外部验证，不反向调阈值、调权重或筛模型。
- LDNb test 无标签，只做冻结推理和 blocked/full-CT 状态检查，不能计算 AUC、Accuracy、Sensitivity、Specificity 或 F1。
- 如果 LDNb 体数据无法可靠裁成 ROI，则该候选只允许报告 LIDC 内部指标。

新增入口：

```powershell
python scripts\build_lndb_manifest.py --labeled --output data\interim\benchmark\lndb_labeled_manifest.csv
python scripts\preprocess_lndb_roi.py --config configs\preprocess\lndb_roi.yml
python scripts\evaluate_convnext_small_ablation_lidc_lndb.py --config configs\experiments\convnext_small_ablation_lidc_lndb.yml
```

消融报告输出：

```text
artifacts/reports/convnext_small_ablation_lidc_lndb_summary.json
artifacts/reports/convnext_small_ablation_lidc_lndb_summary.md
artifacts/reports/convnext_small_ablation_lidc_lndb_summary.csv
```

当前消融结论：


| 阶段      | 候选                     | 唯一变量                      | LIDC AUC | LDNb labeled AUC | LDNb labeled F1 | 结果     |
| --------- | ------------------------ | ----------------------------- | -------: | ---------------: | --------------: | -------- |
| 阈值/校准 | `platt_youden`           | threshold + Platt calibration |   0.8204 |           0.8659 |          0.5821 | promoted |
| 轻量增强  | `aug_mild_intensity`     | mild intensity augmentation   |   0.8387 |           0.8781 |          0.5954 | promoted |
| 训练策略  | `sched_longer_earlystop` | longer schedule + early stop  |   0.8387 |           0.8781 |          0.5954 | promoted |
| 拒绝候选  | `aug_combined_light` 等  | combined / warmup / discr. LR |      n/a |              n/a |             n/a | rejected |

说明：三阶段都按顺序累计合入，当前 runtime 以 `roi-2p5d-convnext-small-5fold-tta-mainline-v6` 和 `configs/inference/demo.yml` 为准。

## 复现实验命令

2.5D 数据链路：

```powershell
python scripts\inspect_data.py --config configs\paths.example.yml
python scripts\extract_lidc_annotations.py --config configs\data\lidc_roi.yml
python scripts\make_split.py --annotations data\interim\annotations\lidc_nodules.csv
python scripts\check_split_leakage.py --split data\interim\splits\lidc_patient_5fold.csv
python scripts\preprocess_lidc.py --config configs\preprocess\lidc_roi.yml
python scripts\make_roi_dataset.py --config configs\data\lidc_roi.yml
```

正式 1mm 3D 数据链路：

```powershell
python scripts\preprocess_lidc_3d.py --config configs\preprocess\lidc_roi_3d.yml
python scripts\make_roi_volume_dataset.py --config configs\data\lidc_roi_3d.yml
python scripts\audit_3d_data_and_configs.py
```

LDNb 外部验证数据链路：

```powershell
python scripts\build_lndb_manifest.py --labeled --output data\interim\benchmark\lndb_labeled_manifest.csv
python scripts\preprocess_lndb_roi.py --config configs\preprocess\lndb_roi.yml
```

训练与实验：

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

质量检查：

```powershell
python check_env.py --strict
python check_all.py --strict
python -m ruff check .
python -m pytest
```

`check_all.py --strict` 会运行全量 pytest，耗时明显长于文档级检查。

## 归档实验

旧 15 路论文路线报告位于：

```text
artifacts/reports/paper_models_fold0_comparison.json
artifacts/reports/paper_models_fold0/
```

这些结果保留为探索记录。注意：

- 旧 3D 路线基于修复前的 3D 数据或 proxy mask，不作为正式 3D 性能声明。
- 2.5D 论文路线可作为结构参考，但目前没有超过 ConvNeXt 主线。
- LN-DETR、nnU-Net exact、MedicalNet pretrained 等路线需要检测/分割标注或官方预训练权重，不能用随机初始化结果冒充。

## 数据与 Git 边界

不提交到 GitHub：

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
- 原始 CT、用户上传、模型权重、个人路径、生成报告和 release 包

## 已知问题

1. 历史固定 `0.5` baseline 已被新的 Platt + Youden 工作点替代，但旧报告中仍可能存在历史 ConvNeXt-Tiny 或 fold0-only 记录，引用时以 `configs/inference/demo.yml` 和最新三阶段消融报告为准。
2. 当前 runtime 已同时合入阈值/校准、轻量增强和训练策略，但后续新实验仍应保持单因素边界。
3. ConvNeXt V2 当前直接 fine-tune 多数单类坍缩，不能直接否定模型家族，需要重新设计训练策略。
4. 3D 数据已经合格，但 3D 模型训练不完整，不能作为主线。
5. LDNb test 无标签，不能算 AUC/F1；LDNb labeled 需要先裁成 ROI，且只能做冻结外部鲁棒性验证。

## 下一步

1. 重新跑一次 smoke benchmark，确保报告里的 model version 与当前 `configs/inference/demo.yml` 一致。
2. 如果继续优化 2.5D 主线，优先做新的单因素候选，不要把多个变量混在一起。
3. 将 Top-2 ConvNeXt soft-vote、ConvNeXt V2 和 3D 路线都保持为独立分支，只有在新证据足够强时再合并。
