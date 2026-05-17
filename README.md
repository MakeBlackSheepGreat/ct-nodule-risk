# CT 肺结节风险分级系统

本项目面向题目三“基于胸部、腹部 CT 影像的智能分割、分类与量化分析”，当前主线聚焦肺结节 2.5D 分类。目标不是只训练一个模型，而是交付一个可复现、可演示、可批量验证的研究原型，输出风险分级、置信度、候选定位、解释证据和结构化报告。

项目仅用于科研演示和方法验证，不构成临床诊断、治疗建议或正式 Lung-RADS 结论。

## 题目对齐

- 分类主线：以肺结节良恶性/风险分级为核心输出。
- 分割与定位：以候选定位、ROI 分割和 Grad-CAM 证据支撑分类结果。
- 量化分析：保留直径、体积、形态和结构化字段，便于实验报告和答辩展示。
- 复现要求：demo 与 benchmark 共用同一推理核心、同一输出结构和同一 warning 规则。

## 项目创新点

### 1. 2.5D 近邻切片建模

把结节中心附近的多张 CT slice 作为输入，而不是直接上重 3D 网络。这样既保留了上下文信息，又能控制算力和部署成本，适合 8GB 级本地 GPU 和本地演示场景。

### 2. 轻量主干 + patient-level 纪律

在多种轻量 backbone 中筛选出 ConvNeXt-Small 作为主干，并严格使用 patient-level 5-fold 切分。这个组合让模型在稳定性和可复现性之间取得了比较好的平衡。

### 3. ROI mask 作为第 6 通道

这是当前最核心的创新点。先用 2.5D ROI U-Net 提取候选区域的二值 mask，再把 mask 作为第 6 通道送入分类器。也就是说，分类模型不只看 5 张 CT slice，还能直接利用“哪里是结节”的结构先验。

这个设计带来的收益很明确：

- AUC 提升
- specificity 提升
- 输出证据更直观
- demo 更容易解释

代价也同样明确：

- sensitivity 会下降一些
- 对候选定位质量更敏感

### 4. 候选定位 + Grad-CAM 的证据链

完整 DICOM 文件夹不会被直接当作最终结论输入，而是先经过候选定位，再进入 ROI 分割和分类。最终展示时同时给出候选位置、分割结果和 Grad-CAM 热力图，保证“分到哪里、为什么这么判”是连起来的。

### 5. demo / benchmark 共享同一推理核心

demo 和 benchmark 都调用同一个 `CTNoduleInferenceService`。前端只负责展示，后端统一负责输入校验、预处理、模型推理、阈值映射、warning 和报告输出，避免出现“演示一套、评测一套”的问题。

### 6. 轻量可部署

项目优先保留能在本地稳定跑通的方案，3D 模型目前只作为对照实验，不抢占主线。这样更符合题目对“轻量化、可部署、临床友好”的偏好。

## 实验报告摘要

### 数据与边界

- 内部训练与验证主数据：LIDC-IDRI
- 冻结外部鲁棒性验证：LDNb labeled ROI
- 冻结推理检查：LDNb test，无标签，不计算 AUC/F1
- 2.5D 输入形状：`(5, 224, 224)`
- 当前正式主线：6 通道，5 张 CT slice + 1 张 ROI mask
- 当前 demo 阈值：`0.3`，阈值来源为 `candidate_blend:mixup_blend0.50_platt_best_f1`

### 1. Backbone 筛选

在多个轻量 backbone 中，ConvNeXt-Small 表现最稳，是当前 2.5D 主线的基础。


| 排名 | 模型            |    AUC | Accuracy | Sensitivity | Specificity |     F1 |
| ---- | --------------- | -----: | -------: | ----------: | ----------: | -----: |
| 1    | ConvNeXt-Small  | 0.8183 |   0.7650 |      0.6761 |      0.8299 | 0.7083 |
| 2    | ConvNeXt-Tiny   | 0.7937 |   0.7206 |      0.6932 |      0.7407 | 0.6768 |
| 3    | ResNeXt50-32x4d | 0.7853 |   0.7206 |      0.6477 |      0.7739 | 0.6618 |
| 4    | ConvNeXt-Nano   | 0.7825 |   0.7206 |      0.7528 |      0.6971 | 0.6946 |
| 5    | DenseNet121     | 0.7804 |   0.7350 |      0.6506 |      0.7967 | 0.6745 |

### 2. ConvNeXt-Small 5-fold 稳定性

这部分是正式 2.5D 主线的核心证据。


| 指标                | 结果   |
| ------------------- | ------ |
| AUC mean            | 0.8262 |
| AUC std             | 0.0079 |
| Accuracy mean       | 0.7449 |
| Sensitivity mean    | 0.7272 |
| Specificity mean    | 0.7621 |
| F1 mean             | 0.6894 |
| Best-epoch AUC mean | 0.8434 |

结论很清楚：ConvNeXt-Small 的 AUC 稳定性较好，适合作为主线分类模型。相比继续堆 3D 重模型，当前阶段更值得把精力放在阈值、校准、候选证据和可解释性上。

### 3. ROI mask 第 6 通道消融

这是当前最重要的创新实验。唯一改变的是：把 5 张 CT slice 扩展为 5 张 CT slice + 1 张 ROI mask。


| 模型                      | 数据集       |    AUC | Accuracy | Sensitivity | Specificity |     F1 |
| ------------------------- | ------------ | -----: | -------: | ----------: | ----------: | -----: |
| 5 通道对照                | LIDC fold0   | 0.8248 |   0.7249 |      0.8297 |      0.6533 | 0.7099 |
| 6 通道 mask               | LIDC fold0   | 0.8452 |   0.7739 |      0.7276 |      0.8055 | 0.7231 |
| 5 通道对照                | LDNb labeled | 0.8336 |   0.8270 |      0.6765 |      0.8506 | 0.5140 |
| 6 通道 mask（阈值优化前） | LDNb labeled | 0.8509 |   0.8926 |      0.5588 |      0.9448 | 0.5846 |

这个结果说明，分割证据确实能帮助分类模型更好地聚焦结节区域，尤其能提升 AUC 和 specificity。它也说明当前系统不是“单纯分类器”，而是一个带有结构先验的 2.5D 分类框架。

### 4. ROI 分割模型

ROI 分割模型是第 6 通道的证据来源。


| 指标      |   结果 |
| --------- | -----: |
| Dice      | 0.8491 |
| IoU       | 0.7518 |
| Precision | 0.8456 |
| Recall    | 0.8882 |

### 5. 3D 基线对照

3D 路线已经做了探索，但当前还不足以替代 2.5D 主线。


| 模型                 |    AUC | 说明               |
| -------------------- | -----: | ------------------ |
| MONAI 3D ResNet18    | 0.7777 | 当前最好的 3D 对照 |
| MONAI 3D DenseNet121 | 0.7422 | 固定阈值下偏保守   |

## 当前正式主线模型

当前项目主线以 `configs/inference/demo.yml` 为准，已经合入 6 通道 ROI mask 分类方案。也就是说，系统现在调用的是 5 张 CT slice + 1 张 ROI U-Net mask 的 ConvNeXt-Small 分类器。

### 6 通道正式主线

- `model_version`: `roi-2p5d-convnext-small-segmask-mainline-mixup-blend`
- `model_family`: `roi_2p5d_convnext_small_segmask`
- `input_channels`: 6
- `candidate_localization_method`: `lung_aware_connected_component_v1`
- `segmenter_model_family`: `roi_2p5d_unet_segmenter`
- `segmenter_threshold`: 0.5
- `threshold`: 0.3
- `threshold_source`: `candidate_blend:mixup_blend0.50_platt_best_f1`
- `calibration`: `platt`
- `member_weights`: 原 6 通道主线 fold0 与 mixup fold0 各 0.5
- `role`: 当前项目正式主线，已完成 operating point 优化，并合入 mixup 50/50 blend

### 公开预训练模型来源与合规说明

主线分类器使用 `timm/convnext_small.fb_in1k` 作为初始化 backbone，属于 ImageNet-1k 预训练权重，模型卡和生态引用可追溯，许可证为 Apache-2.0。项目只把它当作特征初始化起点，随后在 LIDC ROI 数据上进行本地微调，不把公开权重直接当作最终医学结论。

- 来源：`timm/convnext_small.fb_in1k`
- 预训练数据：ImageNet-1k
- 许可证：Apache-2.0
- 用途：仅用于初始化和迁移学习，不作为医疗判断依据
- 运行方式：demo 只加载本地微调 checkpoint，不在运行时在线下载公开权重
- 合规边界：公开权重的使用、训练日志和实验报告都保留在项目内，结果仅用于科研演示和方法验证

### 5 通道对照基线

- `model_version`: `roi-2p5d-convnext-small-5fold-tta-mainline-v6`
- `model_family`: `roi_2p5d_convnext_small`
- `input_channels`: 5
- `threshold`: 0.4
- `role`: 历史 5-fold 对照基线，用来说明 6 通道方案相对 5 通道方案的改进

6 通道模型已经作为本项目正式主线合入。第一阶段 operating point 优化后，AUC 保持不变，LDNb labeled F1 从 `0.5846` 提到 `0.6069`，sensitivity 从 `0.5588` 提到 `0.6471`。随后按单因素顺序跑了 focal loss、balanced sampler、label smoothing、mixup、cutmix、warmup cosine、EMA 和 SWA；其中 mixup 单模型外部 AUC 提升明显但固定阈值下 F1 不过线。进一步做“原主线 + mixup”50/50 blend 后，LDNb labeled AUC 从 `0.8509` 提升到 `0.8726`，F1、sensitivity、specificity 均不低于原主线，并且内部校准指标更好，因此合入主线。报告中仍然保留 5 通道结果，是为了说明创新点带来的增益和代价。

## 前端简介

前端使用 React + TypeScript + Vite，职责很简单：

- 上传单个 DICOM 或 DICOM 文件夹
- 显示分析进度、候选定位、分割结果和 Grad-CAM
- 展示当前风险分级、置信度和结构化结果
- 导出结果报告

前端不负责阈值、风险映射和推理逻辑，这些都由后端统一完成。当前界面也已经去掉了完整阅片工具和三维重建视图，保持演示轻量、直接、可用。

这里的“置信度”指的是预测概率相对当前阈值的分界距离，用来辅助排序和复核，不是临床意义上的置信区间。

## 快速开始

推荐使用 Conda 环境 `PN-RISK`。

```powershell
conda env create -f environment.yml
conda activate PN-RISK

python check_env.py --strict
python -m ruff check .
python -m pytest tests\smoke\test_quickstart_commands.py tests\unit\test_config_loading.py -q
```

一键启动前端和后端：

```powershell
.\start_demo.bat
```

脚本会分别打开后端和前端日志窗口，并自动打开 `http://127.0.0.1:5173/`。停止演示时关闭这两个日志窗口即可。

手动启动后端：

```powershell
python app\main.py --config configs\inference\demo.yml --host 127.0.0.1 --port 8000
```

手动启动前端：

```powershell
cd frontend
npm install
npm run dev
```

浏览器打开 `http://127.0.0.1:5173/`。

运行 benchmark：

```powershell
python scripts\benchmark_lidc.py `
  --config configs\inference\demo.yml `
  --manifest data\interim\benchmark\lidc_benchmark_manifest.example.csv `
  --output artifacts\reports\lidc_benchmark.json
```

## 复现实验

### 2.5D 数据链路

```powershell
python scripts\inspect_data.py --config configs\paths.example.yml
python scripts\extract_lidc_annotations.py --config configs\data\lidc_roi.yml
python scripts\make_split.py --annotations data\interim\annotations\lidc_nodules.csv
python scripts\check_split_leakage.py --split data\interim\splits\lidc_patient_5fold.csv
python scripts\preprocess_lidc.py --config configs\preprocess\lidc_roi.yml
python scripts\make_roi_dataset.py --config configs\data\lidc_roi.yml
```

### 训练与实验

```powershell
python scripts\train_roi_classifier.py --config configs\train\roi_2p5d_convnext_small.yml
python scripts\train_convnext_small_5fold.py --config configs\experiments\convnext_small_5fold.yml
python scripts\evaluate_convnext_small_ablation_lidc_lndb.py --config configs\experiments\convnext_small_ablation_lidc_lndb.yml
python scripts\train_roi_segmenter.py --config configs\train\roi_2p5d_unet_segmenter.yml
python scripts\train_roi_3d_classifier.py --config configs\train\roi_3d_monai_resnet18.yml --dry-run
python scripts\train_3d_models_fold0.py --config configs\experiments\3d_models_fold0.yml
```

### 质量检查

```powershell
python check_env.py --strict
python check_all.py --strict
python -m ruff check .
python -m pytest
```

## 项目结构

```text
app/          # FastAPI API、运行时适配和启动入口
frontend/     # React + TypeScript + Vite 前端
configs/      # 数据、预处理、训练、推理、实验配置
src/          # 共享核心代码
scripts/      # 命令行入口和实验脚本
tests/        # unit / smoke / integration / fixtures
docs/         # 研究、架构、隐私、报告文档
artifacts/    # 报告、checkpoint、visual evidence、release
packaging/    # 打包说明与排除清单
```

## 数据与边界

- 训练和内部验证只使用患者级隔离的数据切分。
- 用户上传默认只用于当次推理，不自动进入训练集。
- LDNb labeled 只做冻结外部鲁棒性验证，不反向调阈值或融合权重。
- LDNb test 无标签，只能做冻结推理和格式检查。
- 任何对外结果都必须带科研原型免责声明。

## 参考报告

- `artifacts/reports/convnext_small_5fold_summary.json`
- `artifacts/reports/segmask_classification/segmask_ablation_fold0_summary.md`
- `artifacts/reports/roi_segmenter/roi_2p5d_unet_segmenter_fold0_report.json`
- `artifacts/reports/lndb_labeled_benchmark_v6.json`

## 免责声明

本项目为科研和方法验证原型。结果只用于演示和方法验证，不构成临床诊断、治疗建议或正式 Lung-RADS 结论。
