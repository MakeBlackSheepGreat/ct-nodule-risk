# CT 肺结节智能分类与可解释性风险分级系统

本项目构建一个基于胸部 CT 的肺结节良恶性风险分级研究原型。系统围绕完整演示链路设计：读取 DICOM 输入，完成候选定位、ROI 分割、2.5D 分类、Grad-CAM 可解释性展示、结构化结果汇总和报告导出。

项目仅用于科研演示和方法验证，不构成临床诊断、治疗建议或正式 Lung-RADS 结论。

## 核心能力

- 支持上传单个 DICOM 文件或 DICOM 文件夹；文件夹输入会按序列读取并做候选筛选，单文件输入只适合快速演示或烟雾测试。
- 输出候选级风险分级、恶性概率、置信度提示、候选所在层面、相邻层信息、ROI 分割图和 Grad-CAM 热力图。
- 前端只负责上传、进度、候选切换、可视化和报告下载；阈值、校准、风险映射和警告规则均由后端统一完成。
- demo 与 benchmark 共用同一个 `CTNoduleInferenceService` 和同一份 `configs/inference/demo.yml`，避免演示逻辑与评估逻辑分裂。
- 对缺失 CT 元数据、候选定位回退、模型权重缺失、可解释性图生成失败等情况输出中文警告。

## 当前正式主线

当前 runtime 以 [configs/inference/demo.yml](configs/inference/demo.yml) 为准。正式主线保持为 6 通道 2.5D ConvNeXt-Small 分类方案：

| 项目 | 当前配置 |
| --- | --- |
| `model_version` | `roi-2p5d-convnext-small-segmask-mainline-mixup-blend` |
| 主干模型 | ConvNeXt-Small |
| 输入形式 | 5 张相邻 CT slice + 1 张 ROI mask |
| 分类输入通道 | 6 |
| 候选定位 | `lung_aware_connected_component_v1` |
| ROI 分割器 | `roi_2p5d_unet_segmenter` |
| 分割阈值 | `0.5` |
| 分类阈值 | `0.3` |
| 校准方式 | Platt scaling |
| 模型融合 | 原 6 通道主线 fold0 与 mixup fold0 做 50/50 概率平均 |
| Grad-CAM | 默认开启 |

这里的“置信度”不是临床统计意义上的置信区间，而是模型输出概率相对当前阈值的分界距离，用于辅助候选排序和结果复核。

## 技术路线

### 1. 2.5D 相邻切片分类

系统不直接使用重型 3D 网络作为主线，而是取结节候选中心附近的多张 CT slice 建模。这样可以保留局部上下文，同时把显存、推理时间和部署复杂度控制在本地演示可接受范围内。

### 2. ROI mask 作为第 6 通道

主线分类器不仅接收 5 张 CT slice，还接收 ROI U-Net 生成的二值 mask。mask 通道提供“模型应该重点关注哪里”的结构先验，使分类器在预测风险时同时利用影像灰度信息和候选区域信息。

这条路线的收益和代价都很明确：AUC 与 specificity 有提升，结果证据更直观；同时 sensitivity 会受到候选定位和 mask 质量影响，因此系统保留了候选定位回退提示和可视化复核证据。

### 3. 可解释性证据链

每个候选会尽量输出三类证据：

- 候选定位图：显示当前候选位于序列中的层面和位置。
- 结节分割结果：来自 ROI U-Net 的候选区域 mask。
- Grad-CAM 热力图：显示分类模型在当前候选上的主要关注区域。

这些图像用于解释模型依据，不等同于人工确认的病灶轮廓，也不应被当作临床诊断证据。

### 4. 轻量可部署设计

当前主线优先选择可在本地 Windows 工作站稳定运行的模型结构。3D 模型、多分支大融合和 radiomics late fusion 均作为实验候选保留，没有替代当前 runtime。

## 实验结果摘要

### Backbone 筛选

在多种轻量主干中，ConvNeXt-Small 的综合表现最稳定，因此作为 2.5D 主线基础。

| 排名 | 模型 | AUC | Accuracy | Sensitivity | Specificity | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | ConvNeXt-Small | 0.8183 | 0.7650 | 0.6761 | 0.8299 | 0.7083 |
| 2 | ConvNeXt-Tiny | 0.7937 | 0.7206 | 0.6932 | 0.7407 | 0.6768 |
| 3 | ResNeXt50-32x4d | 0.7853 | 0.7206 | 0.6477 | 0.7739 | 0.6618 |
| 4 | ConvNeXt-Nano | 0.7825 | 0.7206 | 0.7528 | 0.6971 | 0.6946 |
| 5 | DenseNet121 | 0.7804 | 0.7350 | 0.6506 | 0.7967 | 0.6745 |

### ConvNeXt-Small 5-fold 稳定性

| 指标 | 结果 |
| --- | ---: |
| AUC mean | 0.8262 |
| AUC std | 0.0079 |
| Accuracy mean | 0.7449 |
| Sensitivity mean | 0.7272 |
| Specificity mean | 0.7621 |
| F1 mean | 0.6894 |
| Best-epoch AUC mean | 0.8434 |

### 6 通道 mask 消融

| 模型 | 数据集 | AUC | Accuracy | Sensitivity | Specificity | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5 通道对照 | LIDC fold0 | 0.8248 | 0.7249 | 0.8297 | 0.6533 | 0.7099 |
| 6 通道 mask | LIDC fold0 | 0.8452 | 0.7739 | 0.7276 | 0.8055 | 0.7231 |
| 5 通道对照 | LDNb labeled | 0.8336 | 0.8270 | 0.6765 | 0.8506 | 0.5140 |
| 6 通道 mask | LDNb labeled | 0.8509 | 0.8926 | 0.5588 | 0.9448 | 0.5846 |

### ROI 分割模型

| 指标 | 结果 |
| --- | ---: |
| Dice | 0.8491 |
| IoU | 0.7518 |
| Precision | 0.8456 |
| Recall | 0.8882 |

### 当前 runtime 复评

| 评估集 | AUC | Accuracy | Sensitivity | Specificity | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LIDC 内部复评 | 0.9103 | 0.8222 | 0.8660 | 0.8000 | 0.7656 |
| LDNb labeled 外部复评 | 0.8726 | 0.8986 | 0.5735 | 0.9494 | 0.6047 |

## 已验证但未合入的优化

后续优化按“单因素、内部筛选、外部冻结验证”的原则执行。没有满足完整合入门槛的候选不会写入 demo runtime。

| 优化方向 | 最佳观察 | 结论 |
| --- | --- | --- |
| ROI mask 质量门控 | 外部 AUC 小幅增加，但内部 AUC 下降 | 放弃 |
| mask 阈值与最大连通域 | `threshold=0.65 + LCC` 外部 F1 有改善 | 内部 AUC 下降，放弃 |
| OOF logit 融合 / 轻量 stacking | logit average 指标接近主线 | 校准指标未改善，放弃 |
| seed soup / 权重平均 | 内外部均退化 | 放弃 |
| 完整 5-fold mixup / blend | 内部 AUC 提升，外部 F1 下降 | 放弃 |
| radiomics late fusion | 外部域偏移严重 | 放弃 |
| 多分支 AUC-focused logit stack | 外部 AUC 最高观察值 0.8957 | 作为 benchmark 候选保留，不合入 runtime |

目前观察到的最高外部 AUC 为 `0.8957`，相对当前 runtime 的 `0.8726` 提升 `+0.0231`。该路线需要 15 个 checkpoint，推理成本显著增加，并且属于外部观察最优结果，不适合作为正式 runtime 晋级依据。因此当前 demo 仍保持轻量 6 通道 mixup blend 主线。

## 快速启动

推荐使用 Conda 环境 `PN-RISK`。

```powershell
conda env create -f environment.yml
conda activate PN-RISK
```

启动前可做一次基础检查：

```powershell
python check_env.py --strict
python -m pytest tests\smoke\test_quickstart_commands.py tests\unit\test_config_loading.py -q
```

一键启动前端和后端：

```powershell
.\start_demo.bat
```

脚本会打开两个 PowerShell 窗口：

- 后端：`http://127.0.0.1:8000`
- 前端：`http://127.0.0.1:5173`

停止演示时关闭这两个窗口即可。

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

## 复现实验

### 数据处理

```powershell
python scripts\inspect_data.py --config configs\paths.example.yml
python scripts\extract_lidc_annotations.py --config configs\data\lidc_roi.yml
python scripts\make_split.py --annotations data\interim\annotations\lidc_nodules.csv
python scripts\check_split_leakage.py --split data\interim\splits\lidc_patient_5fold.csv
python scripts\preprocess_lidc.py --config configs\preprocess\lidc_roi.yml
python scripts\make_roi_dataset.py --config configs\data\lidc_roi.yml
```

### 训练与评估

```powershell
python scripts\train_roi_classifier.py --config configs\train\roi_2p5d_convnext_small.yml
python scripts\train_convnext_small_5fold.py --config configs\experiments\convnext_small_5fold.yml
python scripts\evaluate_convnext_small_ablation_lidc_lndb.py --config configs\experiments\convnext_small_ablation_lidc_lndb.yml
python scripts\train_roi_segmenter.py --config configs\train\roi_2p5d_unet_segmenter.yml
python scripts\run_segmask_mainline_optimization.py --config configs\experiments\segmask_mainline_optimization.yml
python scripts\run_mainline_four_point_optimization.py --config configs\experiments\mainline_four_point_optimization.yml --stage all
python scripts\run_second_round_refinement.py --config configs\experiments\second_round_refinement.yml --stage all
```

### Benchmark

```powershell
python scripts\benchmark_lidc.py `
  --config configs\inference\demo.yml `
  --manifest data\interim\benchmark\lidc_benchmark_manifest.example.csv `
  --output artifacts\reports\lidc_benchmark.json
```

## 项目结构

```text
app/          FastAPI API、运行时适配和启动入口
frontend/     React + TypeScript + Vite 前端
configs/      数据、预处理、训练、推理和实验配置
src/          共享核心代码
scripts/      命令行入口和实验脚本
tests/        unit / smoke / integration 测试
docs/         架构、模型和报告文档
artifacts/    报告、checkpoint、可视化证据和 release 产物
packaging/    打包说明与排除清单
```

## 数据与合规边界

- 训练和内部验证使用 patient-level 切分，避免同一患者跨 fold 泄漏。
- LDNb labeled 只作为冻结外部验证集，不用于拟合阈值、校准参数、融合权重或候选选择。
- LDNb test 无公开标签，只用于冻结推理和格式检查，不计算 AUC/F1。
- 用户上传数据默认只用于当次推理，不自动进入训练集。
- 原始医学数据、用户上传文件、个人环境配置和大体积中间产物不作为代码提交内容。
- 任何结果对外展示时都必须保留科研原型免责声明。

## 公开预训练模型说明

主线分类器使用 `timm/convnext_small.fb_in1k` 作为 ImageNet-1k 预训练初始化。运行时只加载本地微调后的 checkpoint，不在线下载公开权重，也不把公开预训练模型直接作为医学判断依据。

| 项目 | 说明 |
| --- | --- |
| 来源 | `timm/convnext_small.fb_in1k` |
| 预训练数据 | ImageNet-1k |
| 许可证 | Apache-2.0 |
| 项目用途 | 特征初始化与迁移学习 |
| 运行方式 | 加载本地微调 checkpoint |

## 常用检查

```powershell
python check_env.py --strict
python check_all.py --strict
python -m ruff check .
python -m pytest
```

## 免责声明

本项目为科研和方法验证原型。系统输出仅用于演示、复核和方法研究，不构成临床诊断、治疗建议或正式 Lung-RADS 结论。
