# 基于胸部 CT 的肺结节智能分类与可解释性恶性风险分级系统

[English Version](README_EN.md)

本项目构建一个面向胸部 CT 肺结节良恶性风险分级的研究原型。系统以 DICOM 序列或 DICOM 文件输入为起点，完成序列读取与排序、候选定位、ROI 裁剪、ROI mask 生成、2.5D 六通道分类、概率校准、Grad-CAM 可解释性展示和结构化报告导出。

项目输出仅用于科研演示、方法验证和结果复核，不构成临床诊断、治疗建议或正式 Lung-RADS 结论。

## 系统能力

- 支持上传单个 DICOM 文件或 DICOM 文件夹。DICOM 文件夹会按序列读取并筛选候选；单文件上传主要用于快速演示或烟雾测试。
- 对每个候选输出恶性风险概率、低/中/高风险分级、候选中心层、相邻 DICOM 层、候选框、ROI mask、分割预览和 Grad-CAM 热力图。
- 对同一肺部存在多个候选结节的情况，系统按候选逐一展示概率和证据，不把多个候选压缩为单一患者级诊断结论。
- 前端负责上传、分析进度、候选切换、可视化和报告下载；后端统一负责 DICOM 处理、推理、阈值、校准、风险映射和警告规则。
- demo 与 benchmark 共用 `CTNoduleInferenceService` 和 [configs/inference/demo.yml](configs/inference/demo.yml)，保证演示结果和批量评估结果来自同一套推理逻辑。

## 当前正式主线

当前 runtime 以 [configs/inference/demo.yml](configs/inference/demo.yml) 为准。正式主线为：

```text
roi-2p5d-convnext-small-segmask-mainline-mixup-blend
```

| 配置项 | 当前设置 |
| --- | --- |
| 分类主干 | ConvNeXt-Small |
| 输入形式 | 2.5D 六通道，5 张相邻 CT slice + 1 张 ROI mask |
| 分类输入通道 | 6 |
| 候选定位 | `lung_aware_connected_component_v1` |
| ROI 分割器 | `roi_2p5d_unet_segmenter` |
| mask 阈值 | `0.5` |
| 分类 operating point | `0.3` |
| 校准方式 | Platt calibration |
| 融合方式 | 原 6 通道模型与 mixup 变体做 50/50 probability blend |
| Grad-CAM | 默认开启 |

这里的“置信度”定义为预测概率相对固定阈值的距离，用于说明模型判断离阈值有多远；它不是临床统计意义上的置信区间。

## 技术路线

### 2.5D 六通道输入

肺结节 ROI 分类需要保留局部层间上下文，但完整 3D 网络会显著增加显存、推理延迟和部署复杂度。本项目采用 2.5D 输入：围绕候选中心层抽取 5 张相邻 CT slice，再拼接 1 张 ROI U-Net 生成的候选区域 mask。

```text
X_ct = stack(I[z-2], I[z-1], I[z], I[z+1], I[z+2])
M    = 1(sigmoid(U-Net(X_ct)) >= 0.5)
X_6  = concat_channel(X_ct, M)
p    = ConvNeXt-Small(X_6)
```

第 6 通道 ROI mask 的角色是结构先验：提示分类器“候选区域在哪里”，帮助模型同时利用灰度纹理、有限层间上下文和候选区域信息。ROI mask 不等同于人工确认的临床金标准分割。

### 候选级证据链

系统把候选定位、结构先验和模型关注区域分开展示：

- 候选定位图：用于复核候选位于哪些 DICOM 层面。
- ROI mask / 分割预览：表示分割模型生成的候选区域先验。
- Grad-CAM：表示分类网络对局部区域的响应，不等同于病理因果解释。

## 数据来源与使用边界

| 数据或权重 | 来源 | 项目用途 | 使用边界 |
| --- | --- | --- | --- |
| LIDC-IDRI | The Cancer Imaging Archive, DOI: `10.7937/K9/TCIA.2015.LO9QL9SX` | 内部训练、内部验证、ROI 参考轮廓和恶性评分来源 | 使用 patient-level 划分，避免同一患者跨 fold 泄漏 |
| LNDb | LNDb 官方数据页面与数据库论文 `arXiv:1911.08434` | 冻结外部验证队列 | 仅用于外部鲁棒性评估，不用于训练、阈值选择、校准或融合权重调参 |
| ImageNet-1k 预训练权重 | `timm/convnext_small.fb_in1k` 模型卡 | ConvNeXt-Small 初始化 | 运行时只加载本地微调 checkpoint，不在线下载公开权重，不把公开权重直接作为医学判断依据 |

用户上传数据默认只用于当次推理，不自动进入训练集。原始医学数据、用户上传文件、个人环境配置和大体积中间产物不作为代码提交内容。

## 实验结果摘要

### 单模型主干筛选

我们先比较多种轻量化 backbone 的内部验证表现。ConvNeXt-Small FB 在 fold0 筛选中取得 AUC `0.8183`、accuracy `0.7650`、sensitivity `0.6761`、specificity `0.8299`、F1-score `0.7083`，综合表现较稳，因此作为后续 2.5D 主干。

| 模型 | AUC | Accuracy | Sensitivity | Specificity | F1-score |
| --- | ---: | ---: | ---: | ---: | ---: |
| ConvNeXt-Small FB | 0.8183 | 0.7650 | 0.6761 | 0.8299 | 0.7083 |
| ConvNeXt-Tiny FB | 0.8112 | - | - | - | 0.6871 |
| ConvNeXt-Femto | 0.8106 | - | - | - | 0.7110 |
| ConvNeXt-Tiny IN12K | 0.8000 | - | - | - | - |
| ConvNeXt-Atto | 0.7999 | - | - | - | - |
| ConvNeXt-Pico | 0.7979 | - | - | - | - |

### ConvNeXt-Small 5-fold 稳定性

| 指标 | 结果 |
| --- | ---: |
| AUC mean | 0.8262 |
| AUC std | 0.0079 |
| Accuracy mean | 0.7449 |
| Sensitivity mean | 0.7272 |
| Specificity mean | 0.7621 |
| Precision mean | 0.6789 |
| F1 mean | 0.6894 |
| Best-epoch AUC mean | 0.8434 |

### 6 通道 mask 消融与主线结果

| 模型或阶段 | 验证队列 | AUC | Accuracy | Sensitivity | Specificity | F1-score |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5 通道对照 | 内部 fold0 | 0.8248 | 0.7249 | 0.8297 | 0.6533 | 0.7099 |
| 6 通道 mask | 内部 fold0 | 0.8452 | 0.7739 | 0.7276 | 0.8055 | 0.7231 |
| 5 通道对照 | LNDb 外部验证 | 0.8336 | 0.8270 | 0.6765 | 0.8506 | 0.5140 |
| 6 通道 mask | LNDb 外部验证 | 0.8509 | 0.8926 | 0.5588 | 0.9448 | 0.5846 |
| 当前主线 blend | 内部验证 | 0.8486 | 0.7500 | 0.8328 | 0.6934 | 0.7300 |
| 当前主线 blend | LNDb 外部验证 | 0.8726 | 0.8867 | 0.6471 | 0.9241 | 0.6069 |

外部验证混淆矩阵为 `TN=402, FP=33, FN=24, TP=44`。当前主线外部 specificity 较高，sensitivity 仍是后续优化重点。

### mixup blend 与校准消融

训练侧单因素优化中，mixup 单模型具有外部 AUC 提升价值，但较高融合比例会造成 F1-score 下降。最终主线选择 `mixup blend 50% + Platt calibration`。

| 候选 | 改动因素 | 内部 dAUC | 外部 dAUC | 外部 dF1 | 决策 |
| --- | --- | ---: | ---: | ---: | --- |
| mixup blend 25% | mixup + Platt | +0.0028 | +0.0144 | +0.0095 | 未选为最终主线 |
| mixup blend 40% | mixup + Platt | +0.0031 | +0.0195 | +0.0095 | 未选为最终主线 |
| mixup blend 50% | mixup + Platt | +0.0034 | +0.0217 | +0.0000 | 合入主线 |
| mixup blend 60% | mixup + Platt | +0.0037 | +0.0233 | -0.0042 | 放弃 |
| mixup blend 75% | mixup + Platt | +0.0038 | +0.0251 | -0.0083 | 放弃 |

该候选相较 6 通道基线提升外部 AUC，且外部 F1、sensitivity、specificity 不下降；内部 Brier score 改善 `0.00165`，negative log-likelihood 改善 `0.00571`。

### ROI 分割模型

ROI U-Net 用于生成第 6 通道 mask 和分割预览。当前 ROI 层面 contour-derived mask 验证结果如下：

| 指标 | 结果 | 含义 |
| --- | ---: | --- |
| Dice | 0.8491 | 预测 mask 与参考 mask 的重叠程度 |
| IoU | 0.7518 | 预测区域与参考区域的交并比 |
| Precision | 0.8456 | 预测为候选区域的像素中有多少与参考区域一致 |
| Recall | 0.8882 | 参考候选区域被预测 mask 覆盖的比例 |

## 快速启动

推荐使用 Conda 环境 `PN-RISK`。

```powershell
conda env create -f environment.yml
conda activate PN-RISK
```

启动前可做基础检查：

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

## 常用检查

```powershell
python check_env.py --strict
python check_all.py --strict
python -m ruff check .
python -m pytest
npm --prefix frontend run build
```

## 开源协议

本仓库中的项目代码、配置、测试和文档采用 Apache License 2.0 开源，详见 [LICENSE](LICENSE)。

该协议仅覆盖本仓库自行编写的代码与文档，不覆盖外部医学数据、用户上传数据、受外部条款约束的数据、公开预训练权重、微调后的模型 checkpoint 或由受限数据生成的中间产物。LIDC-IDRI、LNDb、ImageNet-1k 预训练权重和相关论文/报告规范的来源、引用与使用边界见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。项目级数据与模型治理规则见 [docs/data_and_model_governance.md](docs/data_and_model_governance.md)。

## 参考文献与外部来源

[1] Armato III, S. G., McLennan, G., Bidaut, L., et al. Data From LIDC-IDRI. The Cancer Imaging Archive, 2015. DOI: [10.7937/K9/TCIA.2015.LO9QL9SX](https://www.cancerimagingarchive.net/collection/lidc-idri/).

[2] Armato III, S. G., McLennan, G., Bidaut, L., et al. The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): A completed reference database of lung nodules on CT scans. *Medical Physics*, 38(2):915-931, 2011. DOI: [10.1118/1.3528204](https://doi.org/10.1118/1.3528204).

[3] Pedrosa, J., Aresta, G., Ferreira, C., et al. LNDb: A Lung Nodule Database on Computed Tomography. arXiv: [1911.08434](https://arxiv.org/abs/1911.08434), 2019.

[4] Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., Xie, S. A ConvNet for the 2020s. CVPR 2022. arXiv: [2201.03545](https://arxiv.org/abs/2201.03545).

[5] Wightman, R. `timm/convnext_small.fb_in1k` model card. Hugging Face, ImageNet-1k pretrained ConvNeXt-Small, Apache-2.0 license: [model card](https://huggingface.co/timm/convnext_small.fb_in1k).

[6] Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., Fei-Fei, L. ImageNet: A Large-Scale Hierarchical Image Database. CVPR 2009. DOI: [10.1109/CVPR.2009.5206848](https://doi.org/10.1109/CVPR.2009.5206848).

[7] Ronneberger, O., Fischer, P., Brox, T. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015. arXiv: [1505.04597](https://arxiv.org/abs/1505.04597).

[8] Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., Batra, D. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV 2017 / IJCV 2019. arXiv: [1610.02391](https://arxiv.org/abs/1610.02391).

[9] Zhang, H., Cisse, M., Dauphin, Y. N., Lopez-Paz, D. mixup: Beyond Empirical Risk Minimization. ICLR 2018. arXiv: [1710.09412](https://arxiv.org/abs/1710.09412).

[10] Platt, J. C. Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods. *Advances in Large Margin Classifiers*, 1999.

[11] Tejani, A. S., Klontzas, M. E., Gatti, A. A., et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update. *Radiology: Artificial Intelligence*, 6(4), 2024. DOI: [10.1148/ryai.240300](https://pubs.rsna.org/doi/10.1148/ryai.240300).

[12] Bossuyt, P. M., Reitsma, J. B., Bruns, D. E., et al. STARD 2015: an updated list of essential items for reporting diagnostic accuracy studies. *BMJ*, 351:h5527, 2015. DOI: [10.1136/bmj.h5527](https://www.bmj.com/content/351/bmj.h5527).

[13] Vasey, B., Nagendran, M., Campbell, B., et al. Reporting guideline for the early-stage clinical evaluation of decision support systems driven by artificial intelligence: DECIDE-AI. *Nature Medicine*, 28:924-933, 2022. DOI: [10.1038/s41591-022-01772-9](https://www.nature.com/articles/s41591-022-01772-9).

[14] Collins, G. S., Moons, K. G. M., Dhiman, P., et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ*, 385:e078378, 2024. DOI: [10.1136/bmj-2023-078378](https://www.bmj.com/content/385/bmj-2023-078378).

## 免责声明

本项目为科研和方法验证原型。系统输出仅用于演示、复核和方法研究，不构成临床诊断、治疗建议或正式 Lung-RADS 结论。
