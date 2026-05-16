# 近年肺结节分类模型调研与主线选择

检索时间：2026-05-13  
范围：2024-2026 年肺结节 CT 分类、良恶性风险分层、检测/分割-分类联合模型，以及对本项目有直接工程价值的数据集论文。结论只用于指导主线设计；任何性能宣称仍必须来自本地 `LIDC-IDRI` 患者级划分训练和 `LDNb` 冻结测试。

## 结论先行

当前主线仍确定为：

```text
model_version: roi-2p5d-convnext-tiny-mainline-v1
model_family: roi_2p5d_convnext_tiny
runtime_config: configs/inference/demo.yml
training_config: configs/train/roi_2p5d_convnext_tiny.yml
conda_env: PN-RISK
```

选择理由：

1. 近年论文的共同方向是 ROI/病灶候选区域、多尺度上下文、注意力/Transformer、分割或定位证据、可解释热图，而不是未定位的整张 CT 直接分类。
2. 多篇论文报告了很强的 3D 或 Transformer 结果，但数据划分、标签定义、外部验证和硬件成本不完全可比，不能直接拿论文指标替代本地 benchmark。
3. 本项目第一版需要能在本地 8GB 级 GPU 上复现，且必须同时服务 demo 和 benchmark；因此 2.5D ConvNeXt-Tiny 是主线，ResNet18 与 radiomics 是基线，LungDxFormer/M3Net/LNMSNet/MA-SwinT 是后续升级候选。
4. 所有正式指标必须满足患者级 split、防泄漏检查、阈值来源、训练日志、ROC/PR/混淆矩阵、失败案例和 README 记录。

## 论文依据清单

| 序号 | 论文/来源 | 年份 | 关键方法 | 对本项目的采用方式 |
| --- | --- | --- | --- | --- |
| 1 | LungDxFormer: transformer-CNN hybrid with dynamic spatial attention | 2026 | CNN-Transformer hybrid、Dynamic Spatial Attention、三分类 benign/indeterminate/malignant、Grad-CAM | 升级候选；支持“局部+全局+解释”的方向 |
| 2 | Multi-phase framework with MA-SwinT and embedding attention | 2026 | 先分割后分类，DeepLabv3+、Multiscale Adaptive Swin Transformer、MEAM | P3 候选定位/分割扩展；证明分类应承接 lesion evidence |
| 3 | LNMSNet: multi-task segmentation and malignancy classification | 2026 | 3D 单阶段多任务网络，ResNet-18 encoder，多尺度卷积，分类分支 | 后续多任务升级候选；当前只吸收“分割+分类共享表征”原则 |
| 4 | M3Net: Macro-Meso-Micro hierarchical 3D network | 2026 | 临床启发的 3D 多尺度输入、层级 cross-attention、LIDC-IDRI + 临床集 | 3D 升级候选；说明局部结构、周围组织、全局上下文都重要 |
| 5 | A multi-attention deep architecture to stratify lung nodule malignancy | 2025 | 32x32x5 体素 ROI、多头多尺度注意力、四级恶性程度分层 | 直接支持 2.5D/薄体积 ROI 起步和多类别风险分层路线 |
| 6 | A novel method based on MCNN for identifying lung nodules | 2025 | 多尺度卷积网络、预处理增强、LIDC-IDRI/公共数据验证 | 支持轻量多尺度 CNN baseline 和可复现预处理优先 |
| 7 | FocalNeXt: ConvNeXt augmented FocalNet | 2025 | ConvNeXt + FocalNet/self-attention，用于 CT 肺癌分类 | 支持选择 ConvNeXt 系主干，但不直接采用重型 FocalNet |
| 8 | MAEMC-NET: hybrid self-supervised learning for SPN malignancy | 2025 | MAE/对比学习思想，自监督预训练，外部数据验证 | 后续预训练/小样本增强候选；当前先保证监督主线 |
| 9 | MIFNet: multi-scale interleaved fusion integrated network | 2024 | 轻量 CNN、多尺度交错融合、约 0.7M 参数、LUNA/LIDC 衍生数据 | 支持轻量化与多尺度卷积，不盲目上重模型 |
| 10 | GC-WIR: 3D global coordinate attention wide inverted ResNet | 2024 | 3D WIRN + 3D Global Coordinate Attention，小结节良恶性分类 | 3D 注意力候选；强调小结节定位和空间坐标注意力 |
| 11 | MCAT-Net: transformer with multiple thresholds and coordinate attention | 2024 | 多阈值特征分离、坐标注意力、Transformer，LIDC-IDRI + LNDb 分割 | 支持 LDNb 作为冻结外部集和候选定位扩展 |
| 12 | Cross Spatio-Temporal Pathology-based Lung Nodule Dataset | 2024 | 病理标注肺结节数据集，验证 ResNet/ConvNeXt/ResNeXt/EfficientNet 等分类网络 | 支持把 ConvNeXt 纳入候选池，并要求病理/标签来源可追溯 |
| 13 | Lung Nodule Dataset with Histopathology-based Cancer Type Annotation | 2024 | 组织病理癌种标签、检测与分类数据集 | 支持后续外部数据扩展和更可信标签策略 |
| 14 | LN-DETR: cross-scale feature fusion and re-weighting for lung nodule detection | 2025 | RT-DETR 改造、跨尺度融合、局部/全局重加权，LIDC-IDRI 检测 | P3 候选检测路径；不进入当前 ROI 分类主线 |

## 对主线模型的具体影响

- **当前主线**：`roi_2p5d_convnext_tiny`。它吸收 ConvNeXt/FocalNeXt 类论文中的现代卷积主干思想，但保持 2.5D ROI 输入，降低显存和实现风险。
- **必须保留的基线**：`radiomics_logreg`、`roi_2p5d_resnet18`。用于验证标签、split、预处理和数据泄漏，不以高指标为唯一目标。
- **下一批候选**：LungDxFormer-style hybrid、Swin/MA-SwinT、M3Net-style 3D multi-scale、LNMSNet-style segmentation-classification multi-task。
- **暂不做的事**：在没有候选定位/分割验证前，不让 `LDNb` 的 full CT 直接进入风险分级；不把论文指标直接写成项目指标；不在未完成 `PN-RISK` 环境和 checkpoint 训练前声明真实模型性能。

## 参考链接

1. LungDxFormer, Scientific Reports 2026: https://www.nature.com/articles/s41598-026-50449-7
2. Multi-phase MA-SwinT + MEAM, Scientific Reports 2026: https://www.nature.com/articles/s41598-025-31147-2
3. LNMSNet, Frontiers in Medicine 2026: https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2026.1773338/full
4. M3Net, Information Fusion 2026: https://doi.org/10.1016/j.inffus.2026.104334
5. Multi-attention malignancy stratification, Medical Engineering & Physics 2025: https://doi.org/10.1016/j.medengphy.2025.104305
6. MCNN lung nodule identification, Scientific Reports 2025: https://www.nature.com/articles/s41598-025-21582-6
7. FocalNeXt, Expert Systems with Applications 2025: https://doi.org/10.1016/j.eswa.2024.125553
8. MAEMC-NET, Frontiers in Medicine 2025: https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2025.1507258/full
9. MIFNet, Scientific Reports 2024: https://www.nature.com/articles/s41598-024-79058-y
10. GC-WIR, BMC Pulmonary Medicine 2024: https://link.springer.com/article/10.1186/s12890-024-03272-7
11. MCAT-Net, Scientific Reports 2024: https://www.nature.com/articles/s41598-024-82877-8
12. Cross Spatio-Temporal Pathology-based Dataset, Scientific Data 2024: https://www.nature.com/articles/s41597-024-03851-7
13. Histopathology-based Cancer Type Annotation Dataset, Scientific Data 2024: https://www.nature.com/articles/s41597-024-03658-6
14. LN-DETR, Scientific Reports 2025: https://www.nature.com/articles/s41598-025-00309-7
