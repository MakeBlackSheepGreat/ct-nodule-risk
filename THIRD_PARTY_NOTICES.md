# 第三方来源声明（中文正文）

本文档汇总本仓库引用的第三方数据、公开预训练权重、论文和医学 AI 报告规范。本文档不是法律意见；使用者在使用、分享或再分发任何外部资产前，应自行核对上游官方条款。

## 项目代码许可证

本仓库中的项目源代码、配置文件、测试和项目自写文档采用 Apache License Version 2.0，详见 [LICENSE](LICENSE)。

该许可证不授予外部医学数据、用户上传数据、受外部条款约束的数据、公开预训练权重、微调后的 checkpoint、第三方依赖或受限数据派生产物的使用或再分发权利，除非这些文件被明确纳入仓库且其上游许可证允许此类分发。

## 外部数据

### LIDC-IDRI / TCIA

- 来源：The Cancer Imaging Archive 的 LIDC-IDRI collection。
- 引用：Armato III et al., "Data From LIDC-IDRI", DOI `10.7937/K9/TCIA.2015.LO9QL9SX`。
- 项目用途：内部训练、内部验证、ROI 轮廓派生 mask 目标和恶性评分实验。
- 官方要求摘要：遵守 TCIA Data Usage Policies and Restrictions，引用 collection DOI，并保留数据集来源说明。
- 再分发边界：本仓库许可证不覆盖 LIDC-IDRI 原始影像、标注或任何医学数据派生产物；不得通过本项目再分发这些内容。

### LNDb

- 来源：LNDb 官方数据页面及论文 "LNDb: A Lung Nodule Database on Computed Tomography"。
- 引用：Pedrosa et al., arXiv `1911.08434`。
- 项目用途：冻结外部验证。
- 官方要求摘要：LNDb 官方数据条款说明数据采用 CC BY-NC-ND 4.0；需要署名，禁止商业使用，禁止再分发数据集或由其派生的数据。
- 再分发边界：本仓库许可证不覆盖 LNDb 原始数据、标签、prediction cache、ROI 裁剪、报告或任何转换后的 LNDb 派生产物。

## 公开预训练模型

### timm ConvNeXt-Small

- 来源：Hugging Face 上的 `timm/convnext_small.fb_in1k` 模型卡。
- 许可证：模型卡标注为 Apache-2.0。
- 预训练数据：ImageNet-1k。
- 项目用途：作为 ConvNeXt-Small 分类器的初始化权重。
- 再分发边界：本仓库许可证只覆盖项目代码。若单独分发预训练权重或微调权重，应同时保留上游模型署名、许可证说明和必要声明。

## 论文与报告规范

以下来源仅作为方法学或报告规范引用，不作为本仓库的代码资产纳入许可证范围：

- ConvNeXt: Liu et al., "A ConvNet for the 2020s", CVPR 2022.
- U-Net: Ronneberger et al., "U-Net: Convolutional Networks for Biomedical Image Segmentation", MICCAI 2015.
- Grad-CAM: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization", ICCV 2017 / IJCV 2019.
- mixup: Zhang et al., "mixup: Beyond Empirical Risk Minimization", ICLR 2018.
- Platt calibration: Platt, "Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods", 1999.
- 医学 AI 与诊断准确性报告规范：CLAIM、STARD 2015、DECIDE-AI、TRIPOD+AI。

---

# Third-Party Notices (English Text)

This file summarizes third-party data, pretrained weights, papers, and reporting guidelines referenced by this repository. It is not legal advice; users are responsible for checking the upstream terms before using, sharing, or redistributing any external asset.

## Project Code License

The source code, configuration files, tests, and project-authored documentation in this repository are released under the Apache License, Version 2.0. See [LICENSE](LICENSE).

The project license does not grant rights to external medical datasets, user-uploaded data, externally governed datasets, pretrained weights, fine-tuned checkpoints, third-party dependencies, or derived assets from restricted data except where those files are explicitly included in this repository and permitted by their upstream licenses.

## External Data

### LIDC-IDRI / TCIA

- Source: The Cancer Imaging Archive LIDC-IDRI collection.
- Citation: Armato III et al., "Data From LIDC-IDRI", DOI `10.7937/K9/TCIA.2015.LO9QL9SX`.
- Use in this project: internal training, validation, ROI contour-derived mask targets, and malignancy scoring experiments.
- Requirement summary: follow TCIA Data Usage Policies and Restrictions, cite the collection DOI, and preserve the collection attribution.
- Redistribution boundary: raw LIDC-IDRI images, labels, and derived medical data are not licensed by this repository and must not be redistributed through this project.

### LNDb

- Source: LNDb official data site and the paper "LNDb: A Lung Nodule Database on Computed Tomography".
- Citation: Pedrosa et al., arXiv `1911.08434`.
- Use in this project: frozen external validation.
- Requirement summary: LNDb official data terms state that the dataset is made available under CC BY-NC-ND 4.0, requires attribution, forbids commercial use, and forbids redistribution of the dataset or data derived from it.
- Redistribution boundary: raw LNDb data, labels, prediction caches derived from protected data, and transformed LNDb data are not licensed by this repository.

## Pretrained Models

### timm ConvNeXt-Small

- Source: `timm/convnext_small.fb_in1k` model card on Hugging Face.
- License: Apache-2.0 according to the model card.
- Pretraining data: ImageNet-1k.
- Use in this project: initialization of the ConvNeXt-Small classifier before local fine-tuning.
- Redistribution boundary: this repository license covers project code only. If pretrained or fine-tuned weights are distributed separately, keep the upstream model attribution, license notice, and any required notices with those weights.

## Papers And Reporting Guidelines

The following sources are cited as methodological or reporting references and are not incorporated into this repository as licensed code assets:

- ConvNeXt: Liu et al., "A ConvNet for the 2020s", CVPR 2022.
- U-Net: Ronneberger et al., "U-Net: Convolutional Networks for Biomedical Image Segmentation", MICCAI 2015.
- Grad-CAM: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization", ICCV 2017 / IJCV 2019.
- mixup: Zhang et al., "mixup: Beyond Empirical Risk Minimization", ICLR 2018.
- Platt calibration: Platt, "Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods", 1999.
- Medical AI and diagnostic reporting guidance: CLAIM, STARD 2015, DECIDE-AI, and TRIPOD+AI.
