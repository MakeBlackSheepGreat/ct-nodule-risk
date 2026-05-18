# 数据与模型治理（中文正文）

本项目开源的是代码，而不是医学数据集、受外部条款约束的数据、用户上传数据或基于受限数据训练得到的模型权重分发渠道。由于项目涉及 CT 医学影像数据和医学 AI 实验证据，仓库治理规则必须比普通软件项目更严格。

## 适用范围

Apache-2.0 项目许可证适用于源代码、配置文件、测试和项目自写文档。它不适用于：

- LIDC-IDRI DICOM 影像、XML 标注、mask、ROI 裁剪或派生数组。
- LNDb 影像、标签、prediction cache、ROI 裁剪、报告或转换后的数据。
- 用户上传的医学数据。
- 上游许可证未允许再分发的公开预训练权重。
- 使用受限或受保护数据训练得到的微调 checkpoint。
- 任何包含医学影像派生内容的 release bundle。

## LIDC-IDRI

LIDC-IDRI 来源于 The Cancer Imaging Archive。任何使用都必须遵守 TCIA Data Usage Policies and Restrictions，并引用 TCIA collection DOI：`10.7937/K9/TCIA.2015.LO9QL9SX`。

仓库规则：

- 不提交 LIDC-IDRI 原始文件。
- 不提交 LIDC 派生的 ROI 数组、mask、预览图、prediction cache 或逐病例输出，除非它们是合成 fixture 或已明确完成发布审查。
- LIDC 数据路径只保存在本地配置文件中。
- 所有正式实验必须保持 patient-level split discipline。

## LNDb

LNDb 通过官方数据页面和论文 "LNDb: A Lung Nodule Database on Computed Tomography" 引用。官方数据条款说明该数据采用 CC BY-NC-ND 4.0；需要署名，禁止商业使用，禁止再分发数据集或由其派生的数据。

仓库规则：

- 不提交 LNDb 原始文件。
- 不提交 LNDb 派生的 ROI 数组、prediction cache、截图、报告、标签或转换后的数据。
- 在本项目中只把 LNDb 作为冻结外部验证集。
- 不使用 LNDb 拟合阈值、校准参数、stacking 权重或模型选择规则。

## 预训练权重与微调权重

当前 runtime 分类器使用 `timm/convnext_small.fb_in1k` 作为 ImageNet-1k 预训练初始化。模型卡标注许可证为 Apache-2.0。但这并不意味着微调后的医学 checkpoint 可以默认发布，因为 checkpoint 可能编码受限训练数据的信息。

仓库规则：

- 默认不提交模型权重。
- 如果需要发布 checkpoint，必须经过单独 release review，记录训练数据、上游许可证、引用要求、用途边界和非临床免责声明。
- checkpoint 路径保持可配置并默认指向本地文件。

## 发布前检查

发布或 push release 分支前，至少检查：

```powershell
git status --short
git ls-files | rg "\.(dcm|dicom|nii|nii\.gz|mhd|raw|nrrd|pt|pth|ckpt|onnx|safetensors|npz|npy)$"
git ls-files | rg "(LIDC-IDRI|LNDb)"
python check_env.py --strict
python -m pytest tests\smoke\test_repository_hygiene.py tests\unit\test_privacy_redaction.py -q
```

任何受保护数据或权重命中项都必须在发布前复核。

---

# Data And Model Governance (English Text)

This project is open-sourced as code, not as a redistribution channel for medical datasets, externally governed datasets, user uploads, or model weights derived from restricted data. The repository policy is intentionally stricter than a normal software-only project because the system references CT imaging datasets and medical AI evidence.

## Scope

The Apache-2.0 project license applies to source code, configuration files, tests, and project-authored documentation. It does not apply to:

- LIDC-IDRI DICOM images, XML annotations, masks, ROI crops, or derived arrays.
- LNDb images, labels, prediction caches, ROI crops, reports, or transformed data.
- User-uploaded medical data.
- Public pretrained weights unless their upstream license permits separate redistribution.
- Fine-tuned checkpoints trained on protected or restricted datasets.
- Any release bundle containing medical-image-derived content.

## LIDC-IDRI

LIDC-IDRI is sourced from The Cancer Imaging Archive. Any use must follow TCIA Data Usage Policies and Restrictions and cite the TCIA collection DOI: `10.7937/K9/TCIA.2015.LO9QL9SX`.

Repository rule:

- Do not commit raw LIDC-IDRI files.
- Do not commit LIDC-derived ROI arrays, masks, previews, prediction caches, or per-case outputs unless they are synthetic fixtures or explicitly cleared.
- Keep LIDC data paths in local-only configuration files.
- Preserve patient-level split discipline in every formal experiment.

## LNDb

LNDb is referenced through its official data site and the paper "LNDb: A Lung Nodule Database on Computed Tomography". The official data terms describe the data as available under CC BY-NC-ND 4.0, which requires attribution, forbids commercial use, and forbids redistribution of the dataset or data derived from it.

Repository rule:

- Do not commit raw LNDb files.
- Do not commit LNDb-derived ROI arrays, prediction caches, screenshots, reports, labels, or transformed data.
- Use LNDb only as frozen external validation in this project.
- Do not use LNDb to fit thresholds, calibration, stacking weights, or model selection rules.

## Pretrained And Fine-Tuned Weights

The runtime classifier uses `timm/convnext_small.fb_in1k` as an ImageNet-1k pretrained initialization. The model card identifies the license as Apache-2.0. This does not automatically make fine-tuned medical checkpoints safe to publish, because checkpoints may encode information from restricted training data.

Repository rule:

- Do not commit model weights by default.
- If a checkpoint is released, it must go through a separate release review that records the training data, upstream licenses, citation requirements, intended use, and non-clinical disclaimer.
- Keep checkpoint paths configurable and local.

## Release Checklist

Before publishing or pushing a release branch, check:

```powershell
git status --short
git ls-files | rg "\.(dcm|dicom|nii|nii\.gz|mhd|raw|nrrd|pt|pth|ckpt|onnx|safetensors|npz|npy)$"
git ls-files | rg "(LIDC-IDRI|LNDb)"
python check_env.py --strict
python -m pytest tests\smoke\test_repository_hygiene.py tests\unit\test_privacy_redaction.py -q
```

Any hit for protected data or weights must be reviewed before publication.
