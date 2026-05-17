# 2.5D 六通道 ROI 分类架构图

本文档说明当前主线 demo 中“5 张相邻 CT 切片 + 1 张 ROI mask”的 2.5D 六通道输入是如何实现的。核心思想是：相邻 CT 切片提供中心层的上下文，第 6 通道的 ROI mask 提供候选区域结构先验，使分类器在保留周围肺组织和边缘纹理信息的同时，把特征学习更稳定地集中到结节候选区域。

## 1. 总体架构

```mermaid
flowchart TB
    A[DICOM 序列或已处理 ROI] --> B[CT 读取与 HU / 肺窗归一化]
    B --> C[候选定位<br/>中心点 z,y,x + bbox]
    C --> D[2.5D ROI 裁剪<br/>z-2,z-1,z,z+1,z+2]
    D --> E[5 通道 CT ROI<br/>X_ct: 5 x H x W]
    E --> F[ROI U-Net 分割器<br/>输入 5 张相邻切片]
    F --> G[二值 ROI mask<br/>M: 1 x H x W]
    E --> H[通道拼接]
    G --> H
    H --> I[六通道分类输入<br/>X_6: 6 x H x W]
    I --> J[ConvNeXt-Small 分类器]
    J --> K[恶性概率 p]
    K --> L[Platt 校准 + 阈值 0.300]
    L --> M[候选级风险等级<br/>low / medium / high]
    I --> N[Grad-CAM 热力图]
    G --> O[ROI mask 可视化]
    M --> P[前端候选证据与状态]
    N --> P
    O --> P
```

## 2. 六通道输入张量构造

```mermaid
flowchart TB
    subgraph S[候选层附近的 2.5D CT 层]
        S1[Channel 1<br/>z-2 CT slice]
        S2[Channel 2<br/>z-1 CT slice]
        S3[Channel 3<br/>z center CT slice]
        S4[Channel 4<br/>z+1 CT slice]
        S5[Channel 5<br/>z+2 CT slice]
    end

    subgraph U[结构先验分支]
        U1[5 通道 CT ROI]
        U2[ROI U-Net]
        U3[Sigmoid 概率图]
        U4[阈值 0.5 二值化]
        U5[Channel 6<br/>ROI mask]
        U1 --> U2 --> U3 --> U4 --> U5
    end

    S --> C[Concat on channel dimension]
    U5 --> C
    C --> X[六通道输入 X_6<br/>shape = 6 x H x W]
    X --> B[ConvNeXt-Small<br/>in_chans = 6]
    B --> Y[候选恶性概率]
```

这里的 5 张 CT 切片不是把完整 CT 当作 3D 体数据输入，而是围绕候选中心层抽取固定数量的相邻层，把它们当作 2D 网络的多个输入通道。这样计算量接近 2D 模型，同时又能引入有限的层间上下文。

## 3. 推理时序逻辑

```mermaid
sequenceDiagram
    participant UI as 前端上传界面
    participant API as FastAPI /api/analyze/dicom
    participant Prep as prepare_dicom_series_candidates
    participant Inf as CTNoduleInferenceService
    participant Seg as ROI U-Net Segmenter
    participant Cls as ConvNeXt-Small Classifier
    participant Rpt as Report / Visual Evidence

    UI->>API: 上传 DICOM 文件或文件夹
    API->>Inf: diagnose_dicom_series(series_dir)
    Inf->>Prep: 读取 DICOM, 排序, HU 转换, 候选定位
    Prep-->>Inf: candidate ROI NPZ, preview, center_zyx, bbox
    Inf->>Inf: 读取 5 通道 CT ROI
    Inf->>Seg: predict_mask(5 通道 CT ROI)
    Seg-->>Inf: mask_probability
    Inf->>Inf: mask_probability >= 0.5 得到第 6 通道
    Inf->>Inf: concat([5 CT channels, 1 mask channel])
    Inf->>Cls: predict_proba(六通道 NPZ)
    Cls-->>Inf: 恶性概率
    Inf->>Cls: Grad-CAM 可解释热力图
    Inf->>Rpt: 写入候选结果、mask 图、热力图、报告 JSON
    Rpt-->>UI: candidate_results + candidate_visuals
```

## 4. 逻辑公式

设候选中心层为 `z`，ROI 裁剪大小为 `H x W`：

```text
X_ct = stack(I[z-2], I[z-1], I[z], I[z+1], I[z+2])
X_ct in R^(5 x H x W)

P_mask = sigmoid(U-Net_2.5D(X_ct))
M = 1(P_mask >= 0.5)
M in R^(1 x H x W)

X_6 = concat_channel(X_ct, M)
X_6 in R^(6 x H x W)

p = ConvNeXt-Small(X_6)
p_cal = PlattCalibration(p)

risk =
  low    if 0.00 <= p_cal < 0.33
  medium if 0.33 <= p_cal < 0.66
  high   if 0.66 <= p_cal <= 1.00
```

当前 demo 的 operating point 使用 `threshold = 0.300`，置信度显示为预测概率相对阈值的距离，不是临床置信区间。

## 5. 项目实现对应关系

| 模块                | 当前实现                                                                    |
| ------------------- | --------------------------------------------------------------------------- |
| 主线配置            | `configs/inference/demo.yml`                                              |
| 主线模型版本        | `roi-2p5d-convnext-small-segmask-mainline-mixup-blend`                    |
| 分类器输入          | `input_channels: 6`                                                       |
| CT 基础通道         | `base_input_channels: 5`                                                  |
| DICOM 候选 ROI 通道 | `candidate_roi_channels: 5`                                               |
| 第 6 通道来源       | `classification_mask_channel_source: roi_2p5d_unet_segmenter_binary_mask` |
| mask 阈值           | `segmenter_threshold: 0.5`                                                |
| 分割器              | 2.5D ROI U-Net，输入 5 通道 CT ROI，输出中心层 mask                         |
| 分类器              | `timm/convnext_small.fb_in1k` 初始化的 ConvNeXt-Small，`in_chans=6`     |
| 运行时拼接函数      | `CTNoduleInferenceService._classification_input_path(...)`                |
| DICOM ROI 裁剪      | `prepare_dicom_series_candidates(...)` + `crop_stack_around_roi(...)`   |
| 可解释输出          | ROI mask overlay + Grad-CAM heatmap + candidate preview                     |

## 6. 为什么第 6 通道有意义

```mermaid
flowchart LR
    A[只看 5 通道灰度 CT] --> A1[模型需要同时学习<br/>哪里是候选区域 + 候选区域是否恶性]
    B[5 通道 CT + 第 6 通道 ROI mask] --> B1[候选区域位置被显式提示]
    B1 --> B2[分类器更容易关注<br/>结节内部密度、边界、周围纹理]
    B2 --> B3[减少背景肺组织、血管、噪声<br/>对分类特征学习的干扰]
```

这不是把分割结果当作最终诊断，而是把 ROI mask 作为分类模型的结构先验。CT 灰度通道仍然保留了结节周围肺组织、边缘毛刺、密度过渡等信息；mask 通道只是在空间上提示“候选区域在哪里”。因此六通道设计比单纯裁剪灰度 ROI 更接近“候选定位 + 局部上下文 + 风险分类”的联合证据链。

## 7. 需要避免的表述

- 不应表述为完整的 3D CT 分类模型；当前主线是 2.5D ROI 分类。
- 不应表述为临床级自动结节检测系统；DICOM 候选定位仍是启发式候选生成，需要复核。
- 不应表述为正式临床分割结论；ROI mask 是分类辅助先验和可解释证据。
- 不应给出患者级单一诊断结论；一个 CT 序列可能存在多个候选，demo 应以候选级概率和证据为主。
