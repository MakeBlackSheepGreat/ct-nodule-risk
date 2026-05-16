# ConvNeXt / ConvNeXt V2 Backbone Screen

This note records the basis for adding a dedicated ConvNeXt-family pretrained
fold-0 screen.

## Sources

- ConvNeXt, `A ConvNet for the 2020s`: https://arxiv.org/abs/2201.03545
- ConvNeXt official implementation: https://github.com/facebookresearch/ConvNeXt
- ConvNeXt V2, `Co-designing and Scaling ConvNets with Masked Autoencoders`:
  https://arxiv.org/abs/2301.00808
- ConvNeXt V2 official implementation: https://github.com/facebookresearch/ConvNeXt-V2
- timm ConvNeXt V2 model card example:
  https://huggingface.co/timm/convnextv2_nano.fcmae_ft_in1k

## Local Decision

ConvNeXt remains a strong 2.5D ROI candidate because it is a pure convolutional
backbone with modern large-kernel blocks, stable ImageNet pretrained weights,
and practical memory use on the local 8GB GPU.

ConvNeXt V2 is worth screening because it adds the FCMAE pretraining route and
Global Response Normalization. For this project, the first pass uses existing
timm pretrained checkpoints and fine-tunes only on LIDC fold 0. We are not yet
doing architecture-specific tuning, threshold sweep, early stopping, or LDNb
external testing.

## Experiment Boundary

The experiment config is:

```text
configs/experiments/convnext_family_fold0.yml
```

The runner is:

```text
python scripts/train_convnext_family_fold0.py --config configs/experiments/convnext_family_fold0.yml
```

Outputs are local generated artifacts under:

```text
artifacts/reports/convnext_family_fold0/
artifacts/reports/convnext_family_fold0_comparison.json
artifacts/reports/convnext_family_fold0_comparison.md
artifacts/reports/convnext_family_fold0_comparison.csv
```

All metrics from this screen are internal LIDC patient-level fold-0 validation
only. They must not be treated as frozen LDNb external performance.
