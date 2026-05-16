# AUC Optimization Research Notes

This note records literature-backed optimization routes used for the current
2.5D pulmonary nodule AUC screen.

## Decisions

- **ConvNeXt family as the main 2.5D backbone pool**: ConvNeXt modernizes pure
  convolutional networks with transformer-era training choices while keeping a
  practical local GPU footprint. Current fold0 evidence supports this route:
  ConvNeXt-Small and ConvNeXt-Tiny variants lead the 2.5D screen.
- **ConvNeXt V2 remains experimental**: FCMAE-pretrained ConvNeXt V2 variants
  are relevant, but direct fine-tuning on this ROI dataset often collapsed to
  one class at threshold 0.5. Further work should lower LR, use warmup or
  partial freezing, and select checkpoints by validation AUC.
- **TTA and soft-vote ensembling are first-line low-cost optimizers**:
  horizontal/vertical flip TTA and averaging top ConvNeXt checkpoints improves
  ranking quality without new training. This changes AUC, unlike threshold
  tuning, which only changes operating point metrics.
- **Training-side next steps**: mixup/cutmix, label smoothing, focal loss,
  cosine schedule with warmup, EMA/SWA, and balanced sampling are candidates for
  improving generalization. These should be tested as isolated ablations rather
  than mixed into one opaque run.

## Current Fold0 Result

The best current AUC optimizer is:

```text
Top-2 mean ensemble with TTA:
ConvNeXt-Small FB + ConvNeXt-Tiny FB
AUC = 0.8355
```

This improves over the previous best single model:

```text
ConvNeXt-Small FB single model
AUC = 0.8183 without TTA in the original screen
AUC = 0.8227 with identity/hflip/vflip TTA
```

## Boundary

These are internal LIDC fold0 validation results only. They are useful for model
selection, but they are not frozen LDNb external performance and not clinical
evidence.

## References Used

- ConvNeXt: modern convolutional backbone and training recipe.
- ConvNeXt V2: FCMAE pretraining and scaled ConvNeXt variants.
- Mixup and CutMix: sample mixing regularization for classification.
- Focal loss: reweighting hard examples and class imbalance.
- Test-time augmentation and soft-vote ensembles: inference-time variance
  reduction commonly used in medical image classification benchmarks.
