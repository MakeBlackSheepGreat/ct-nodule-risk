# Resource Usage Notes

The local target is Conda Python 3.11 in `PN-RISK`.

Current verified runtime is CPU fallback:

- `torch 2.11.0+cpu`
- `torchvision 0.26.0+cpu`
- CUDA unavailable in the current environment snapshot

Training configs remain conservative for an 8GB-class GPU: 2.5D ROI, image size 224, small batch size, and AMP when CUDA is available. Formal performance claims require a trained checkpoint and a formal labeled benchmark.
