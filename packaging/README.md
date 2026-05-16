# Packaging Notes

Packaging is intentionally placeholder-only at this stage.

Excluded from release packages:

- `LIDC-IDRI/`
- `LDNb/`
- `artifacts/checkpoints/`
- `artifacts/reports/` generated run outputs unless explicitly selected
- `data/processed/`
- `data/interim/annotations/`
- `data/interim/splits/`
- `configs/paths.local.yml`
- `.agents/`, `.specify/`, `specs/`, and `AGENTS.md`

Release packaging must be driven by `scripts/make_release_manifest.py` after strict validation passes.
