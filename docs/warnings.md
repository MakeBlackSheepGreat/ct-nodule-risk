# Warning And Status Glossary

## Status Codes

- `completed`: Accepted input produced a prototype risk result.
- `invalid_input`: Unsupported or unreadable upload.
- `quality_blocked`: Input is recognized but cannot receive direct risk grading.
- `classification_unavailable`: Runtime accepted input, but classifier execution failed.
- `failed`: Unexpected execution failure.

## Warning Codes

- `metadata_missing`: CT spacing/window metadata is unavailable, so quantification is limited.
- `unsupported_format`: Input format is not accepted.
- `not_roi_input`: Full CT requires validated candidate localization first.
- `quality_blocked`: Quality gate blocked unqualified risk output.
- `checkpoint_missing`: Runtime is using fallback behavior because trained weights are unavailable.
- `visual_evidence_unavailable`: Optional visual evidence generation failed without changing the risk result.
