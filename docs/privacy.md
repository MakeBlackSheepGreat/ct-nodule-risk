# Privacy And De-identification Policy

- Raw DICOM identifiers must not be written to committed reports.
- `PatientName`, raw `PatientID`, accession numbers, study UIDs, series UIDs, institution names, and physician names are PHI-like fields and are redacted by report writers.
- Local absolute paths are redacted or serialized as repo-relative paths.
- User uploads are transient inference input unless a separate research-governance workflow registers them.
- Raw datasets, generated model weights, and release artifacts remain ignored by Git.
