# ADR 0001: Shared Inference Core

## Status

Accepted.

## Context

The project has two primary surfaces: the local demo and the batch benchmark. Both must produce the same report-critical fields for the same input.

## Decision

`CTNoduleInferenceService` is the only runtime authority for model version, threshold, risk mapping, warnings, lesion evidence, quantification, and report output. UI and CLI entry points remain thin wrappers.

## Consequences

- Demo code must not implement separate threshold or warning logic.
- Benchmark code must call `src.engine.benchmark`, which calls the shared service.
- Promotion requires evidence from the shared runtime config, currently `configs/inference/demo.yml`.
