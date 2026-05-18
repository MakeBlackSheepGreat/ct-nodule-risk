from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.engine.candidate_flow import candidate_evidence, classifier_input_from_package
from src.explain.overlay import (
    heatmap_placeholder,
    lesion_marker,
    render_heatmap_overlay,
    render_mask_overlay,
    save_overlay_image,
)
from src.models.classifier import load_classifier
from src.models.registry import checkpoint_status
from src.models.roi_segmenter import load_roi_segmenter
from src.preprocess.dicom_series import prepare_dicom_series_candidates
from src.preprocess.input_validation import validate_input
from src.preprocess.mask_postprocess import postprocess_mask_channel
from src.reports.single_case import write_single_case_report
from src.reports.writers import write_json, write_markdown
from src.utils.config import load_yaml
from src.utils.paths import ensure_dir
from src.utils.schemas import PredictionResult, path_to_case_id
from src.utils.warnings import (
    DISCLAIMER_TEXT,
    STATUS_CLASSIFICATION_UNAVAILABLE,
    STATUS_COMPLETED,
    STATUS_INVALID_INPUT,
    STATUS_QUALITY_BLOCKED,
    warning,
)


class CTNoduleInferenceService:
    def __init__(self, config: dict[str, Any], config_path: str | Path):
        self.config = config
        self.config_path = str(config_path)
        self.runtime = config.get("runtime", {})
        self.threshold = float(self.runtime.get("threshold", 0.5))
        self.model_version = self.runtime.get("model_version", "fixture-baseline-v0")
        self.classifier = load_classifier(config)
        self.segmenter = load_roi_segmenter(config) if bool(self.runtime.get("segmentation_enabled", False)) else None
        self.checkpoint = checkpoint_status(config)
        self.report_dir = config.get("reports", {}).get("output_dir", "artifacts/reports")

    @staticmethod
    def pretrained_model_source() -> dict[str, str]:
        return {
            "backbone": "timm/convnext_small.fb_in1k",
            "pretraining_dataset": "ImageNet-1k",
            "license": "Apache-2.0",
            "usage": "Backbone initialization for local LIDC ROI fine-tuning.",
            "runtime_behavior": "Demo inference loads only local fine-tuned checkpoints.",
        }

    @classmethod
    def from_config(cls, config_path: str | Path) -> CTNoduleInferenceService:
        return cls(load_yaml(config_path), config_path)

    def risk_category(self, probability: float) -> str:
        mapping = self.runtime.get("risk_mapping", {})
        for category, bounds in mapping.items():
            if len(bounds) == 2 and float(bounds[0]) <= probability <= float(bounds[1]):
                return category
        return "high" if probability >= self.threshold else "low"

    def _with_report(self, result: PredictionResult) -> PredictionResult:
        result.report_path = write_single_case_report(result.to_dict(), self.report_dir)
        return result

    def _base_input_channels(self) -> int:
        return int(self.runtime.get("base_input_channels", self.runtime.get("segmenter_input_channels", 5)))

    def _classification_input_channels(self) -> int:
        return int(self.runtime.get("input_channels", self.runtime.get("channels", 5)))

    def _mask_channel_enabled(self) -> bool:
        return (
            bool(self.runtime.get("classification_mask_channel_enabled", False))
            and self.segmenter is not None
            and self._classification_input_channels() > self._base_input_channels()
        )

    @staticmethod
    def _resize_mask(mask: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
        mask_2d = np.asarray(mask, dtype=np.float32)
        if mask_2d.shape == target_shape:
            return mask_2d
        image = Image.fromarray(mask_2d.astype(np.float32))
        resized = image.resize((target_shape[1], target_shape[0]), Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.float32)

    @staticmethod
    def _select_channels(image: np.ndarray, channels: int) -> np.ndarray:
        stack = np.asarray(image, dtype=np.float32)
        if stack.ndim == 4:
            stack = stack[0]
        if stack.ndim == 2:
            stack = stack[None, :, :]
        if stack.ndim != 3:
            raise ValueError(f"ROI image must be 2D or 3D, got shape {stack.shape}")
        if stack.shape[0] < channels:
            stack = np.concatenate([stack, np.repeat(stack[-1:], channels - stack.shape[0], axis=0)], axis=0)
        elif stack.shape[0] > channels:
            start = max(0, (stack.shape[0] - channels) // 2)
            stack = stack[start : start + channels]
        return stack.astype(np.float32)

    def _classification_input_path(
        self,
        roi_path: str | Path,
        *,
        candidate_id: str | None = None,
        output_dir: str | Path | None = None,
    ) -> tuple[Path, dict[str, Any]]:
        path = Path(roi_path)
        if not self._mask_channel_enabled() or path.suffix.lower() != ".npz":
            return path, {
                "classification_input_path": str(path),
                "classification_input_channels": self._classification_input_channels(),
                "classification_mask_channel_enabled": False,
            }
        with np.load(path, allow_pickle=False) as data:
            image = np.asarray(data["image"], dtype=np.float32)
        post_cfg = self.runtime.get("mask_channel_postprocess") or {}
        if image.ndim >= 3 and image.shape[0] >= self._classification_input_channels():
            if not bool(post_cfg.get("enabled", False)):
                return path, {
                    "classification_input_path": str(path),
                    "classification_input_channels": int(image.shape[0]),
                    "classification_mask_channel_enabled": True,
                    "classification_mask_source": "existing_input_channel",
                }
            combined = image[: self._classification_input_channels()].astype(np.float32)
            processed_mask, post_summary = postprocess_mask_channel(combined[-1], post_cfg)
            combined[-1] = processed_mask
            out_root = Path(output_dir) if output_dir else Path("artifacts/runtime_segmask_inputs") / path_to_case_id(path)
            out_dir = ensure_dir(out_root / "classification_inputs")
            stem = candidate_id or path.stem
            out_path = out_dir / f"{stem}_postprocessed_input.npz"
            np.savez_compressed(
                out_path,
                image=combined,
                source_roi_path=str(path),
                mask_channel_postprocess=post_summary,
            )
            return out_path, {
                "classification_input_path": str(out_path),
                "classification_input_channels": int(combined.shape[0]),
                "classification_mask_channel_enabled": True,
                "classification_mask_source": "existing_input_channel_postprocessed",
                "classification_base_roi_path": str(path),
                "mask_channel_postprocess": post_summary,
            }
        base_channels = self._base_input_channels()
        stack = self._select_channels(image, base_channels)
        mask_probability = self.segmenter.predict_mask(path)
        mask_probability = self._resize_mask(mask_probability, stack.shape[-2:])
        threshold = float(self.runtime.get("segmenter_threshold", 0.5))
        post_cfg = {"threshold": threshold} | (self.runtime.get("mask_channel_postprocess") or {})
        if bool(post_cfg.get("enabled", False)):
            processed_mask, post_summary = postprocess_mask_channel(mask_probability, post_cfg)
        else:
            processed_mask = (mask_probability >= threshold).astype(np.float32)
            post_summary = {"enabled": False, "threshold": threshold, "action": "threshold_only"}
        mask_channel = processed_mask.astype(np.float32)[None, :, :]
        combined = np.concatenate([stack, mask_channel], axis=0).astype(np.float32)
        out_root = Path(output_dir) if output_dir else Path("artifacts/runtime_segmask_inputs") / path_to_case_id(path)
        out_dir = ensure_dir(out_root / "classification_inputs")
        stem = candidate_id or path.stem
        out_path = out_dir / f"{stem}_segmask_input.npz"
        np.savez_compressed(
            out_path,
            image=combined,
            mask=mask_channel,
            mask_probability=mask_probability.astype(np.float32),
            source_roi_path=str(path),
            mask_channel_source=str(self.runtime.get("classification_mask_channel_source", "roi_segmenter")),
            mask_channel_postprocess=post_summary,
        )
        return out_path, {
            "classification_input_path": str(out_path),
            "classification_input_channels": int(combined.shape[0]),
            "classification_mask_channel_enabled": True,
            "classification_mask_source": str(self.runtime.get("classification_mask_channel_source", "roi_segmenter")),
            "classification_base_roi_path": str(path),
            "mask_channel_postprocess": post_summary,
        }

    def _visual_evidence(self, input_path: str | Path, validation_input_type: str, metadata: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, object]]]:
        warnings: list[dict[str, object]] = []
        try:
            lesion = (
                candidate_evidence(input_path, metadata)
                if validation_input_type == "candidate_package"
                else lesion_marker(input_path)
            )
            explanation = heatmap_placeholder(input_path)
        except Exception as exc:
            warnings.append(warning("visual_evidence_unavailable", str(exc)))
            lesion = {}
            explanation = {}
        return lesion, explanation, warnings

    def diagnose(self, input_path: str | Path) -> PredictionResult:
        start = time.perf_counter()
        validation = validate_input(input_path)
        preprocess_ms = (time.perf_counter() - start) * 1000
        base = {
            "case_id": path_to_case_id(input_path),
            "input_filename": Path(input_path).name,
            "model_version": self.model_version,
            "threshold": self.threshold,
            "warnings": list(validation.warnings),
            "preprocessing_summary": validation.metadata
            | {"input_type": validation.input_type, "reason": validation.reason or ""},
            "timing_ms": {"preprocessing": round(preprocess_ms, 3)},
            "resource_summary": {"device": "cpu", "fallback": True},
            "disclaimer_shown": True,
        }
        if not validation.accepted:
            status = STATUS_QUALITY_BLOCKED if validation.status == "quality_blocked" else STATUS_INVALID_INPUT
            return self._with_report(PredictionResult(status=status, risk_category="unavailable", **base))
        if not self.checkpoint["available"]:
            base["warnings"].append(warning("checkpoint_missing"))
        try:
            infer_start = time.perf_counter()
            model_input_path = (
                classifier_input_from_package(input_path, validation.metadata)
                if validation.input_type in {"candidate_package", "roi_package"}
                else Path(input_path)
            )
            classification_input_path, classification_input = self._classification_input_path(model_input_path)
            base["preprocessing_summary"].update(classification_input)
            probability = float(self.classifier.predict_proba(classification_input_path, validation.metadata | classification_input))
            infer_ms = (time.perf_counter() - infer_start) * 1000
        except Exception as exc:
            base["warnings"].append(warning("checkpoint_missing", str(exc), True))
            return self._with_report(
                PredictionResult(status=STATUS_CLASSIFICATION_UNAVAILABLE, risk_category="unavailable", **base)
            )
        base["timing_ms"]["inference"] = round(infer_ms, 3)
        base["timing_ms"]["total"] = round((time.perf_counter() - start) * 1000, 3)
        confidence = abs(probability - self.threshold) * 2
        lesion_evidence, explanation_evidence, visual_warnings = self._visual_evidence(
            input_path, validation.input_type, validation.metadata
        )
        base["warnings"].extend(visual_warnings)
        return self._with_report(
            PredictionResult(
                status=STATUS_COMPLETED,
                risk_probability=probability,
                risk_category=self.risk_category(probability),
                confidence=max(0.0, min(1.0, confidence)),
                lesion_evidence=lesion_evidence,
                explanation_evidence=explanation_evidence,
                quantification={"available": False, "reason": "metadata_missing"},
                **base,
            )
        )

    def _write_dicom_series_report(self, report: dict[str, Any]) -> str:
        out_dir = ensure_dir(self.report_dir)
        case_id = report.get("case_id") or "dicom_series"
        json_path = out_dir / f"dicom_series_{case_id}.json"
        write_json(json_path, report)
        write_markdown(
            json_path.with_suffix(".md"),
            "DICOM Series Analysis Report",
            {
                "Series": f"case_id={case_id}\nstatus={report.get('status')}\ncandidate_count={report.get('candidate_count')}",
                "Model": f"model_version={self.model_version}\nclassification_model=2.5D ROI mainline",
                "Warnings": str(report.get("warnings", [])),
                "Disclaimer": DISCLAIMER_TEXT,
            },
        )
        return str(json_path)

    def _candidate_heatmap_preview(self, roi_path: str | Path, candidate_id: str, output_dir: str | Path) -> str | None:
        if not bool(self.runtime.get("gradcam_enabled", True)):
            return None
        if not hasattr(self.classifier, "explain_gradcam") or not hasattr(self.classifier, "center_slice"):
            return None
        try:
            heatmap = self.classifier.explain_gradcam(roi_path, {"input_type": "roi_npz"})
            image = self.classifier.center_slice(roi_path)
            output_path = Path(output_dir) / "preview" / f"{candidate_id}_gradcam.png"
            return save_overlay_image(output_path, render_heatmap_overlay(image, heatmap, alpha=0.42))
        except Exception:
            return None

    def _candidate_segmentation_preview(self, roi_path: str | Path, candidate_id: str, output_dir: str | Path) -> str | None:
        if self.segmenter is None:
            return None
        try:
            with np.load(roi_path, allow_pickle=False) as data:
                image = np.asarray(data["image"], dtype=np.float32)
            if image.ndim == 4:
                image = image[0]
            if image.ndim == 3:
                center_image = image[image.shape[0] // 2]
            elif image.ndim == 2:
                center_image = image
            else:
                return None
            mask_probability = self.segmenter.predict_mask(roi_path)
            threshold = float(self.runtime.get("segmenter_threshold", 0.5))
            output_path = Path(output_dir) / "preview" / f"{candidate_id}_segmenter.png"
            if bool(self.runtime.get("segmenter_probability_heatmap", False)):
                overlay = render_heatmap_overlay(center_image, mask_probability, alpha=0.38)
            else:
                overlay = render_mask_overlay(center_image, mask_probability >= threshold, color=(20, 184, 166), alpha=0.46)
            return save_overlay_image(output_path, overlay)
        except Exception:
            return None

    def diagnose_dicom_series(
        self,
        series_dir: str | Path,
        *,
        max_candidates: int = 3,
        output_dir: str | Path = "artifacts/dicom_runtime",
    ) -> dict[str, Any]:
        start = time.perf_counter()
        warnings = [warning("heuristic_candidate_detection")]
        try:
            prepared = prepare_dicom_series_candidates(
                series_dir,
                output_dir=output_dir,
                max_candidates=max_candidates,
                channels=int(self.runtime.get("candidate_roi_channels", self._base_input_channels())),
            )
        except Exception as exc:
            report = {
                "status": STATUS_QUALITY_BLOCKED,
                "case_id": path_to_case_id(series_dir),
                "input_filename": Path(series_dir).name,
                "model_version": self.model_version,
                "risk_category": "unavailable",
                "candidate_count": 0,
                "series_summary": {"input_type": "dicom_series", "reason": str(exc)},
                "candidate_results": [],
                "warnings": [warning("no_dicom_files", str(exc), True)],
                "timing_ms": {"total": round((time.perf_counter() - start) * 1000, 3)},
                "resource_summary": {"device": getattr(self.classifier, "device", "cpu"), "fallback": True},
                "confidence_definition": "Probability-to-threshold margin for ranking and review; not a clinical confidence interval.",
                "pretrained_model_source": self.pretrained_model_source(),
                "disclaimer": DISCLAIMER_TEXT,
            }
            report["report_path"] = self._write_dicom_series_report(report)
            return report

        if prepared.get("fallback_used"):
            warnings.append(warning("dicom_candidate_fallback"))
        candidate_results: list[dict[str, Any]] = []
        probabilities: list[float] = []
        for candidate in prepared.get("candidates", []):
            roi_path = candidate["roi_path"]
            infer_start = time.perf_counter()
            classification_input_path, classification_input = self._classification_input_path(
                roi_path,
                candidate_id=str(candidate["candidate_id"]),
                output_dir=str(prepared.get("output_dir") or output_dir),
            )
            probability = float(
                self.classifier.predict_proba(
                    classification_input_path,
                    {"input_type": "roi_npz", **candidate, **classification_input},
                )
            )
            infer_ms = (time.perf_counter() - infer_start) * 1000
            heatmap_preview_path = self._candidate_heatmap_preview(
                classification_input_path,
                str(candidate["candidate_id"]),
                str(prepared.get("output_dir") or output_dir),
            )
            segmentation_preview_path = self._candidate_segmentation_preview(
                roi_path,
                str(candidate["candidate_id"]),
                str(prepared.get("output_dir") or output_dir),
            )
            probabilities.append(probability)
            risk_category = self.risk_category(probability)
            candidate_results.append(
                {
                    "candidate_id": candidate["candidate_id"],
                    "candidate_label": candidate.get("candidate_label"),
                    "status": STATUS_COMPLETED,
                    "risk_probability": probability,
                    "risk_category": risk_category,
                    "confidence": max(0.0, min(1.0, abs(probability - self.threshold) * 2)),
                    "threshold": self.threshold,
                    "center_zyx": candidate.get("center_zyx"),
                    "center_xyz": candidate.get("center_xyz"),
                    "bbox_zyx": candidate.get("bbox_zyx"),
                    "center_slice_file": candidate.get("center_slice_file"),
                    "candidate_slice_files": candidate.get("candidate_slice_files", []),
                    "neighbor_slice_files": candidate.get("neighbor_slice_files", []),
                    "candidate_confidence": candidate.get("confidence"),
                    "voxel_count": candidate.get("voxel_count"),
                    "roi_path": roi_path,
                    **classification_input,
                    "preview_path": candidate.get("preview_path"),
                    "mask_preview_path": candidate.get("mask_preview_path"),
                    "segmentation_preview_path": segmentation_preview_path,
                    "heatmap_preview_path": heatmap_preview_path,
                    "mask_path": candidate.get("mask_path"),
                    "lesion_evidence": {
                        "type": "dicom_series_candidate",
                        "source": candidate.get("preview_path"),
                        "mask_source": candidate.get("mask_preview_path"),
                        "segmentation_source": segmentation_preview_path,
                        "candidate": candidate,
                        "note": "Lung-aware heuristic candidate localization; review required.",
                    },
                    "explanation_evidence": {
                        "type": "gradcam_heatmap" if heatmap_preview_path else "candidate_bbox_overlay",
                        "source": heatmap_preview_path or candidate.get("preview_path"),
                        "note": (
                            "Grad-CAM heatmap from the current ROI classifier."
                            if heatmap_preview_path
                            else "Grad-CAM unavailable; preview marks the analyzed candidate crop center and bounding box."
                        ),
                    },
                    "timing_ms": {"inference": round(infer_ms, 3)},
                }
            )
        primary_probability = max(probabilities) if probabilities else None
        primary_index = int(np.argmax(probabilities)) if probabilities else None
        primary_result = candidate_results[primary_index] if primary_index is not None else {}
        report = {
            "status": STATUS_COMPLETED if candidate_results else STATUS_QUALITY_BLOCKED,
            "case_id": path_to_case_id(series_dir),
            "input_filename": Path(series_dir).name,
            "model_version": self.model_version,
            "risk_probability": primary_probability,
            "risk_category": self.risk_category(primary_probability) if primary_probability is not None else "unavailable",
            "confidence": max(0.0, min(1.0, abs(primary_probability - self.threshold) * 2)) if primary_probability is not None else None,
            "threshold": self.threshold,
            "candidate_count": len(candidate_results),
            "primary_candidate_id": primary_result.get("candidate_id"),
            "primary_preview_path": prepared.get("primary_preview_path"),
            "lesion_evidence": primary_result.get("lesion_evidence", {}),
            "explanation_evidence": primary_result.get("explanation_evidence", {}),
            "quantification": {
                "available": True,
                "candidate_count": len(candidate_results),
                "series_shape_zyx": prepared.get("shape_zyx"),
                "spacing": prepared.get("spacing"),
                "method": "heuristic_candidate_count_and_bbox",
                "candidate_mask_type": prepared.get("candidate_mask_type"),
            },
            "series_summary": {
                key: prepared.get(key)
                for key in [
                    "input_type",
                    "series_dir",
                    "slice_count",
                    "shape_zyx",
                    "spacing",
                    "window_center",
                    "window_width",
                    "candidate_method",
                    "candidate_mask_type",
                    "fallback_used",
                    "output_dir",
                ]
            },
            "candidate_results": candidate_results,
            "warnings": warnings,
            "timing_ms": {"total": round((time.perf_counter() - start) * 1000, 3)},
            "resource_summary": {"device": getattr(self.classifier, "device", "cpu"), "fallback": not self.checkpoint["available"]},
            "confidence_definition": "Probability-to-threshold margin for ranking and review; not a clinical confidence interval.",
            "pretrained_model_source": self.pretrained_model_source(),
            "disclaimer": DISCLAIMER_TEXT,
        }
        report["report_path"] = self._write_dicom_series_report(report)
        return report


def disclaimer_text() -> str:
    return DISCLAIMER_TEXT
