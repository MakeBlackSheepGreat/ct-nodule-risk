from __future__ import annotations

from dataclasses import dataclass

DISCLAIMER_TEXT = (
    "Research prototype only. This result is not a clinical diagnosis and must not "
    "replace physician review."
)

STATUS_COMPLETED = "completed"
STATUS_INVALID_INPUT = "invalid_input"
STATUS_QUALITY_BLOCKED = "quality_blocked"
STATUS_CLASSIFICATION_UNAVAILABLE = "classification_unavailable"
STATUS_FAILED = "failed"

TERMINAL_STATUSES = {
    STATUS_COMPLETED,
    STATUS_INVALID_INPUT,
    STATUS_QUALITY_BLOCKED,
    STATUS_CLASSIFICATION_UNAVAILABLE,
    STATUS_FAILED,
}


@dataclass(frozen=True)
class WarningMessage:
    code: str
    message: str
    blocking: bool = False

    def to_dict(self) -> dict[str, object]:
        return {"code": self.code, "message": self.message, "blocking": self.blocking}


WARNING_CATALOG: dict[str, WarningMessage] = {
    "metadata_missing": WarningMessage(
        "metadata_missing",
        "缺少 CT 层厚、像素间距或窗宽窗位等元数据，直径和体积等定量结论已关闭。",
    ),
    "unsupported_format": WarningMessage(
        "unsupported_format", "当前输入格式不受支持。", blocking=True
    ),
    "not_roi_input": WarningMessage(
        "not_roi_input",
        "完整 CT 需要先完成候选定位或 ROI 裁剪，不能直接作为单个结节输入做风险分级。",
        blocking=True,
    ),
    "quality_blocked": WarningMessage(
        "quality_blocked", "输入质量不足，已阻断无条件风险输出。", True
    ),
    "checkpoint_missing": WarningMessage(
        "checkpoint_missing", "模型权重缺失，当前结果只能使用配置中的回退策略。"
    ),
    "visual_evidence_unavailable": WarningMessage(
        "visual_evidence_unavailable",
        "可解释性叠加图或热力图未能生成，风险概率输出本身不受影响。",
    ),
    "heuristic_candidate_detection": WarningMessage(
        "heuristic_candidate_detection",
        "DICOM 序列候选定位使用肺野内启发式筛选规则，候选位置需要结合原始影像复核。",
    ),
    "dicom_candidate_fallback": WarningMessage(
        "dicom_candidate_fallback",
        "未找到高置信连通域候选，系统已使用中心裁剪作为回退候选进行分析。",
    ),
    "no_dicom_files": WarningMessage(
        "no_dicom_files",
        "没有读取到可用于序列分析的 DICOM 切片。",
        blocking=True,
    ),
}


def warning(code: str, message: str | None = None, blocking: bool | None = None) -> dict[str, object]:
    known = code in WARNING_CATALOG
    base = WARNING_CATALOG.get(code, WarningMessage(code, message or code, bool(blocking)))
    return WarningMessage(
        code=base.code,
        message=base.message if known else (message or base.message),
        blocking=base.blocking if blocking is None else blocking,
    ).to_dict()
