from __future__ import annotations

from html import escape
from typing import Any

STATUS_LABELS = {
    "completed": "分析完成",
    "invalid_input": "输入无效",
    "quality_blocked": "质量阻断",
    "classification_unavailable": "模型不可用",
    "failed": "运行失败",
}

WARNING_LABELS = {
    "metadata_missing": "缺少 CT spacing/window 元数据，直径和体积等定量结论已关闭。",
    "unsupported_format": "当前输入格式不受支持。",
    "not_roi_input": "完整 CT 需要先经过候选定位或 ROI 裁剪，不能直接做风险分级。",
    "quality_blocked": "输入质量不足，已阻断无条件风险输出。",
    "checkpoint_missing": "模型权重缺失，当前结果可能来自配置的 fallback 行为。",
    "visual_evidence_unavailable": "病灶证据图或热力图无法生成，风险输出本身不受影响。",
    "heuristic_candidate_detection": "DICOM 候选定位为肺野内启发式算法，结果必须人工复核。",
    "dicom_candidate_fallback": "未找到高置信候选，系统已使用中心裁剪作为回退候选。",
    "no_dicom_files": "没有读取到可用于 3D 分析的 DICOM 切片。",
    "no_file": "请先选择 DICOM 文件或文件夹。",
}


def warning_summary(result: dict[str, Any]) -> list[str]:
    return [
        f"{warning.get('code')}: {warning.get('message')}"
        for warning in result.get("warnings", [])
        if isinstance(warning, dict)
    ]


def status_markdown(result: dict[str, Any] | None = None) -> str:
    if not result:
        return '<div class="status-chip idle">等待 DICOM 输入</div>'
    status = str(result.get("status") or "unknown")
    elapsed = result.get("timing_ms", {}).get("total")
    device = result.get("resource_summary", {}).get("device", "unknown")
    elapsed_text = "暂无" if elapsed is None else f"{float(elapsed):.1f} ms"
    return f"""
<div class="status-chip {'ok' if status == 'completed' else 'warn'}">
  {escape(STATUS_LABELS.get(status, status))} · {escape(str(device))} · {elapsed_text}
</div>
"""


def warnings_markdown(result: dict[str, Any] | None = None) -> str:
    if not result:
        return '<div class="warning-strip">提示：上传 DICOM 后显示读取、候选定位与模型推理提示。</div>'
    warnings = result.get("warnings", [])
    if not warnings:
        return '<div class="warning-strip">暂无异常提示；候选定位和模型证据仍需人工复核。</div>'
    items = []
    for warning in warnings:
        if not isinstance(warning, dict):
            continue
        code = str(warning.get("code") or "warning")
        message = WARNING_LABELS.get(code, str(warning.get("message") or code))
        items.append(f"<span>{escape(message)}</span>")
    return f'<div class="warning-strip">{"".join(items)}</div>'
