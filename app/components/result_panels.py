from __future__ import annotations

from html import escape
from typing import Any

RISK_LABELS = {
    "low": "低风险",
    "medium": "中风险",
    "high": "高风险",
    "unavailable": "不可判读",
}

STATUS_LABELS = {
    "completed": "分析完成",
    "invalid_input": "输入无效",
    "quality_blocked": "质量阻断",
    "classification_unavailable": "模型不可用",
    "failed": "运行失败",
}


def _pct(value: float | None) -> str:
    return "暂无" if value is None else f"{value * 100:.1f}%"


def _risk_class(risk_category: str) -> str:
    if risk_category == "high":
        return "danger"
    if risk_category == "medium":
        return "caution"
    if risk_category == "low":
        return "safe"
    return "muted"


def _risk_note(risk_category: str) -> str:
    if risk_category == "high":
        return "恶性可能性较高"
    if risk_category == "medium":
        return "需结合影像复核"
    if risk_category == "low":
        return "恶性可能性较低"
    return "等待有效输入"


def result_summary(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": result.get("status"),
        "risk_probability": result.get("risk_probability"),
        "risk_category": result.get("risk_category"),
        "confidence": result.get("confidence"),
        "threshold": result.get("threshold"),
        "model_version": result.get("model_version"),
        "candidate_count": result.get("candidate_count"),
        "primary_candidate_id": result.get("primary_candidate_id"),
        "report_path": result.get("report_path"),
    }


def diagnosis_markdown(result: dict[str, Any] | None = None) -> str:
    if not result:
        probability = None
        status = "等待输入"
        model_version = "v1.0.0"
        risk_category = "unavailable"
        confidence = None
        elapsed = None
    else:
        probability = float(result["risk_probability"]) if result.get("risk_probability") is not None else None
        status = STATUS_LABELS.get(str(result.get("status") or ""), str(result.get("status") or "等待输入"))
        model_version = str(result.get("model_version") or "v1.0.0")
        risk_category = str(result.get("risk_category") or "unavailable")
        confidence = float(result["confidence"]) if result.get("confidence") is not None else None
        elapsed = (result.get("timing_ms") or {}).get("total")

    benign_probability = None if probability is None else 1.0 - probability
    malignant_value = 0.0 if probability is None else max(0.0, min(100.0, probability * 100.0))
    benign_value = 0.0 if benign_probability is None else max(0.0, min(100.0, benign_probability * 100.0))
    risk_label = RISK_LABELS.get(risk_category, risk_category)
    risk_class = _risk_class(risk_category)
    risk_note = _risk_note(risk_category)
    confidence_text = "--" if confidence is None else f"{confidence:.2f}"
    elapsed_text = "--" if elapsed is None else f"{float(elapsed) / 1000:.2f} s"
    series = (result or {}).get("series_summary") or {}
    shape = series.get("shape_zyx") or []
    input_size = "暂无" if not shape else " × ".join(str(value) for value in shape) + " (DICOM)"

    if probability is None:
        probability_text = "暂无"
        benign_text = "暂无"
    else:
        probability_text = _pct(probability)
        benign_text = _pct(benign_probability)

    return f"""
<div class="analysis-card">
  <div class="replica-card-title"><span>2</span><b>候选级风险与证据汇总</b><i aria-hidden="true">复核</i></div>
  <div class="risk-row">
    <div class="risk-circle-card">
      <h3>候选恶性概率</h3>
      <div class="big-ring danger" style="--value:{malignant_value:.1f};"><strong>{probability_text}</strong></div>
    </div>
    <div class="risk-circle-card">
      <h3>候选良性概率</h3>
      <div class="big-ring safe" style="--value:{benign_value:.1f};"><strong>{benign_text}</strong></div>
    </div>
    <div class="risk-grade-card {risk_class}">
      <h3>候选风险等级</h3>
      <strong>{escape(risk_label)}</strong>
      <em>▲</em>
      <span>{escape(risk_note)}</span>
      <small>阈值距离置信度：{escape(confidence_text)}</small>
    </div>
  </div>
  <div class="risk-meta-block">
    <div class="lung-stack-art" aria-hidden="true">
      <div class="lung-shape left"></div><div class="lung-shape right"></div><div class="slice-stack-art"></div>
    </div>
    <ul>
      <li><b>模型类型：</b><span>2.5D 深度学习分类模型</span></li>
      <li><b>分析对象：</b><span>当前上传 DICOM 候选 ROI</span></li>
      <li><b>输入尺寸：</b><span>{escape(input_size)}</span></li>
      <li><b>推理耗时：</b><span>{escape(elapsed_text)}</span></li>
      <li><b>模型版本：</b><span>{escape(model_version)}</span></li>
      <li><b>置信度说明：</b><span>预测概率相对阈值的分界距离，非临床置信区间</span></li>
      <li><b>状态：</b><span class="ok-dot">● {escape(status)}</span></li>
    </ul>
  </div>
</div>
"""
