from __future__ import annotations

from html import escape
from typing import Any

RISK_LABELS = {
    "low": "低风险",
    "medium": "中风险",
    "high": "高风险",
    "unavailable": "不可判读",
}


def _fmt_pct(value: Any) -> str:
    return "暂无" if value is None else f"{float(value) * 100:.1f}%"


def _fmt_center(value: Any) -> str:
    if not value:
        return "暂无"
    return ", ".join(str(item) for item in value)


def _candidate_name(candidate: dict[str, Any], fallback: str = "候选") -> str:
    label = str(candidate.get("candidate_label") or "").strip()
    if label:
        return label if label.startswith("候选") else f"{fallback} · {label}"
    return str(candidate.get("candidate_id") or fallback)


def _candidate_method_label(method: Any) -> str:
    text = str(method or "").strip()
    if not text:
        return "暂无"
    labels = {
        "lung_aware_connected_component_v1": "肺野启发式连通域筛选",
        "heuristic_candidate_count_and_bbox": "启发式候选计数与边界框",
    }
    return labels.get(text, "其他候选定位流程")


def lesion_view_payload(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "lesion_evidence": result.get("lesion_evidence", {}),
        "explanation_evidence": result.get("explanation_evidence", {}),
        "quantification": result.get("quantification", {}),
        "candidate_results": result.get("candidate_results", []),
    }


def candidate_table_markdown(result: dict[str, Any] | None = None) -> str:
    candidates = (result or {}).get("candidate_results", [])
    if not candidates:
        return '<div class="candidate-mini-empty">暂无候选病灶。</div>'
    rows = []
    for index, item in enumerate(candidates[:5], start=1):
        rows.append(
            "<tr>"
            f"<td>{escape(_candidate_name(item, f'候选 {index}'))}</td>"
            f"<td>{escape(_fmt_center(item.get('center_zyx')))}</td>"
            f"<td>{_fmt_pct(item.get('risk_probability'))}</td>"
            f"<td>{escape(RISK_LABELS.get(str(item.get('risk_category', '')), str(item.get('risk_category', ''))))}</td>"
            "</tr>"
        )
    return f"""
<div class="candidate-table-wrap">
  <table class="candidate-table compact">
    <thead><tr><th>候选</th><th>中心 z,y,x</th><th>恶性概率</th><th>分级</th></tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table>
</div>
"""


def lesion_evidence_markdown(result: dict[str, Any] | None = None) -> str:
    if not result:
        return '<div class="series-inline">影像概览：等待 DICOM 输入。</div>'
    series = result.get("series_summary", {}) or {}
    quant = result.get("quantification", {}) or {}
    shape = series.get("shape_zyx") or quant.get("series_shape_zyx") or []
    spacing = series.get("spacing") or quant.get("spacing") or {}
    shape_text = " × ".join(str(value) for value in shape) if shape else "暂无"
    if isinstance(spacing, dict):
        spacing_text = ", ".join(f"{key}: {value}" for key, value in spacing.items()) or "暂无"
    else:
        spacing_text = str(spacing or "暂无")
    method = _candidate_method_label(series.get("candidate_method") or quant.get("method"))
    return f"""
<div class="series-inline">
  影像概览：尺寸 {escape(shape_text)} · 间距 {escape(spacing_text)} · 定位方法 {escape(method)}
</div>
"""
