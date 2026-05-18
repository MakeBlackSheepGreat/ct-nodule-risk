from __future__ import annotations

import base64
from html import escape
from pathlib import Path
from typing import Any

RISK_LABELS = {
    "low": "低风险",
    "medium": "中风险",
    "high": "高风险",
    "unavailable": "不可判读",
}


def _pct(value: Any) -> str:
    return "暂无" if value is None else f"{float(value) * 100:.1f}%"


def _prob(value: Any) -> float:
    if value is None:
        return 0.0
    return max(0.0, min(1.0, float(value)))


def _center_text(value: Any) -> str:
    if not value:
        return "暂无"
    return ", ".join(str(item) for item in value)


def _candidate_name(candidate: dict[str, Any], fallback: str = "候选") -> str:
    label = str(candidate.get("candidate_label") or "").strip()
    if label:
        return label if label.startswith("候选") else f"{fallback} · {label}"
    return str(candidate.get("candidate_id") or fallback)


def _primary_candidate(result: dict[str, Any] | None = None) -> dict[str, Any]:
    if not result:
        return {}
    candidates = result.get("candidate_results") or []
    primary_id = result.get("primary_candidate_id")
    for candidate in candidates:
        if primary_id and candidate.get("candidate_id") == primary_id:
            return candidate
    return candidates[0] if candidates else {}


def runtime_header_html(
    *,
    model_version: str,
    operating_point: float,
    member_count: int,
    input_channels: int,
    mask_channel: bool,
    classification_note: str,
) -> str:
    mask_text = "ROI 掩膜已启用" if mask_channel else "ROI 掩膜未启用"
    title = "基于胸部CT的肺结节智能分类与可解释性恶性风险分级系统构建"
    subtitle = (
        "Intelligent Classification and Explainable Malignancy Risk Grading System "
        "for Pulmonary Nodules Based on Chest CT"
    )
    return f"""
<header class="replica-header">
  <div class="replica-title">
    <h1>{title}</h1>
    <p>{subtitle}</p>
  </div>
  <div class="replica-header-right">
    <div class="top-info-card">
      <span class="stack-icon">▱</span>
      <b>2.5D 分类模型</b>
    </div>
    <div class="top-info-card wide">
      <span class="stack-icon">◈</span>
      <div><b>DICOM 序列分析</b><small>按实际上传切片数解析</small></div>
    </div>
    <span class="header-status-pill">研究演示</span>
    <span class="header-status-pill">非临床诊断</span>
  </div>
</header>
<div class="runtime-note">
  当前运行：{escape(model_version)} · 阈值 {operating_point:.3f} · {input_channels} 通道 · {escape(mask_text)} · fold 成员 {member_count}。{escape(classification_note)}
</div>
"""


def card_title(step: int, title: str) -> str:
    return f"""
<div class="replica-card-title">
  <span>{step}</span>
  <b>{escape(title)}</b>
  <i aria-hidden="true">固定</i>
</div>
"""


def upload_box_html() -> str:
    return """
<div class="upload-replica-box">
  <strong>上传 DICOM 文件或文件夹</strong>
  <span>单个 DICOM：仅基于该切片尝试候选定位，不能代表完整 CT 序列。</span>
  <small>DICOM 文件夹：按完整 CT 序列解析，自动筛选候选并输出候选级风险概率。</small>
</div>
"""


def runtime_settings_html(
    *,
    model_version: str,
    operating_point: float,
    input_channels: int,
    mask_channel: bool,
    segmenter_enabled: bool,
    gradcam_enabled: bool,
    current_case_label: str | None = None,
    current_case_path: str | None = None,
) -> str:
    mask_text = "启用" if mask_channel else "关闭"
    segmenter_text = "启用" if segmenter_enabled else "关闭"
    gradcam_text = "启用" if gradcam_enabled else "关闭"
    return f"""
<div class="replica-controls">
  <div class="replica-field">
    <label>模型版本</label>
    <div class="readonly-value">{escape(model_version)}</div>
  </div>
  <div class="replica-field">
    <label>风险阈值</label>
    <div class="readonly-meter"><span>0.00</span><i><b style="width:{operating_point * 100:.1f}%"></b></i><strong>{operating_point:.3f}</strong></div>
  </div>
  <div class="replica-field slice-count-field">
    <label>输入通道</label>
    <div class="readonly-value">{input_channels} 通道 <span>2.5D ROI</span></div>
  </div>
  <div class="current-case-chip">
    <b>当前输入</b>
    <span>{escape(current_case_label or "等待上传 DICOM")}</span>
    <small>{escape(current_case_path or "完成上传后显示路径")}</small>
  </div>
  <div class="hidden-runtime-meta">
    ROI 掩膜 {escape(mask_text)} · ROI 分割 {escape(segmenter_text)} · Grad-CAM {escape(gradcam_text)} · {input_channels} 通道
  </div>
</div>
"""


def viewer_overlay_html(result: dict[str, Any] | None = None) -> str:
    primary = _primary_candidate(result)
    series = (result or {}).get("series_summary") or {}
    slice_count = int(series.get("slice_count") or 0)
    center = primary.get("center_zyx") or []
    if center and slice_count:
        z_index = max(1, min(slice_count, int(round(float(center[0])))))
        slice_text = f"{z_index} / {slice_count}"
    elif slice_count:
        slice_text = f"-- / {slice_count}"
    else:
        slice_text = "-- / --"
    return f"""
<div class="ct-overlay">
  <span class="label-a">A</span><span class="label-p">P</span><span class="label-r">R</span><span class="label-l">L</span>
  <span class="scale-mark"></span><span class="slice-count">{escape(slice_text)}</span>
</div>
"""


def viewer_toolbar_html() -> str:
    return """
<div class="viewer-control-row">
  <span class="viewer-mode-label">候选证据预览</span>
</div>
"""


def _candidate_method_label(method: Any) -> str:
    text = str(method or "").strip()
    if not text:
        return "暂无"
    labels = {
        "lung_aware_connected_component_v1": "肺野启发式连通域筛选",
        "heuristic_candidate_count_and_bbox": "启发式候选计数与边界框",
    }
    return labels.get(text, "其他候选定位流程")


def viewer_note_markdown(result: dict[str, Any] | None = None) -> str:
    primary = _primary_candidate(result)
    if not result:
        title = "等待影像"
        subtitle = "上传 DICOM 后显示主候选切片"
    elif result.get("status") != "completed":
        title = "无法显示候选切片"
        subtitle = "当前输入未通过质量门"
    else:
        title = _candidate_name(primary, "主候选")
        subtitle = f"中心 z,y,x：{_center_text(primary.get('center_zyx'))} · 恶性概率：{_pct(primary.get('risk_probability'))}"
    return f"""
<div class="viewer-note">
  <strong>{escape(title)}</strong>
  <span>{escape(subtitle)}</span>
</div>
"""


def layer_controls_markdown(result: dict[str, Any] | None = None) -> str:
    primary = _primary_candidate(result)
    mask_state = "可用" if primary.get("segmentation_preview_path") or primary.get("mask_preview_path") else "不可用"
    heatmap_state = "可用" if primary.get("heatmap_preview_path") else "不可用"
    locator_state = "可用" if primary.get("preview_path") else "暂无"
    return f"""
<div class="tool-card layer-control">
  <div class="tool-card-title">证据图生成状态 <small>仅供复核</small></div>
  <div class="layer-status-row"><span>定位标记</span><b>{escape(locator_state)}</b></div>
  <div class="layer-status-row"><span>ROI 分割</span><b>{escape(mask_state)}</b></div>
  <div class="layer-status-row"><span>Grad-CAM</span><b>{escape(heatmap_state)}</b></div>
</div>
"""


def tool_panel_markdown(result: dict[str, Any] | None = None) -> str:
    return layer_controls_markdown(result)


def series_summary_markdown(result: dict[str, Any] | None = None) -> str:
    if not result:
        return """
<div class="series-inline">未载入 DICOM 序列</div>
"""
    series = result.get("series_summary", {}) or {}
    shape = series.get("shape_zyx") or []
    shape_text = " × ".join(str(item) for item in shape) if shape else "暂无"
    method = _candidate_method_label(series.get("candidate_method"))
    return f"""
<div class="series-inline">
  切片 {escape(str(series.get("slice_count") or "暂无"))} · 尺寸 {escape(shape_text)} · 定位方法 {escape(method)} · 候选 {escape(str(result.get("candidate_count") if result.get("candidate_count") is not None else "暂无"))}
</div>
"""


def slice_gallery(result: dict[str, Any] | None, fallback_path: str | None) -> list[tuple[str, str]]:
    if not fallback_path:
        return []
    series = (result or {}).get("series_summary", {}) or {}
    slice_count = max(1, int(series.get("slice_count") or 1))
    primary = _primary_candidate(result)
    center_values = primary.get("center_zyx") or []
    if center_values:
        center = int(round(float(center_values[0])))
    else:
        center = (slice_count + 1) // 2
    center = max(1, min(slice_count, center))
    start = max(1, min(center - 2, max(1, slice_count - 4)))
    labels = [label for label in range(start, min(slice_count, start + 4) + 1)]
    return [(fallback_path, str(label)) for label in labels]


def _slice_image_data_uri(path: str | None) -> str | None:
    if not path:
        return None
    image_path = Path(path)
    if not image_path.exists() or not image_path.is_file():
        return None
    suffix = image_path.suffix.lower()
    mime = "image/jpeg" if suffix in {".jpg", ".jpeg"} else "image/png"
    try:
        return f"data:{mime};base64,{base64.b64encode(image_path.read_bytes()).decode('ascii')}"
    except OSError:
        return None


def slice_strip_html(result: dict[str, Any] | None, fallback_path: str | None) -> str:
    slices = slice_gallery(result, fallback_path)
    src = _slice_image_data_uri(fallback_path)
    if not slices or not src:
        return '<div class="slice-strip empty">暂无切片</div>'
    primary = _primary_candidate(result)
    center_values = primary.get("center_zyx") or []
    active_label = str(int(round(float(center_values[0])))) if center_values else slices[len(slices) // 2][1]
    items = "".join(
        f"""
<div class="slice-thumb {'active' if label == active_label else ''}" aria-disabled="true">
  <img src="{src}" alt="slice {escape(label)}" />
  <span>{escape(label)}</span>
</div>
"""
        for _path, label in slices
    )
    return f'<div class="slice-strip">{items}</div>'


def candidate_cards_markdown(result: dict[str, Any] | None = None) -> str:
    candidates = (result or {}).get("candidate_results", [])
    if not candidates:
        return """
<div class="candidate-mini-empty">暂无候选病灶</div>
"""
    cards = []
    for index, candidate in enumerate(candidates[:3], start=1):
        risk = str(candidate.get("risk_category") or "unavailable")
        cards.append(
            f"""
<div class="candidate-mini">
  <span>#{index}</span>
  <strong>{_pct(candidate.get("risk_probability"))}</strong>
  <b>{escape(RISK_LABELS.get(risk, risk))}</b>
  <small>z,y,x {_center_text(candidate.get("center_zyx"))}</small>
</div>
"""
        )
    return f'<div class="candidate-mini-grid">{"".join(cards)}</div>'


def risk_factor_bars_markdown(result: dict[str, Any] | None = None) -> str:
    primary = _primary_candidate(result)
    probability = _prob(primary.get("risk_probability") if primary else (result or {}).get("risk_probability"))
    confidence = _prob(primary.get("candidate_confidence"))
    mask_score = 1.0 if primary.get("segmentation_preview_path") or primary.get("mask_preview_path") else 0.0
    heatmap_score = 1.0 if primary.get("heatmap_preview_path") else 0.0
    candidate_count = min(1.0, float((result or {}).get("candidate_count") or 0) / 5.0)
    factors = [
        ("分类恶性概率", probability),
        ("候选定位置信", confidence),
        ("ROI 掩膜可用", mask_score),
        ("Grad-CAM 可用", heatmap_score),
        ("候选数量提示", candidate_count),
    ]
    rows = "".join(
        f"""
<div class="factor-row">
  <span>{escape(label)}</span>
  <i><b style="width:{score * 100:.1f}%"></b></i>
  <em>{score:.2f}</em>
</div>
"""
        for label, score in factors
    )
    return f"""
<div class="bottom-card">
  <div class="bottom-card-title">模型关注区域指标<span>仅供复核</span></div>
  <div class="factor-bars">{rows}</div>
</div>
"""


def model_output_markdown(result: dict[str, Any] | None = None) -> str:
    probability = _prob((result or {}).get("risk_probability"))
    benign = 1.0 - probability if result else 0.0
    return f"""
<div class="bottom-card">
  <div class="bottom-card-title">模型输出（概率分布）<small>概率</small></div>
  <div class="distribution-row">
    <div class="mini-donut" style="--malignant:{probability * 100:.1f};"><span></span></div>
    <div class="legend-list">
      <div><i class="red"></i>恶性（Malignant）<b>{probability * 100:.1f}%</b></div>
      <div><i class="green"></i>良性（Benign）<b>{benign * 100:.1f}%</b></div>
    </div>
  </div>
</div>
"""


def inference_log_markdown(result: dict[str, Any] | None = None) -> str:
    if not result:
        steps = [
            ("DICOM 等待输入", "--"),
            ("图像预处理待开始", "--"),
            ("模型推理待开始", "--"),
            ("等待分析", "--"),
        ]
    else:
        status = "分析完成" if result.get("status") == "completed" else "需要复核"
        slice_count = (result.get("series_summary") or {}).get("slice_count") or "暂无"
        total_ms = (result.get("timing_ms") or {}).get("total")
        total_text = "--" if total_ms is None else f"{float(total_ms) / 1000:.2f}s"
        steps = [
            ("DICOM 加载完成", "ok"),
            (f"图像预处理完成 ({slice_count} 张)", "ok"),
            ("模型推理完成", total_text),
            (status, total_text),
        ]
    rows = "".join(f"<li><i>✓</i><span>{escape(label)}</span><b>{escape(time)}</b></li>" for label, time in steps)
    return f"""
<div class="bottom-card">
  <div class="bottom-card-title">推理日志</div>
  <ul class="replica-log">{rows}</ul>
</div>
"""


def reconstruction_markdown(result: dict[str, Any] | None = None) -> str:
    return ""


def safety_disclaimer_markdown(disclaimer: str) -> str:
    return f"""
<div class="compact-disclaimer">
  {escape(disclaimer)} 结果仅用于科研演示和方法验证，不构成临床诊断、治疗建议或正式 Lung-RADS 结论。
</div>
"""
