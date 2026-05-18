import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  analyzeDicomFiles,
  fetchRuntime,
  reportDownloadUrl
} from "./api";
import type { AnalysisPayload, AnalysisResult, CandidateResult, RuntimeInfo } from "./types";
import "./styles.css";

const RISK_LABELS: Record<string, string> = {
  low: "低风险",
  medium: "中风险",
  high: "高风险",
  unavailable: "不可判读"
};

const STATUS_LABELS: Record<string, string> = {
  completed: "分析完成",
  invalid_input: "输入无效",
  quality_blocked: "质量阻断",
  classification_unavailable: "模型不可用",
  failed: "运行失败"
};

const WARNING_LABELS: Record<string, string> = {
  metadata_missing: "缺少 CT 层厚、像素间距或窗宽窗位等元数据，直径和体积等定量结论已关闭。",
  unsupported_format: "当前输入格式不受支持。",
  not_roi_input: "完整 CT 需要先完成候选定位或 ROI 裁剪，不能直接作为单个结节输入做风险分级。",
  quality_blocked: "输入质量不足，已阻断无条件风险输出。",
  checkpoint_missing: "模型权重缺失，当前结果只能使用配置中的回退策略。",
  visual_evidence_unavailable: "可解释性叠加图或热力图未能生成，风险概率输出本身不受影响。",
  heuristic_candidate_detection: "DICOM 序列候选定位使用肺野内启发式筛选规则，候选位置需要结合原始影像复核。",
  dicom_candidate_fallback: "未找到高置信连通域候选，系统已使用中心裁剪作为回退候选进行分析。",
  no_dicom_files: "没有读取到可用于序列分析的 DICOM 切片。",
  no_file: "请先选择 DICOM 文件或文件夹。"
};

const emptyPayload: AnalysisPayload = {
  result: {
    status: "invalid_input",
    risk_category: "unavailable",
    warnings: [{ code: "no_file", message: "请上传 DICOM 文件或文件夹。", blocking: true }],
    candidate_results: [],
    timing_ms: {}
  },
  visuals: {},
  report_available: false
};

type AnalysisStatus = "idle" | "running" | "completed" | "failed";

function pct(value?: number | null): string {
  return value === undefined || value === null ? "暂无" : `${(value * 100).toFixed(1)}%`;
}

function formatDuration(ms?: number | null): string {
  if (ms === undefined || ms === null || !Number.isFinite(ms)) return "--";
  return `${(ms / 1000).toFixed(1)} s`;
}

function analysisStage(elapsedMs: number): string {
  if (elapsedMs < 1200) return "正在上传并校验 DICOM 文件";
  if (elapsedMs < 3500) return "正在读取序列并转换 CT 灰度";
  if (elapsedMs < 8000) return "正在筛选候选并裁剪 ROI";
  if (elapsedMs < 15000) return "正在进行候选风险分类";
  if (elapsedMs < 30000) return "正在生成候选预览、分割图和热力图";
  return "后端仍在处理，等待分析结果返回";
}

function estimatedProgress(elapsedMs: number): number {
  const seconds = Math.max(0, elapsedMs / 1000);
  if (seconds < 1) return 14;
  if (seconds < 4) return Math.round(28 + (seconds - 1) * 10);
  if (seconds < 10) return Math.round(58 + (seconds - 4) * 4);
  return Math.min(94, Math.round(82 + Math.log1p(seconds - 10) * 5));
}

function warningLabel(item: { code?: string; message?: string; blocking?: boolean }): string {
  const code = item.code?.trim();
  const message = item.message?.trim();
  if (code && WARNING_LABELS[code]) return WARNING_LABELS[code];
  if (message && WARNING_LABELS[message]) return WARNING_LABELS[message];
  if (message) return message;
  if (code) return WARNING_LABELS[code] ?? code;
  return "告警";
}

function warningTag(item: { blocking?: boolean }): string {
  return item.blocking ? "阻断" : "提示";
}

function hasNoFileWarning(result: AnalysisResult): boolean {
  return Boolean((result.warnings ?? []).some((item) => item.code === "no_file"));
}

function overallStatusLabel(result: AnalysisResult): string {
  if (hasNoFileWarning(result)) return "等待输入";
  const status = result.status ?? "";
  return STATUS_LABELS[status] ?? status ?? "等待输入";
}

function dicomInputStatus(result: AnalysisResult): string {
  if (hasNoFileWarning(result)) return "等待";
  if (result.status === "completed") return "已处理";
  if (result.status === "failed") return "处理失败";
  if (result.status === "quality_blocked") return "未通过质量检查";
  if (result.status === "invalid_input") return "输入无效";
  if (result.status) return "已读取";
  return "等待";
}

function modelInferenceStatus(result: AnalysisResult): string {
  if (hasNoFileWarning(result)) return "等待";
  if (result.status === "completed") return "已完成";
  if (result.status === "classification_unavailable") return "模型不可用";
  if (result.status === "failed") return "运行失败";
  if (result.status === "invalid_input" || result.status === "quality_blocked") return "未执行";
  return "等待";
}

function candidateMethodLabel(value?: unknown): string {
  const method = String(value ?? "").trim();
  if (!method) return "暂无";
  const labels: Record<string, string> = {
    lung_aware_connected_component_v1: "肺野启发式连通域筛选",
    heuristic_candidate_count_and_bbox: "启发式候选计数与边界框"
  };
  return labels[method] ?? "其他候选定位流程";
}

function riskClass(category?: string): string {
  if (category === "high") return "danger";
  if (category === "medium") return "caution";
  if (category === "low") return "safe";
  return "muted";
}

function primaryCandidate(result: AnalysisResult): CandidateResult {
  const candidates = result.candidate_results ?? [];
  return (
    candidates.find((candidate) => candidate.candidate_id === result.primary_candidate_id) ??
    candidates[0] ??
    {}
  );
}

function candidateKey(candidate: CandidateResult, index = 0): string {
  return candidate.candidate_id ?? `candidate_${index + 1}`;
}

function findCandidate(result: AnalysisResult, candidateId?: string): CandidateResult {
  const candidates = result.candidate_results ?? [];
  if (!candidateId) return primaryCandidate(result);
  return candidates.find((candidate, index) => candidateKey(candidate, index) === candidateId) ?? primaryCandidate(result);
}

function defaultCandidateId(result: AnalysisResult): string {
  const primary = primaryCandidate(result);
  const candidates = result.candidate_results ?? [];
  const index = Math.max(0, candidates.indexOf(primary));
  return candidateKey(primary, index);
}

function centerText(candidate: CandidateResult): string {
  return candidate.center_zyx?.join(", ") ?? "暂无";
}

function candidateZ(candidate: CandidateResult): number | null {
  const z = candidate.center_zyx?.[0];
  if (z === undefined || z === null) return null;
  const numberValue = Number(z);
  return Number.isFinite(numberValue) ? numberValue : null;
}

function candidateOrdinal(
  result: AnalysisResult | undefined,
  candidate: CandidateResult,
  fallbackIndex = 0
): number {
  const candidates = result?.candidate_results ?? [];
  const foundIndex = candidates.indexOf(candidate);
  return (foundIndex >= 0 ? foundIndex : fallbackIndex) + 1;
}

function candidateSliceLabel(candidate: CandidateResult): string | null {
  const displayIndex = candidate.center_slice_file?.display_index;
  if (displayIndex !== undefined && displayIndex !== null && Number.isFinite(Number(displayIndex))) {
    return `第 ${Math.round(Number(displayIndex))} 层`;
  }
  const z = candidateZ(candidate);
  if (z === null) return null;
  return `第 ${Math.round(z + 1)} 层`;
}

function candidateCoordLabel(candidate: CandidateResult): string | null {
  const center = candidate.center_zyx;
  if (!center || center.length < 3) return null;
  const y = Number(center[1]);
  const x = Number(center[2]);
  if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
  return `x${Math.round(x)} y${Math.round(y)}`;
}

function candidateDisplayName(
  result: AnalysisResult | undefined,
  candidate: CandidateResult,
  fallbackIndex = 0
): string {
  const parts = [`候选 ${candidateOrdinal(result, candidate, fallbackIndex)}`];
  const slice = candidateSliceLabel(candidate);
  const coords = candidateCoordLabel(candidate);
  if (slice) parts.push(slice);
  if (coords) parts.push(coords);
  return parts.join(" · ");
}

function candidateReadableName(
  result: AnalysisResult | undefined,
  candidate: CandidateResult,
  fallbackIndex = 0
): string {
  const hasCandidate = Boolean(candidate.candidate_id || candidate.candidate_label || candidate.center_zyx?.length);
  if (!hasCandidate) return "暂无候选";
  const label = candidate.candidate_label?.trim();
  if (!label) return candidateDisplayName(result, candidate, fallbackIndex);
  return label.startsWith("候选") ? label : `候选 ${candidateOrdinal(result, candidate, fallbackIndex)} · ${label}`;
}

function candidateVisuals(payload: AnalysisPayload, candidateId: string) {
  const mappedVisuals = payload.candidate_visuals?.[candidateId];
  if (mappedVisuals) return mappedVisuals;
  return candidateId === defaultCandidateId(payload.result)
    ? payload.visuals
    : { main: null, mask: null, heatmap: null };
}

function fileName(value?: string | null): string {
  return value || "暂无";
}

function sliceFileSummary(candidate: CandidateResult): string {
  const center = candidate.center_slice_file;
  const name = center?.dicom_filename;
  const instance = center?.instance_number;
  if (name) return instance ? `中心 DCM：${name} · IN ${instance}` : `中心 DCM：${name}`;
  const slice = candidateSliceLabel(candidate);
  const coords = candidateCoordLabel(candidate);
  if (slice && coords) return `${slice} · ${coords}`;
  if (slice) return slice;
  if (coords) return coords;
  if (!name) return `中心层 z ${candidateZ(candidate)?.toFixed(0) ?? "暂无"}`;
  return instance ? `${name} · IN ${instance}` : name;
}

function Header() {
  return (
    <header className="topbar">
      <div className="titleBlock">
        <h1>基于胸部 CT 的肺结节智能分类与可解释性风险分级系统</h1>
        <p>6 通道 2.5D ROI 分类 / ConvNeXt-Small / ROI U-Net 掩膜融合 / Grad-CAM 证据</p>
      </div>
      <div className="topDisclaimer">
        <b>说明</b>
        <span>结果仅用于科研演示和方法验证，不构成临床诊断、治疗建议或正式 Lung-RADS 结论。</span>
      </div>
    </header>
  );
}

function ImportPanel({
  runtime,
  onAnalyzeFiles,
  onClear,
  onExport,
  busy,
  caseLabel,
  analysisStatus,
  elapsedMs,
  lastAnalysisMs,
  error
}: {
  runtime: RuntimeInfo | null;
  onAnalyzeFiles: (files: FileList | File[]) => void;
  onClear: () => void;
  onExport: () => void;
  busy: boolean;
  caseLabel: string;
  analysisStatus: AnalysisStatus;
  elapsedMs: number;
  lastAnalysisMs?: number | null;
  error?: string;
}) {
  const singleRef = useRef<HTMLInputElement | null>(null);
  const folderRef = useRef<HTMLInputElement | null>(null);
  const directoryProps = { webkitdirectory: "", directory: "" } as Record<string, string>;
  const progressValue =
    analysisStatus === "running"
      ? estimatedProgress(elapsedMs)
      : analysisStatus === "completed"
        ? 100
        : analysisStatus === "failed"
          ? 100
          : 0;
  const progressLabel =
    analysisStatus === "running"
      ? analysisStage(elapsedMs)
      : analysisStatus === "completed"
        ? "分析完成"
        : analysisStatus === "failed"
          ? "分析失败"
          : "等待上传";
  const progressPercentLabel = analysisStatus === "running" ? `约 ${progressValue}%` : progressValue ? `${progressValue}%` : "--";
  const elapsedLabel = analysisStatus === "running" ? formatDuration(elapsedMs) : formatDuration(lastAnalysisMs);
  return (
    <section className="panel inputPanel">
      <div className="panelTitle">
        <span>1</span>
        <b>数据导入与模型设置</b>
        <i>状态</i>
      </div>
      <div className="uploadBox">
        <strong>上传 DICOM 文件或文件夹</strong>
        <span>单个 DICOM：仅基于该切片尝试候选定位，不能代表完整 CT 序列。</span>
        <small>DICOM 文件夹：按完整 CT 序列解析，自动筛选候选并输出候选级风险概率。</small>
      </div>
      <div className="uploadActions">
        <button type="button" onClick={() => singleRef.current?.click()} disabled={busy}>
          单个 DICOM
        </button>
        <button type="button" onClick={() => folderRef.current?.click()} disabled={busy}>
          DICOM 文件夹
        </button>
      </div>
      <input
        ref={singleRef}
        hidden
        type="file"
        accept=".dcm,application/dicom"
        onChange={(event) => {
          if (event.target.files?.length) onAnalyzeFiles(event.target.files);
          event.target.value = "";
        }}
      />
      <input
        ref={folderRef}
        hidden
        type="file"
        multiple
        {...directoryProps}
        onChange={(event) => {
          if (event.target.files?.length) onAnalyzeFiles(event.target.files);
          event.target.value = "";
        }}
      />
      <div className="readonlyGrid">
        <span>模型版本</span>
        <b>{runtime?.model_version ?? "--"}</b>
        <span>风险阈值</span>
        <b>{runtime ? runtime.threshold.toFixed(3) : "--"}</b>
        <span>输入通道</span>
        <b>{runtime ? `${runtime.input_channels} 通道 2.5D ROI` : "--"}</b>
      </div>
      <div className="currentCase">
        <b>当前输入</b>
        <span>{caseLabel}</span>
      </div>
      <div className={`analysisProgress ${analysisStatus}`}>
        <div className="progressHeader">
          <b>{analysisStatus === "running" ? "正在分析" : "分析状态"}</b>
          <span>{analysisStatus === "running" ? `已用 ${elapsedLabel}` : `最近耗时 ${elapsedLabel}`}</span>
        </div>
        <div className="progressTrack" aria-label="分析进度" aria-valuemin={0} aria-valuemax={100} aria-valuenow={progressValue} role="progressbar">
          <i style={{ width: `${progressValue}%` }} />
        </div>
        <div className="progressMeta">
          <span>{progressLabel}</span>
          <em>{progressPercentLabel}</em>
        </div>
      </div>
      {error ? (
        <div className="statusMessage error" role="alert">
          {error}
        </div>
      ) : null}
      <div className="primaryActions">
        <button type="button" onClick={onClear} disabled={busy}>
          清空
        </button>
        <button type="button" onClick={onExport}>
          导出结果
        </button>
      </div>
    </section>
  );
}

function CandidateEvidencePanel({
  payload,
  selectedCandidateId
}: {
  payload: AnalysisPayload;
  selectedCandidateId: string;
}) {
  const result = payload.result;
  const candidates = result.candidate_results ?? [];
  const rankedCandidates = [...candidates].sort(
    (a, b) => Number(b.risk_probability ?? -1) - Number(a.risk_probability ?? -1)
  );
  const highestCandidate = rankedCandidates[0] ?? primaryCandidate(result);
  const selectedCandidate = findCandidate(result, selectedCandidateId || defaultCandidateId(result));
  const candidateProbabilities = candidates
    .map((item) => item.risk_probability)
    .filter((value): value is number => typeof value === "number" && Number.isFinite(value));
  const highestProbability = highestCandidate.risk_probability ?? result.risk_probability ?? null;
  const selectedProbability = selectedCandidate.risk_probability ?? null;
  const minProbability = candidateProbabilities.length ? Math.min(...candidateProbabilities) : null;
  const maxProbability = candidateProbabilities.length ? Math.max(...candidateProbabilities) : null;
  const highestCategory = highestCandidate.risk_category ?? result.risk_category ?? "unavailable";
  const riskCounts = candidates.reduce(
    (counts, item) => {
      const category = item.risk_category ?? "unavailable";
      counts[category] = (counts[category] ?? 0) + 1;
      return counts;
    },
    {} as Record<string, number>
  );
  const riskDistribution = candidates.length
    ? `低 ${riskCounts.low ?? 0} / 中 ${riskCounts.medium ?? 0} / 高 ${riskCounts.high ?? 0}`
    : "暂无";
  const probabilityRange =
    minProbability === null || maxProbability === null ? "暂无" : `${pct(minProbability)} - ${pct(maxProbability)}`;
  const localizationConfidence = selectedCandidate.candidate_confidence ?? null;
  const warnings = result.warnings ?? [];
  return (
    <section className="panel candidateEvidencePanel">
      <div className="panelTitle">
        <span>2</span>
        <b>候选级风险与证据汇总</b>
        <i>逐候选复核</i>
      </div>
      <div className="candidateEvidenceGrid">
        <div className="riskGrid mergedRiskGrid">
          <div className="riskCircle">
            <h3>最高候选恶性概率</h3>
            <div className="donut danger" style={{ "--value": `${(highestProbability ?? 0) * 100}` } as React.CSSProperties}>
              {pct(highestProbability)}
            </div>
            <span>{candidateReadableName(result, highestCandidate) || "暂无候选"}</span>
          </div>
          <div className="riskCircle">
            <h3>当前选中候选</h3>
            <strong className="riskValue">{candidateReadableName(result, selectedCandidate) || "暂无"}</strong>
            <span>恶性概率：{pct(selectedProbability)}</span>
            <span>定位置信：{localizationConfidence == null ? "--" : localizationConfidence.toFixed(2)}</span>
          </div>
          <div className={`riskGrade ${riskClass(highestCategory)}`}>
            <h3>最高候选风险等级</h3>
            <strong>{RISK_LABELS[highestCategory] ?? highestCategory}</strong>
            <span>不是患者级最终结论</span>
          </div>
        </div>
        <div className="candidateSummaryGrid">
          <div>
            <span>候选数量</span>
            <b>{result.candidate_count ?? (candidates.length || "暂无")}</b>
          </div>
          <div>
            <span>概率范围</span>
            <b>{probabilityRange}</b>
          </div>
          <div>
            <span>风险分布</span>
            <b>{riskDistribution}</b>
          </div>
        </div>
        <div className="bottomCard analysisStateCard">
          <h3>推理与分析状态</h3>
          <ul className="logList">
            <li>状态：{overallStatusLabel(result)}</li>
            <li>DICOM 输入：{dicomInputStatus(result)}</li>
            <li>候选定位：{result.candidate_count ? `${result.candidate_count} 个候选` : "暂无"}</li>
            <li>模型推理：{modelInferenceStatus(result)}</li>
            <li>最高风险候选：{candidateReadableName(result, highestCandidate) || "暂无"}</li>
            <li>报告：{payload.report_available ? "可导出" : "暂无"}</li>
            <li>耗时：{result.timing_ms?.total ? `${(result.timing_ms.total / 1000).toFixed(2)} s` : "--"}</li>
          </ul>
        </div>
        {warnings.length ? (
          <div className="bottomCard warningCard">
            <h3>分析告警</h3>
            <ul className="warningList">
              {warnings.map((item, index) => (
                <li key={`${item.code ?? "warning"}-${index}`} className={item.blocking ? "blocking" : ""}>
                  <span>{warningTag(item)}</span>
                  <b>{warningLabel(item)}</b>
                </li>
              ))}
            </ul>
          </div>
        ) : null}
      </div>
    </section>
  );
}

function CandidateEvidenceSidebar({
  payload,
  selectedCandidateId
}: {
  payload: AnalysisPayload;
  selectedCandidateId: string;
}) {
  const result = payload.result;
  const candidates = result.candidate_results ?? [];
  const selectedCandidate = findCandidate(result, selectedCandidateId || defaultCandidateId(result));
  const candidateProbabilities = candidates
    .map((item) => item.risk_probability)
    .filter((value): value is number => typeof value === "number" && Number.isFinite(value));
  const selectedProbability = selectedCandidate.risk_probability ?? null;
  const minProbability = candidateProbabilities.length ? Math.min(...candidateProbabilities) : null;
  const maxProbability = candidateProbabilities.length ? Math.max(...candidateProbabilities) : null;
  const probabilityRange =
    minProbability === null || maxProbability === null ? "暂无" : `${pct(minProbability)} - ${pct(maxProbability)}`;
  const visuals = candidateVisuals(payload, selectedCandidateId || defaultCandidateId(result));
  const localizationConfidence = selectedCandidate.candidate_confidence ?? null;
  const factors = [
    {
      label: "恶性概率",
      value: selectedProbability,
      display: pct(selectedProbability)
    },
    {
      label: "候选定位置信",
      value: localizationConfidence,
      display: localizationConfidence == null ? "暂无" : localizationConfidence.toFixed(2)
    }
  ];
  const evidenceStates = [
    { label: "ROI 掩膜", value: visuals.mask ? "已生成" : "未生成", state: visuals.mask ? "ok" : "muted" },
    { label: "热力图", value: visuals.heatmap ? "已生成" : "未生成", state: visuals.heatmap ? "ok" : "muted" },
    {
      label: "候选数量",
      value: result.candidate_count == null ? "暂无" : `${result.candidate_count} 个`,
      state: result.candidate_count ? "ok" : "muted"
    }
  ];
  return (
    <aside className="bottomCard evidenceStateCard viewerEvidenceCard">
      <div className="viewerEvidenceHead">
        <div>
          <b>当前候选证据状态</b>
          <small>仅供复核</small>
        </div>
      </div>
      <div className="viewerEvidenceBody">
        <div className="selectedEvidenceName">
          <span>当前候选</span>
          <b>{candidateReadableName(result, selectedCandidate) || "暂无"}</b>
        </div>
        {factors.map((factor) => (
          <div className={`factorRow ${factor.value == null ? "isMissing" : ""}`} key={factor.label}>
            <span>{factor.label}</span>
            <i>
              <b style={{ width: `${Math.max(0, Math.min(1, factor.value ?? 0)) * 100}%` }} />
            </i>
            <em>{factor.display}</em>
          </div>
        ))}
        <div className="evidenceStatusList">
          {evidenceStates.map((item) => (
            <div className="evidenceStatusRow" key={item.label}>
              <span>{item.label}</span>
              <strong className={`statusPill ${item.state}`}>{item.value}</strong>
            </div>
          ))}
        </div>
        <div className="inlineProbability">
          <strong>概率分布</strong>
          <div className="probabilityRows">
            <p><span>恶性</span><b>{pct(selectedProbability)}</b></p>
            <p><span>良性</span><b>{pct(selectedProbability == null ? null : 1 - selectedProbability)}</b></p>
            <p><span>范围</span><b>{probabilityRange}</b></p>
          </div>
        </div>
      </div>
    </aside>
  );
}

function CandidateNavigator({
  result,
  selectedCandidateId,
  onSelectCandidate
}: {
  result: AnalysisResult;
  selectedCandidateId: string;
  onSelectCandidate: (candidateId: string) => void;
}) {
  const candidates = result.candidate_results ?? [];
  const sliceCount = Number(result.series_summary?.slice_count ?? 0);
  const topCandidates = candidates.slice(0, 5);
  return (
    <div className="candidateRail">
      <div className="candidateRailHead">
        <b>候选定位</b>
        <span>{candidates.length ? `显示 ${topCandidates.length}/${candidates.length}` : "暂无"}</span>
      </div>
      {candidates.length ? (
        <>
          <div className="zAxis" aria-label="候选 z 轴定位">
            <span>头侧</span>
            <div>
              {topCandidates.map((candidate, index) => {
                const id = candidateKey(candidate, index);
                const z = candidateZ(candidate);
                const top = sliceCount && z !== null ? Math.max(0, Math.min(100, (z / sliceCount) * 100)) : 50;
                return (
                  <button
                    className={`zMarker ${id === selectedCandidateId ? "active" : ""}`}
                    key={id}
                    style={{ top: `${top}%` }}
                    type="button"
                    onClick={() => onSelectCandidate(id)}
                    aria-pressed={id === selectedCandidateId}
                    aria-label={`选择候选 ${index + 1}`}
                  />
                );
              })}
            </div>
            <span>尾侧</span>
          </div>
          <div className="candidateList">
            {topCandidates.map((candidate, index) => {
              const id = candidateKey(candidate, index);
              const selected = id === selectedCandidateId;
              return (
                <button
                  className={`candidateItem ${selected ? "active" : ""}`}
                  key={id}
                  type="button"
                  onClick={() => onSelectCandidate(id)}
                  aria-pressed={selected}
                >
                  <span className="candidateRank">{index + 1}</span>
                  <span className="candidateInfo">
                    <b>{candidateReadableName(result, candidate, index)}</b>
                    <small>{sliceFileSummary(candidate)}</small>
                  </span>
                  <span className={`candidateRisk ${riskClass(candidate.risk_category)}`}>
                    {pct(candidate.risk_probability)}
                  </span>
                </button>
              );
            })}
          </div>
        </>
      ) : (
        <div className="emptyCandidates">暂无候选</div>
      )}
    </div>
  );
}

function ViewerPanel({
  payload,
  selectedCandidateId,
  onSelectCandidate
}: {
  payload: AnalysisPayload;
  selectedCandidateId: string;
  onSelectCandidate: (candidateId: string) => void;
}) {
  const result = payload.result;
  const candidate = findCandidate(result, selectedCandidateId);
  const visuals = candidateVisuals(payload, selectedCandidateId);
  const hasCandidates = Boolean((result.candidate_results ?? []).length);
  const activeZ = candidateZ(candidate);
  const sliceCount = Number(result.series_summary?.slice_count ?? 0);
  return (
    <section className="panel viewerPanel">
      <div className="viewerHeader">
        <div className="viewerTitle">
          <span>3</span>
          <b>影像浏览与可解释性分析</b>
        </div>
        <div className="viewerStatus">
          <span>候选证据预览</span>
        </div>
      </div>
      <div className={`viewerGrid ${hasCandidates ? "hasSidebar" : "noCandidates"}`}>
        {hasCandidates ? (
          <CandidateNavigator
            result={result}
            selectedCandidateId={selectedCandidateId}
            onSelectCandidate={onSelectCandidate}
          />
        ) : null}
        <div className="ctFrame">
          <div className="ctImageStage">
            {visuals.main ? <img src={visuals.main} alt="候选 CT 定位图" /> : <div className="ctEmpty">上传 DICOM 后显示候选定位图</div>}
            {visuals.main ? (
              <div className="orientation" aria-hidden="true">
                <span className="a">A</span>
                <span className="p">P</span>
                <span className="r">R</span>
                <span className="l">L</span>
                <em>{activeZ !== null ? `z ${Math.round(activeZ)}` : "z --"}</em>
              </div>
            ) : null}
          </div>
          <div className="viewerNote">
            <strong>{candidateReadableName(result, candidate) || "暂无候选"}</strong>
            <span>
              中心 z,y,x：{centerText(candidate)} · 中心 DCM：{fileName(candidate.center_slice_file?.dicom_filename)} · 恶性概率：{pct(candidate.risk_probability)}
            </span>
          </div>
        </div>
        {hasCandidates ? <CandidateEvidenceSidebar payload={payload} selectedCandidateId={selectedCandidateId} /> : null}
      </div>
      {result.series_summary ? (
        <div className="seriesLine">
          候选 {result.candidate_count ?? "暂无"} · 定位方法{" "}
          {candidateMethodLabel(result.series_summary?.candidate_method)}
        </div>
      ) : null}
    </section>
  );
}

function EvidenceGrid({ payload, selectedCandidateId }: { payload: AnalysisPayload; selectedCandidateId: string }) {
  const visuals = candidateVisuals(payload, selectedCandidateId);
  return (
    <section className="evidenceGrid">
      <EvidenceCard title="结节分割结果" image={visuals.mask} empty="ROI 分割图不可用" />
      <EvidenceCard title="Grad-CAM 热力图" image={visuals.heatmap} empty="Grad-CAM 热力图不可用" />
    </section>
  );
}

function EvidenceCard({ title, image, empty }: { title: string; image?: string | null; empty: string }) {
  return (
    <div className="evidenceCard">
      <h3>{title}</h3>
      {image ? <img src={image} alt={title} /> : <div className="emptyEvidence">{empty}</div>}
    </div>
  );
}

function App() {
  const [runtime, setRuntime] = useState<RuntimeInfo | null>(null);
  const [payload, setPayload] = useState<AnalysisPayload>(emptyPayload);
  const [selectedCandidateId, setSelectedCandidateId] = useState("");
  const [caseLabel, setCaseLabel] = useState("未选择 DICOM 输入");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [analysisStatus, setAnalysisStatus] = useState<AnalysisStatus>("idle");
  const [analysisStartedAt, setAnalysisStartedAt] = useState<number | null>(null);
  const [elapsedMs, setElapsedMs] = useState(0);
  const [lastAnalysisMs, setLastAnalysisMs] = useState<number | null>(null);

  useEffect(() => {
    fetchRuntime()
      .then((runtimeInfo) => setRuntime(runtimeInfo))
      .catch((err: unknown) => setError(err instanceof Error ? err.message : String(err)));
  }, []);

  useEffect(() => {
    if (analysisStatus !== "running" || analysisStartedAt === null) return;
    const tick = () => setElapsedMs(Date.now() - analysisStartedAt);
    tick();
    const timer = window.setInterval(tick, 250);
    return () => window.clearInterval(timer);
  }, [analysisStartedAt, analysisStatus]);

  async function runFiles(files: FileList | File[]) {
    const startedAt = Date.now();
    setBusy(true);
    setError("");
    setAnalysisStatus("running");
    setAnalysisStartedAt(startedAt);
    setElapsedMs(0);
    setLastAnalysisMs(null);
    setCaseLabel(`用户上传 DICOM：${Array.from(files).length} 个文件`);
    try {
      const result = await analyzeDicomFiles(files);
      setPayload(result);
      setSelectedCandidateId(defaultCandidateId(result.result));
      setAnalysisStatus("completed");
      setLastAnalysisMs(result.result.timing_ms?.total ?? Date.now() - startedAt);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setAnalysisStatus("failed");
      setLastAnalysisMs(Date.now() - startedAt);
    } finally {
      setBusy(false);
      setAnalysisStartedAt(null);
      setElapsedMs(Date.now() - startedAt);
    }
  }

  function clear() {
    setPayload(emptyPayload);
    setSelectedCandidateId("");
    setCaseLabel("未选择 DICOM 输入");
    setError("");
    setAnalysisStatus("idle");
    setAnalysisStartedAt(null);
    setElapsedMs(0);
    setLastAnalysisMs(null);
  }

  function exportReport() {
    const url = reportDownloadUrl(payload.result.report_path);
    if (!url) {
      setError("暂无可导出的报告，请先完成一次分析。");
      return;
    }
    window.open(url, "_blank", "noopener,noreferrer");
  }

  return (
    <main className="appShell">
      <Header />
      <div className="dashboard">
        <div className="leftStack">
          <ImportPanel
            runtime={runtime}
            onAnalyzeFiles={runFiles}
            onClear={clear}
            onExport={exportReport}
            busy={busy}
            caseLabel={caseLabel}
            analysisStatus={analysisStatus}
          elapsedMs={elapsedMs}
          lastAnalysisMs={lastAnalysisMs}
          error={error}
        />
          <CandidateEvidencePanel payload={payload} selectedCandidateId={selectedCandidateId || defaultCandidateId(payload.result)} />
        </div>
        <div className="rightStack">
          <ViewerPanel
            payload={payload}
            selectedCandidateId={selectedCandidateId || defaultCandidateId(payload.result)}
            onSelectCandidate={setSelectedCandidateId}
          />
          <EvidenceGrid payload={payload} selectedCandidateId={selectedCandidateId || defaultCandidateId(payload.result)} />
        </div>
      </div>
    </main>
  );
}

createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
