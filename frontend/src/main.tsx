import React, { useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  analyzeDemoCase,
  analyzeDicomFiles,
  fetchDemoCases,
  fetchRuntime,
  reportDownloadUrl
} from "./api";
import type { AnalysisPayload, AnalysisResult, CandidateResult, DemoCase, RuntimeInfo } from "./types";
import "./styles.css";

type LayerKey = "mask" | "heatmap" | "reconstruction";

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

const emptyPayload: AnalysisPayload = {
  result: {
    status: "invalid_input",
    risk_category: "unavailable",
    warnings: [{ code: "no_file", message: "请上传 DICOM 或点击开始分析加载默认示例。", blocking: true }],
    candidate_results: [],
    timing_ms: {}
  },
  visuals: {},
  report_available: false
};

function pct(value?: number | null): string {
  return value === undefined || value === null ? "暂无" : `${(value * 100).toFixed(1)}%`;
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

function centerText(candidate: CandidateResult): string {
  return candidate.center_zyx?.join(", ") ?? "暂无";
}

function sliceLabels(result: AnalysisResult): string[] {
  const series = result.series_summary ?? {};
  const sliceCount = Number(series.slice_count ?? 0);
  const z = primaryCandidate(result).center_zyx?.[0];
  if (!sliceCount || z === undefined) return [];
  const center = Math.max(1, Math.min(sliceCount, Math.round(Number(z))));
  const start = Math.max(1, Math.min(center - 2, Math.max(1, sliceCount - 4)));
  return Array.from({ length: Math.min(5, sliceCount - start + 1) }, (_, index) => String(start + index));
}

function Header({ runtime }: { runtime: RuntimeInfo | null }) {
  return (
    <header className="topbar">
      <div className="logoMark" aria-hidden="true">
        <span />
      </div>
      <div className="titleBlock">
        <h1>基于胸部 CT 的肺结节智能分类与可解释性风险分级系统</h1>
        <p>React + TypeScript 前端 / Python 推理 API / 2.5D ConvNeXt 主线模型</p>
      </div>
      <div className="topMeta">
        <div className="metaCard">
          <b>模型</b>
          <span>{runtime?.model_version ?? "加载中"}</span>
        </div>
        <div className="metaCard">
          <b>阈值</b>
          <span>{runtime ? runtime.threshold.toFixed(3) : "--"}</span>
        </div>
        <div className="safeBadge">研究演示</div>
        <div className="safeBadge">非临床诊断</div>
      </div>
    </header>
  );
}

function ImportPanel({
  runtime,
  cases,
  selectedCase,
  onSelectedCase,
  onAnalyzeDemo,
  onAnalyzeFiles,
  onClear,
  onExport,
  busy,
  caseLabel
}: {
  runtime: RuntimeInfo | null;
  cases: DemoCase[];
  selectedCase: string;
  onSelectedCase: (caseId: string) => void;
  onAnalyzeDemo: () => void;
  onAnalyzeFiles: (files: FileList | File[]) => void;
  onClear: () => void;
  onExport: () => void;
  busy: boolean;
  caseLabel: string;
}) {
  const singleRef = useRef<HTMLInputElement | null>(null);
  const folderRef = useRef<HTMLInputElement | null>(null);
  const directoryProps = { webkitdirectory: "", directory: "" } as Record<string, string>;
  return (
    <section className="panel inputPanel">
      <div className="panelTitle">
        <span>1</span>
        <b>数据导入与模型设置</b>
        <i>状态</i>
      </div>
      <div className="modeStatus">
        <span className="active">单例分析（启用）</span>
        <span className="disabled" aria-disabled="true">
          批量分析（未启用）
        </span>
      </div>
      <div className="uploadBox">
        <strong>上传 DICOM 文件或文件夹</strong>
        <span>单文件和文件夹都会进入后端 DICOM 序列解析</span>
        <small>前端只传输文件，候选定位与风险分级由 Python API 执行</small>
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
      <label className="fieldLine">
        <span>默认示例</span>
        <select value={selectedCase} onChange={(event) => onSelectedCase(event.target.value)} disabled={busy}>
          {cases.map((item) => (
            <option key={item.case_id} value={item.case_id}>
              {item.label}
            </option>
          ))}
        </select>
      </label>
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
      <div className="primaryActions">
        <button className="primary" type="button" onClick={onAnalyzeDemo} disabled={busy || !selectedCase}>
          {busy ? "分析中..." : "▶ 开始分析"}
        </button>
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

function ResultPanel({ payload }: { payload: AnalysisPayload }) {
  const result = payload.result;
  const probability = result.risk_probability ?? null;
  const benign = probability === null ? null : 1 - probability;
  const category = result.risk_category ?? "unavailable";
  return (
    <section className="analysisCard">
      <div className="panelTitle">
        <span>2</span>
        <b>分析结果与风险评估</b>
        <i>只读</i>
      </div>
      <div className="riskGrid">
        <div className="riskCircle">
          <h3>恶性风险概率</h3>
          <div className="donut danger" style={{ "--value": `${(probability ?? 0) * 100}` } as React.CSSProperties}>
            {pct(probability)}
          </div>
        </div>
        <div className="riskCircle">
          <h3>良性概率</h3>
          <div className="donut safe" style={{ "--value": `${(benign ?? 0) * 100}` } as React.CSSProperties}>
            {pct(benign)}
          </div>
        </div>
        <div className={`riskGrade ${riskClass(category)}`}>
          <h3>最终风险分级</h3>
          <strong>{RISK_LABELS[category] ?? category}</strong>
          <span>模型置信度：{result.confidence === undefined || result.confidence === null ? "--" : result.confidence.toFixed(2)}</span>
        </div>
      </div>
      <ul className="resultMeta">
        <li>状态：{STATUS_LABELS[result.status ?? ""] ?? result.status ?? "等待输入"}</li>
        <li>候选数：{result.candidate_count ?? "暂无"}</li>
        <li>主候选：{result.primary_candidate_id ?? "暂无"}</li>
        <li>耗时：{result.timing_ms?.total ? `${(result.timing_ms.total / 1000).toFixed(2)} s` : "--"}</li>
      </ul>
    </section>
  );
}

function ViewerPanel({
  payload,
  layers,
  onToggleLayer
}: {
  payload: AnalysisPayload;
  layers: Record<LayerKey, boolean>;
  onToggleLayer: (layer: LayerKey) => void;
}) {
  const result = payload.result;
  const candidate = primaryCandidate(result);
  const labels = sliceLabels(result);
  const activeZ = candidate.center_zyx?.[0] === undefined ? "" : String(Math.round(Number(candidate.center_zyx[0])));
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
          <span>窗宽 1500 / 窗位 -600</span>
          <span>定位标记已融合主图</span>
        </div>
      </div>
      <div className="viewerGrid">
        <div className="sliceRail">
          <b>切片位置</b>
          {labels.length ? (
            labels.map((label) => (
              <div className={`sliceThumb ${label === activeZ ? "active" : ""}`} key={label} aria-disabled="true">
                {payload.visuals.main ? <img src={payload.visuals.main} alt={`slice ${label}`} /> : null}
                <span>{label}</span>
              </div>
            ))
          ) : (
            <div className="emptySlice">暂无切片</div>
          )}
        </div>
        <div className="ctFrame">
          {payload.visuals.main ? <img src={payload.visuals.main} alt="主候选 CT 定位图" /> : <div>暂无主候选图</div>}
          <div className="viewerNote">
            <strong>主候选 {candidate.candidate_id ?? result.primary_candidate_id ?? "暂无"}</strong>
            <span>中心 z,y,x：{centerText(candidate)} · 恶性概率：{pct(candidate.risk_probability)}</span>
          </div>
          <div className="orientation" aria-hidden="true">
            <span className="a">A</span>
            <span className="p">P</span>
            <span className="r">R</span>
            <span className="l">L</span>
            <em>{activeZ && sliceCount ? `${activeZ} / ${sliceCount}` : "-- / --"}</em>
          </div>
        </div>
        <aside className="toolPanel">
          <div className="toolCard">
            <b>阅片工具</b>
            <p aria-disabled="true">放大、平移、测量、全屏等专业阅片工具未启用。本页只展示后端生成的候选证据。</p>
          </div>
          <div className="toolCard">
            <b>证据图层显示</b>
            <label>
              <input type="checkbox" checked={layers.mask} onChange={() => onToggleLayer("mask")} />
              ROI 分割
            </label>
            <label>
              <input type="checkbox" checked={layers.heatmap} onChange={() => onToggleLayer("heatmap")} />
              Grad-CAM 热力图
            </label>
            <label>
              <input type="checkbox" checked={layers.reconstruction} onChange={() => onToggleLayer("reconstruction")} />
              三维占位图
            </label>
          </div>
        </aside>
      </div>
      <div className="seriesLine">
        切片 {sliceCount || "暂无"} · 候选 {result.candidate_count ?? "暂无"} · 候选方法{" "}
        {String(result.series_summary?.candidate_method ?? "暂无")}
      </div>
    </section>
  );
}

function EvidenceGrid({ payload, layers }: { payload: AnalysisPayload; layers: Record<LayerKey, boolean> }) {
  return (
    <section className="evidenceGrid">
      {layers.mask ? (
        <EvidenceCard title="结节分割结果" image={payload.visuals.mask} empty="ROI 分割图不可用" />
      ) : null}
      {layers.heatmap ? (
        <EvidenceCard title="Grad-CAM 热力图" image={payload.visuals.heatmap} empty="Grad-CAM 热力图不可用" />
      ) : null}
      {layers.reconstruction ? <ReconstructionCard active={Boolean(primaryCandidate(payload.result).candidate_id)} /> : null}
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

function ReconstructionCard({ active }: { active: boolean }) {
  return (
    <div className="evidenceCard">
      <h3>三维重建视图 <small>占位</small></h3>
      <div className="lungScene">
        <span className="lung left" />
        <span className="lung right">{active ? <i /> : null}</span>
        <b />
      </div>
    </div>
  );
}

function BottomEvidence({ payload }: { payload: AnalysisPayload }) {
  const result = payload.result;
  const candidate = primaryCandidate(result);
  const factors = [
    ["分类恶性概率", result.risk_probability ?? 0],
    ["候选定位置信", candidate.candidate_confidence ?? 0],
    ["ROI mask 可用", payload.visuals.mask ? 1 : 0],
    ["Grad-CAM 可用", payload.visuals.heatmap ? 1 : 0],
    ["候选数量提示", Math.min(1, Number(result.candidate_count ?? 0) / 5)]
  ] as const;
  return (
    <section className="bottomGrid">
      <div className="bottomCard">
        <h3>模型关注区域指标 <small>仅供复核</small></h3>
        {factors.map(([label, value]) => (
          <div className="factorRow" key={label}>
            <span>{label}</span>
            <i>
              <b style={{ width: `${value * 100}%` }} />
            </i>
            <em>{value.toFixed(2)}</em>
          </div>
        ))}
      </div>
      <div className="bottomCard">
        <h3>模型输出（概率分布）</h3>
        <div className="probabilitySplit">
          <div className="smallDonut" style={{ "--value": `${(result.risk_probability ?? 0) * 100}` } as React.CSSProperties} />
          <div>
            <p>恶性：{pct(result.risk_probability)}</p>
            <p>良性：{pct(result.risk_probability == null ? null : 1 - result.risk_probability)}</p>
          </div>
        </div>
      </div>
      <div className="bottomCard">
        <h3>推理日志</h3>
        <ul className="logList">
          <li>DICOM 输入：{result.status ? "已处理" : "等待"}</li>
          <li>候选定位：{result.candidate_count ? `${result.candidate_count} 个候选` : "暂无"}</li>
          <li>模型推理：{STATUS_LABELS[result.status ?? ""] ?? "等待"}</li>
          <li>报告：{payload.report_available ? "可导出" : "暂无"}</li>
        </ul>
      </div>
    </section>
  );
}

function CandidateDetails({ payload }: { payload: AnalysisPayload }) {
  const candidates = payload.result.candidate_results ?? [];
  return (
    <details className="candidateDetails">
      <summary>候选详情与影像概览</summary>
      <table>
        <thead>
          <tr>
            <th>候选</th>
            <th>中心 z,y,x</th>
            <th>恶性概率</th>
            <th>风险</th>
          </tr>
        </thead>
        <tbody>
          {candidates.length ? (
            candidates.map((item) => (
              <tr key={item.candidate_id}>
                <td>{item.candidate_id}</td>
                <td>{centerText(item)}</td>
                <td>{pct(item.risk_probability)}</td>
                <td>{RISK_LABELS[item.risk_category ?? ""] ?? item.risk_category ?? "暂无"}</td>
              </tr>
            ))
          ) : (
            <tr>
              <td colSpan={4}>暂无候选病灶</td>
            </tr>
          )}
        </tbody>
      </table>
    </details>
  );
}

function App() {
  const [runtime, setRuntime] = useState<RuntimeInfo | null>(null);
  const [cases, setCases] = useState<DemoCase[]>([]);
  const [selectedCase, setSelectedCase] = useState("");
  const [payload, setPayload] = useState<AnalysisPayload>(emptyPayload);
  const [caseLabel, setCaseLabel] = useState("未选择 DICOM 输入");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [layers, setLayers] = useState<Record<LayerKey, boolean>>({
    mask: true,
    heatmap: true,
    reconstruction: true
  });

  useEffect(() => {
    Promise.all([fetchRuntime(), fetchDemoCases()])
      .then(([runtimeInfo, casePayload]) => {
        setRuntime(runtimeInfo);
        setCases(casePayload.cases);
        const defaultCase = casePayload.default_case_id || casePayload.cases[0]?.case_id || "";
        setSelectedCase(defaultCase);
        const matched = casePayload.cases.find((item) => item.case_id === defaultCase);
        if (matched) setCaseLabel(matched.label);
      })
      .catch((err: unknown) => setError(err instanceof Error ? err.message : String(err)));
  }, []);

  const warningText = useMemo(() => {
    const warnings = payload.result.warnings ?? [];
    if (!warnings.length) return "候选定位和模型证据仍需人工复核。";
    return warnings.map((item) => item.message ?? item.code).join("；");
  }, [payload.result.warnings]);

  async function runDemo() {
    if (!selectedCase) return;
    setBusy(true);
    setError("");
    try {
      const result = await analyzeDemoCase(selectedCase);
      setPayload(result);
      setCaseLabel(cases.find((item) => item.case_id === selectedCase)?.label ?? selectedCase);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function runFiles(files: FileList | File[]) {
    setBusy(true);
    setError("");
    try {
      const result = await analyzeDicomFiles(files);
      setPayload(result);
      setCaseLabel(`用户上传 DICOM：${Array.from(files).length} 个文件`);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  function clear() {
    setPayload(emptyPayload);
    setCaseLabel("未选择 DICOM 输入");
    setError("");
  }

  function exportReport() {
    const url = reportDownloadUrl(payload.result.report_path);
    if (!url) {
      setError("暂无可导出的报告，请先完成一次分析。");
      return;
    }
    window.open(url, "_blank", "noopener,noreferrer");
  }

  function toggleLayer(layer: LayerKey) {
    setLayers((current) => ({ ...current, [layer]: !current[layer] }));
  }

  return (
    <main className="appShell">
      <Header runtime={runtime} />
      <div className="dashboard">
        <div className="leftStack">
          <ImportPanel
            runtime={runtime}
            cases={cases}
            selectedCase={selectedCase}
            onSelectedCase={setSelectedCase}
            onAnalyzeDemo={runDemo}
            onAnalyzeFiles={runFiles}
            onClear={clear}
            onExport={exportReport}
            busy={busy}
            caseLabel={caseLabel}
          />
          <ResultPanel payload={payload} />
          <div className="warningStrip">{error || warningText}</div>
          <div className="disclaimer">结果仅用于科研演示和方法验证，不构成临床诊断、治疗建议或正式 Lung-RADS 结论。</div>
        </div>
        <div className="rightStack">
          <ViewerPanel payload={payload} layers={layers} onToggleLayer={toggleLayer} />
          <EvidenceGrid payload={payload} layers={layers} />
          <BottomEvidence payload={payload} />
          <CandidateDetails payload={payload} />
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
