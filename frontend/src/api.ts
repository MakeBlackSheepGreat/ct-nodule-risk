import type { AnalysisPayload, RuntimeInfo } from "./types";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

function readableApiError(message: string): string {
  const text = message.trim();
  if (!text) return "请求失败，请检查后端服务是否正常运行。";
  if (/failed to fetch|networkerror|load failed/i.test(text)) {
    return "无法连接后端服务，请确认后端已经启动。";
  }
  if (/no dicom files uploaded/i.test(text)) {
    return "没有收到 DICOM 文件，请先选择文件或文件夹。";
  }
  if (/report not found/i.test(text)) {
    return "报告文件不存在或路径无效。";
  }
  if (/no readable dicom files/i.test(text)) {
    return "没有读取到可用于序列分析的 DICOM 切片。";
  }
  if (/dicom/i.test(text) && /failed|error|invalid|unsupported/i.test(text)) {
    return `DICOM 序列分析失败：${text}`;
  }
  return text;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, init);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new Error(readableApiError(message));
  }
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const body = (await response.json()) as { detail?: string };
      message = body.detail ?? message;
    } catch {
      // Keep the HTTP status text.
    }
    throw new Error(readableApiError(message));
  }
  return (await response.json()) as T;
}

export async function fetchRuntime(): Promise<RuntimeInfo> {
  const payload = await requestJson<{ runtime: RuntimeInfo }>("/api/health");
  return payload.runtime;
}

export async function analyzeDicomFiles(files: FileList | File[]): Promise<AnalysisPayload> {
  const formData = new FormData();
  Array.from(files).forEach((file) => {
    const relativePath = (file as File & { webkitRelativePath?: string }).webkitRelativePath;
    formData.append("files", file, relativePath || file.name);
  });
  return requestJson<AnalysisPayload>("/api/analyze/dicom", {
    method: "POST",
    body: formData
  });
}

export function reportDownloadUrl(path?: string): string | null {
  if (!path) return null;
  return `${API_BASE}/api/report?path=${encodeURIComponent(path)}`;
}
