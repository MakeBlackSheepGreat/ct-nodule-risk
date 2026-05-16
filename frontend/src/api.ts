import type { AnalysisPayload, DemoCase, RuntimeInfo } from "./types";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, init);
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const body = (await response.json()) as { detail?: string };
      message = body.detail ?? message;
    } catch {
      // Keep the HTTP status text.
    }
    throw new Error(message);
  }
  return (await response.json()) as T;
}

export async function fetchRuntime(): Promise<RuntimeInfo> {
  const payload = await requestJson<{ runtime: RuntimeInfo }>("/api/health");
  return payload.runtime;
}

export async function fetchDemoCases(): Promise<{ cases: DemoCase[]; default_case_id: string }> {
  return requestJson<{ cases: DemoCase[]; default_case_id: string }>("/api/demo-cases");
}

export async function analyzeDemoCase(caseId: string): Promise<AnalysisPayload> {
  return requestJson<AnalysisPayload>(`/api/analyze/demo/${encodeURIComponent(caseId)}`, {
    method: "POST"
  });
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
