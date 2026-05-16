export type RuntimeInfo = {
  model_version: string;
  threshold: number;
  input_channels: number;
  model_members: number;
  mask_channel_enabled: boolean;
  segmentation_enabled: boolean;
  gradcam_enabled: boolean;
  classification_note: string;
};

export type DemoCase = {
  case_id: string;
  label: string;
  input_path: string;
};

export type WarningItem = {
  code: string;
  message?: string;
  blocking?: boolean;
};

export type CandidateResult = {
  candidate_id?: string;
  risk_probability?: number;
  risk_category?: string;
  confidence?: number;
  candidate_confidence?: number;
  center_zyx?: number[];
  bbox_zyx?: number[];
  preview_path?: string;
  mask_preview_path?: string;
  segmentation_preview_path?: string | null;
  heatmap_preview_path?: string | null;
};

export type AnalysisResult = {
  status?: string;
  case_id?: string;
  model_version?: string;
  risk_probability?: number | null;
  risk_category?: string;
  confidence?: number | null;
  threshold?: number;
  candidate_count?: number;
  primary_candidate_id?: string;
  primary_preview_path?: string;
  report_path?: string;
  warnings?: WarningItem[];
  timing_ms?: Record<string, number>;
  resource_summary?: Record<string, unknown>;
  series_summary?: Record<string, unknown>;
  quantification?: Record<string, unknown>;
  candidate_results?: CandidateResult[];
};

export type AnalysisPayload = {
  result: AnalysisResult;
  visuals: {
    main?: string | null;
    mask?: string | null;
    heatmap?: string | null;
  };
  report_available: boolean;
};
