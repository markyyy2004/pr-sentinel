/**
 * TypeScript mirrors of the FastAPI payloads.
 *
 * Source of truth:
 *  - backend/app/api/schemas.py           (request/response models)
 *  - backend/app/models/schemas.py        (enums)
 *  - backend/app/services/diff_parser.py  (ParsedDiff / ParsedFile / ParsedHunk)
 *  - backend/app/services/grounding.py    (GroundingStats)
 *  - backend/app/services/review_pipeline.py + llm_reviewer.py (telemetry)
 *
 * JSON notes: Python `set[int]` serialises as an array, and `dict[int, ...]`
 * keys arrive as strings. Datetimes are ISO-8601 strings (UTC).
 */

// ---------------------------------------------------------------- enums

export const CATEGORIES = ["bug", "security", "missing_test", "maintainability"] as const;
export type Category = (typeof CATEGORIES)[number];

export const SEVERITIES = ["critical", "high", "medium", "low"] as const;
export type Severity = (typeof SEVERITIES)[number];

export const SOURCES = ["static", "llm", "hybrid"] as const;
export type Source = (typeof SOURCES)[number];

export type Verdict = "APPROVE" | "COMMENT" | "REQUEST_CHANGES";
export type FeedbackVerdict = "helpful" | "false_positive";
export type FileStatus = "added" | "modified" | "deleted" | "renamed";
export type SkipReason = "binary" | "lockfile" | "generated";

// ------------------------------------------------------------- requests

export interface AnalyzeRequest {
  raw_diff?: string | null;
  title?: string | null;
  source_files?: Record<string, string> | null;
  pr_url?: string | null;
  enable_static?: boolean;
  enable_grounding?: boolean;
}

export interface FeedbackRequest {
  verdict: FeedbackVerdict;
  note?: string | null;
}

// ------------------------------------------------------------ responses

export interface FeedbackRead {
  id: number;
  finding_id: number;
  verdict: FeedbackVerdict;
  note: string | null;
  created_at: string;
  updated_at: string;
}

export interface FindingRead {
  id: number;
  file_path: string;
  line_start: number;
  line_end: number;
  category: Category;
  severity: Severity;
  confidence: number;
  title: string;
  explanation: string;
  suggested_fix: string;
  source: Source;
  feedback: FeedbackRead | null;
}

export interface RunMetadata {
  id: number;
  title: string | null;
  repo_name: string | null;
  pr_number: number | null;
  pr_url: string | null;
  status: string;
  verdict: Verdict;
  created_at: string;
}

export interface GroundingStats {
  raw_static_count: number;
  raw_llm_count: number;
  dropped_ungrounded_count: number;
  deduped_count: number;
  dropped_low_confidence_count: number;
  capped_count: number;
  final_count: number;
  grounding_enabled: boolean;
}

export interface PassTelemetry {
  name: string;
  input_tokens: number;
  output_tokens: number;
  latency_ms: number;
  attempts: number;
  rate_limit_retries?: number;
  findings: number;
  error: string | null;
}

export interface PipelineTelemetry {
  model: string;
  input_tokens: number;
  output_tokens: number;
  latency_ms: number;
  stage_latency_ms: Record<string, number>;
  passes: PassTelemetry[];
  errors: Record<string, string>;
  enable_static: boolean;
  enable_grounding: boolean;
  files_reviewed: number;
  files_skipped: number;
  grounding: GroundingStats;
}

export interface ParsedHunk {
  source_start: number;
  source_length: number;
  target_start: number;
  target_length: number;
  section_header: string;
  /** Line-numbered hunk body: `L42: + code`, `   : - code`, `     \No newline…`. */
  text: string;
  added_lines: number[];
  /** Old-file line numbers removed by this hunk. */
  removed_lines: number[];
  /** New-file line number (string key) -> content, for every added/context line. */
  target_lines: Record<string, string>;
}

export interface ParsedFile {
  file_path: string;
  old_path: string | null;
  status: FileStatus;
  hunks: ParsedHunk[];
  valid_new_lines: number[];
  line_to_position: Record<string, number>;
}

export interface SkippedFile {
  file_path: string;
  reason: SkipReason;
}

export interface ParsedDiff {
  files: ParsedFile[];
  skipped: SkippedFile[];
}

export interface ReviewDetail {
  run: RunMetadata;
  verdict: Verdict;
  findings: FindingRead[];
  grounding_stats: GroundingStats;
  telemetry: PipelineTelemetry;
  raw_diff: string;
  diff: ParsedDiff;
}

export interface ReviewSummary extends RunMetadata {
  finding_count: number;
  severity_counts: Partial<Record<Severity, number>>;
  category_counts: Partial<Record<Category, number>>;
  model: string;
  latency_ms: number;
}

export interface ReviewList {
  items: ReviewSummary[];
  total: number;
  page: number;
  page_size: number;
}

export interface FeedbackStats {
  total: number;
  helpful: number;
  false_positive: number;
  helpful_rate: number | null;
  false_positive_rate: number | null;
}

export interface StatsResponse {
  total_reviews: number;
  total_findings: number;
  verdicts: Partial<Record<Verdict, number>>;
  findings_by_category: Partial<Record<Category, number>>;
  findings_by_source: Partial<Record<Source, number>>;
  findings_by_severity: Partial<Record<Severity, number>>;
  feedback: FeedbackStats;
}
