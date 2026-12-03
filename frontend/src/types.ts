export interface RegionKPI {
  region_id: number;
  region_name: string;
  country_code: string;
  gross_sales: number;
  return_value: number;
  net_revenue: number;
  return_rate: number;
  transaction_count: number;
}

export interface MonthKPI {
  month: string;
  gross_sales: number;
  return_value: number;
  net_revenue: number;
  return_rate: number;
  transaction_count: number;
}

export interface AnalyticsSummary {
  gross_sales: number;
  return_value: number;
  net_revenue: number;
  return_rate: number;
  transaction_count: number;
  by_region: RegionKPI[];
  by_month: MonthKPI[];
}

export interface QualityCheckResult {
  check_name: string;
  category: string;
  status: "pass" | "warn" | "fail";
  passed: boolean;
  severity: "info" | "low" | "medium" | "high" | "critical";
  issue_count: number;
  affected_rate: number;
  summary: string;
  details: Record<string, unknown>;
  sample_records: Record<string, unknown>[];
}

export interface QualityReport {
  overall_status: "healthy" | "warning" | "critical";
  health_score: number;
  total_checks: number;
  failed_checks: number;
  total_issues: number;
  checks: QualityCheckResult[];
  generated_at: string;
}

export interface ExecutionTraceStep {
  agent: string;
  outcome: string;
  timestamp: string;
  details: Record<string, unknown>;
}

export interface ChartSeries {
  name: string;
  data: number[];
}

export interface ChartData {
  chart_type?: string;
  title?: string;
  labels?: string[];
  series?: ChartSeries[];
  table?: Record<string, unknown>[];
}

export interface AskRequestPayload {
  question: string;
  require_approval: boolean;
  reviewer: string | null;
}

export interface AskResponse {
  status: "completed" | "pending_approval" | "rejected" | "blocked" | "error";
  question: string;
  mode: "sql" | "quality" | "analytics";
  answer: string;
  executive_summary: string;
  sql: string | null;
  safe_sql: string | null;
  columns: string[];
  rows: Record<string, unknown>[];
  row_count: number;
  analysis_summary: Record<string, unknown>;
  chart_data: ChartData;
  quality_report: QualityReport | null;
  kpis_summary: AnalyticsSummary | null;
  approval_id: string | null;
  approval_status: "pending" | "approved" | "rejected" | null;
  approval_reason: string;
  warnings: string[];
  error: string | null;
  execution_trace: ExecutionTraceStep[];
}

export interface AuditLogEntry {
  timestamp: string;
  action: "created" | "approved" | "rejected" | "executed";
  actor: string | null;
  note: string | null;
  details: Record<string, unknown>;
}

export interface ApprovalRecord {
  id: string;
  status: "pending" | "approved" | "rejected";
  question: string;
  sql: string;
  reason: string;
  created_at: string;
  resolved_at: string | null;
  reviewer: string | null;
  note: string | null;
  audit_log: AuditLogEntry[];
  execution_result?: AskResponse | null;
}

export interface ApprovalsListResponse {
  count: number;
  approvals: ApprovalRecord[];
}
