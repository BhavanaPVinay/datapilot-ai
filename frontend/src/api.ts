import type {
  AnalyticsSummary,
  ApprovalRecord,
  ApprovalsListResponse,
  AskRequestPayload,
  AskResponse,
  QualityReport,
} from "./types";

export const API_BASE_URL: string =
  import.meta.env.VITE_API_URL || "http://localhost:8000";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });

  if (!response.ok) {
    let message = `Request failed with status ${response.status}`;
    try {
      const errBody = (await response.json()) as { detail?: string };
      if (errBody?.detail) {
        message = errBody.detail;
      }
    } catch {
      // Ignore JSON parse failure and keep default HTTP error message
    }
    throw new Error(message);
  }

  return (await response.json()) as T;
}

export function fetchHealth(): Promise<{ status: string; service: string }> {
  return requestJson<{ status: string; service: string }>("/health");
}

export function fetchAnalyticsSummary(): Promise<AnalyticsSummary> {
  return requestJson<AnalyticsSummary>("/analytics/summary");
}

export function fetchQualityReport(): Promise<QualityReport> {
  return requestJson<QualityReport>("/quality/report");
}

export function askDataPilot(payload: AskRequestPayload): Promise<AskResponse> {
  return requestJson<AskResponse>("/ask", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchApprovals(
  status?: "pending" | "approved" | "rejected"
): Promise<ApprovalsListResponse> {
  const query = status ? `?status=${encodeURIComponent(status)}` : "";
  return requestJson<ApprovalsListResponse>(`/approvals${query}`);
}

export function approveRequest(
  approvalId: string,
  reviewer: string,
  note: string
): Promise<ApprovalRecord> {
  return requestJson<ApprovalRecord>(`/approvals/${approvalId}/approve`, {
    method: "POST",
    body: JSON.stringify({
      reviewer: reviewer.trim() || "lead_analyst",
      note: note.trim() || null,
      execute: true,
    }),
  });
}

export function rejectRequest(
  approvalId: string,
  reviewer: string,
  note: string
): Promise<ApprovalRecord> {
  return requestJson<ApprovalRecord>(`/approvals/${approvalId}/reject`, {
    method: "POST",
    body: JSON.stringify({
      reviewer: reviewer.trim() || "lead_analyst",
      note: note.trim() || null,
    }),
  });
}
