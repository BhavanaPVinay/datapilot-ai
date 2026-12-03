import { FormEvent, useCallback, useEffect, useMemo, useState } from "react";
import {
  API_BASE_URL,
  approveRequest,
  askDataPilot,
  fetchAnalyticsSummary,
  fetchApprovals,
  fetchHealth,
  fetchQualityReport,
  rejectRequest,
} from "./api";
import type {
  AnalyticsSummary,
  ApprovalRecord,
  AskResponse,
  QualityReport,
} from "./types";

type ActiveTab = "all" | "kpi" | "ask" | "quality" | "approvals";

const SAMPLE_QUESTIONS: Array<{ label: string; question: string }> = [
  { label: "Show revenue by region", question: "Show revenue by region" },
  {
    label: "Which products have the highest returns?",
    question: "Which products have the highest returns?",
  },
  {
    label: "Analyze monthly sales trend",
    question: "Analyze monthly sales trend",
  },
  {
    label: "Show SMB customer segment orders",
    question: "Show SMB customer segment orders",
  },
];

function formatCurrency(value: number): string {
  return new Intl.NumberFormat("en-GB", {
    style: "currency",
    currency: "GBP",
    maximumFractionDigits: 2,
  }).format(value);
}

function formatNumber(value: number): string {
  return new Intl.NumberFormat("en-GB").format(value);
}

function formatPercent(ratio: number): string {
  return `${(ratio * 100).toFixed(2)}%`;
}

function statusPillClass(status: string): string {
  const s = status.toLowerCase();
  if (s === "pass" || s === "healthy" || s === "completed" || s === "approved") {
    return "pill ok";
  }
  if (s === "warn" || s === "warning" || s === "pending" || s === "pending_approval") {
    return "pill warn";
  }
  if (s === "fail" || s === "critical" || s === "blocked" || s === "rejected" || s === "error") {
    return "pill fail";
  }
  return "pill info";
}

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("all");
  const [apiOnline, setApiOnline] = useState<boolean>(false);
  const [loadingDashboard, setLoadingDashboard] = useState<boolean>(true);
  const [dashboardError, setDashboardError] = useState<string | null>(null);

  const [kpis, setKpis] = useState<AnalyticsSummary | null>(null);
  const [quality, setQuality] = useState<QualityReport | null>(null);
  const [approvals, setApprovals] = useState<ApprovalRecord[]>([]);
  const [approvalFilter, setApprovalFilter] = useState<
    "all" | "pending" | "approved" | "rejected"
  >("all");

  // Ask DataPilot state
  const [question, setQuestion] = useState<string>("Show revenue by region");
  const [requireApproval, setRequireApproval] = useState<boolean>(false);
  const [requester, setRequester] = useState<string>("analyst_ui");
  const [asking, setAsking] = useState<boolean>(false);
  const [askError, setAskError] = useState<string | null>(null);
  const [askResult, setAskResult] = useState<AskResponse | null>(null);

  // Approval Queue per-item state
  const [reviewerName, setReviewerName] = useState<string>("lead_reviewer");
  const [reviewNotes, setReviewNotes] = useState<Record<string, string>>({});
  const [resolvingId, setResolvingId] = useState<string | null>(null);
  const [approvalError, setApprovalError] = useState<string | null>(null);

  const loadDashboardData = useCallback(async () => {
    setLoadingDashboard(true);
    setDashboardError(null);
    try {
      const [healthRes, kpiRes, qualityRes, approvalsRes] = await Promise.all([
        fetchHealth(),
        fetchAnalyticsSummary(),
        fetchQualityReport(),
        fetchApprovals(),
      ]);
      setApiOnline(healthRes.status === "ok");
      setKpis(kpiRes);
      setQuality(qualityRes);
      setApprovals(approvalsRes.approvals);
    } catch (err) {
      setApiOnline(false);
      setDashboardError(
        err instanceof Error
          ? err.message
          : "Unable to connect to DataPilot AI API."
      );
    } finally {
      setLoadingDashboard(false);
    }
  }, []);

  useEffect(() => {
    void loadDashboardData();
  }, [loadDashboardData]);

  const refreshApprovals = useCallback(async () => {
    try {
      const res = await fetchApprovals();
      setApprovals(res.approvals);
    } catch (err) {
      setApprovalError(
        err instanceof Error ? err.message : "Failed to refresh approvals."
      );
    }
  }, []);

  const handleAskSubmit = async (
    event?: FormEvent,
    overrideQuestion?: string
  ) => {
    event?.preventDefault();
    const targetQuestion = (overrideQuestion ?? question).trim();
    if (!targetQuestion) {
      setAskError("Please enter a natural-language question.");
      return;
    }

    setAsking(true);
    setAskError(null);
    try {
      const res = await askDataPilot({
        question: targetQuestion,
        require_approval: requireApproval,
        reviewer: requester.trim() || null,
      });
      setAskResult(res);
      if (res.status === "pending_approval") {
        await refreshApprovals();
      }
    } catch (err) {
      setAskError(err instanceof Error ? err.message : "Failed to run /ask.");
    } finally {
      setAsking(false);
    }
  };

  const handleApprovalAction = async (
    approvalId: string,
    action: "approve" | "reject"
  ) => {
    setResolvingId(approvalId);
    setApprovalError(null);
    const note = reviewNotes[approvalId] ?? "";
    try {
      const updated =
        action === "approve"
          ? await approveRequest(approvalId, reviewerName, note)
          : await rejectRequest(approvalId, reviewerName, note);

      setApprovals((prev) =>
        prev.map((item) => (item.id === approvalId ? updated : item))
      );

      if (action === "approve" && updated.execution_result) {
        setAskResult(updated.execution_result);
      }
    } catch (err) {
      setApprovalError(
        err instanceof Error ? err.message : `Failed to ${action} request.`
      );
    } finally {
      setResolvingId(null);
    }
  };

  const pendingCount = useMemo(
    () => approvals.filter((a) => a.status === "pending").length,
    [approvals]
  );

  const filteredApprovals = useMemo(() => {
    if (approvalFilter === "all") return approvals;
    return approvals.filter((a) => a.status === approvalFilter);
  }, [approvals, approvalFilter]);

  const maxRegionRevenue = useMemo(() => {
    if (!kpis?.by_region.length) return 1;
    return Math.max(...kpis.by_region.map((r) => r.net_revenue), 1);
  }, [kpis]);

  const maxMonthRevenue = useMemo(() => {
    if (!kpis?.by_month.length) return 1;
    return Math.max(...kpis.by_month.map((m) => m.net_revenue), 1);
  }, [kpis]);

  const showPanel = (panel: Exclude<ActiveTab, "all">) =>
    activeTab === "all" || activeTab === panel;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-mark">DP</div>
            <div>
              <h1>DataPilot AI</h1>
              <p>
                Autonomous AI Data Analyst &amp; Data Quality Engineering Platform
              </p>
            </div>
          </div>

          <div className="topbar-actions">
            <span className="status-chip" title={`API: ${API_BASE_URL}`}>
              <span
                className={`status-dot ${apiOnline ? "" : "offline"}`}
              />
              {apiOnline ? "API Connected" : "API Offline"} ({API_BASE_URL})
            </span>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => void loadDashboardData()}
              disabled={loadingDashboard}
            >
              {loadingDashboard ? "Refreshing..." : "Refresh All"}
            </button>
          </div>
        </div>
      </header>

      <nav className="nav-tabs" aria-label="Dashboard Views">
        <div className="nav-tabs-inner">
          <button
            type="button"
            className={`tab-btn ${activeTab === "all" ? "active" : ""}`}
            onClick={() => setActiveTab("all")}
          >
            All Panels
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "kpi" ? "active" : ""}`}
            onClick={() => setActiveTab("kpi")}
          >
            KPI Overview
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "ask" ? "active" : ""}`}
            onClick={() => setActiveTab("ask")}
          >
            Ask DataPilot
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "quality" ? "active" : ""}`}
            onClick={() => setActiveTab("quality")}
          >
            Data Quality &amp; Anomalies
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "approvals" ? "active" : ""}`}
            onClick={() => setActiveTab("approvals")}
          >
            Approval Queue
            {pendingCount > 0 && (
              <span className="badge-count">{pendingCount}</span>
            )}
          </button>
        </div>
      </nav>

      <main className="main-content">
        {dashboardError && (
          <div className="error-banner">
            <strong>Backend Connection Error:</strong> {dashboardError}. Make
            sure FastAPI is running at <code>{API_BASE_URL}</code>.
          </div>
        )}

        {/* 1. KPI Overview */}
        {showPanel("kpi") && (
          <section className="panel" aria-labelledby="kpi-heading">
            <div className="panel-header">
              <div>
                <h2 id="kpi-heading">KPI Overview</h2>
                <p className="panel-subtitle">
                  Live business metrics computed from{" "}
                  <code>GET /analytics/summary</code>
                </p>
              </div>
            </div>

            {!kpis ? (
              <p className="muted">
                {loadingDashboard
                  ? "Loading KPI summary..."
                  : "No KPI summary available."}
              </p>
            ) : (
              <>
                <div className="kpi-grid">
                  <div className="kpi-card">
                    <div className="kpi-label">Gross Sales</div>
                    <div className="kpi-value">
                      {formatCurrency(kpis.gross_sales)}
                    </div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Net Revenue</div>
                    <div className="kpi-value">
                      {formatCurrency(kpis.net_revenue)}
                    </div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Return Value</div>
                    <div className="kpi-value">
                      {formatCurrency(kpis.return_value)}
                    </div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Return Rate</div>
                    <div className="kpi-value">
                      {formatPercent(kpis.return_rate)}
                    </div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Transactions</div>
                    <div className="kpi-value">
                      {formatNumber(kpis.transaction_count)}
                    </div>
                  </div>
                </div>

                <div className="split-grid">
                  <div className="subcard">
                    <h3>Regional Net Revenue Breakdown</h3>
                    {kpis.by_region.map((reg) => {
                      const pct = Math.max(
                        4,
                        Math.round((reg.net_revenue / maxRegionRevenue) * 100)
                      );
                      return (
                        <div key={reg.region_id} className="bar-row">
                          <span className="bar-label" title={reg.region_name}>
                            {reg.region_name} ({reg.country_code})
                          </span>
                          <div className="bar-track">
                            <div
                              className="bar-fill"
                              style={{ width: `${pct}%` }}
                            />
                          </div>
                          <span className="bar-val">
                            {formatCurrency(reg.net_revenue)}
                          </span>
                        </div>
                      );
                    })}
                  </div>

                  <div className="subcard">
                    <h3>Monthly Net Revenue Trend</h3>
                    {kpis.by_month.map((m) => {
                      const pct = Math.max(
                        4,
                        Math.round((m.net_revenue / maxMonthRevenue) * 100)
                      );
                      return (
                        <div key={m.month} className="bar-row">
                          <span className="bar-label">
                            {m.month} ({formatPercent(m.return_rate)} ret)
                          </span>
                          <div className="bar-track">
                            <div
                              className="bar-fill ok"
                              style={{ width: `${pct}%` }}
                            />
                          </div>
                          <span className="bar-val">
                            {formatCurrency(m.net_revenue)}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </>
            )}
          </section>
        )}

        {/* 2. Ask DataPilot */}
        {showPanel("ask") && (
          <section className="panel" aria-labelledby="ask-heading">
            <div className="panel-header">
              <div>
                <h2 id="ask-heading">Ask DataPilot</h2>
                <p className="panel-subtitle">
                  LangGraph multi-agent SQL, quality, and approval workflow via{" "}
                  <code>POST /ask</code>
                </p>
              </div>
            </div>

            <div className="sample-row">
              {SAMPLE_QUESTIONS.map((sample) => (
                <button
                  key={sample.question}
                  type="button"
                  className="sample-chip"
                  onClick={() => {
                    setQuestion(sample.question);
                    void handleAskSubmit(undefined, sample.question);
                  }}
                >
                  {sample.label}
                </button>
              ))}
            </div>

            <form className="ask-form" onSubmit={(e) => void handleAskSubmit(e)}>
              <div className="ask-input-row">
                <input
                  type="text"
                  className="input"
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  placeholder="Ask a business or data quality question..."
                  aria-label="Natural language question"
                />
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={asking}
                >
                  {asking ? "Running Agents..." : "Ask DataPilot"}
                </button>
              </div>

              <div className="ask-options">
                <label className="checkbox-label">
                  <input
                    type="checkbox"
                    checked={requireApproval}
                    onChange={(e) => setRequireApproval(e.target.checked)}
                  />
                  Require Human Approval (<code>require_approval</code>)
                </label>

                <label className="checkbox-label">
                  Requester:
                  <input
                    type="text"
                    className="input"
                    style={{ maxWidth: "180px", padding: "0.3rem 0.55rem" }}
                    value={requester}
                    onChange={(e) => setRequester(e.target.value)}
                  />
                </label>
              </div>
            </form>

            {askError && (
              <div className="error-banner" style={{ marginTop: "0.9rem" }}>
                {askError}
              </div>
            )}

            {askResult && (
              <div className="answer-box">
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    flexWrap: "wrap",
                    gap: "0.5rem",
                  }}
                >
                  <div style={{ display: "flex", gap: "0.5rem", alignItems: "center" }}>
                    <span className={statusPillClass(askResult.status)}>
                      {askResult.status}
                    </span>
                    <span className="pill info">Mode: {askResult.mode}</span>
                    {askResult.approval_id && (
                      <span className="muted">
                        Approval ID: <code>{askResult.approval_id}</code>
                      </span>
                    )}
                  </div>
                  <span className="muted">
                    Rows returned: {askResult.row_count}
                  </span>
                </div>

                {askResult.status === "pending_approval" && (
                  <div className="notice-banner">
                    <strong>Human Approval Required:</strong>{" "}
                    {askResult.approval_reason ||
                      "Review and approve in the Human Approval Queue below."}
                  </div>
                )}

                <div>
                  <strong>Executive Answer:</strong>
                  <p style={{ margin: "0.3rem 0 0" }}>{askResult.answer}</p>
                </div>

                {(askResult.safe_sql || askResult.sql) && (
                  <div>
                    <div
                      className="muted"
                      style={{ fontWeight: 600, marginBottom: "0.3rem" }}
                    >
                      Validated SQL
                    </div>
                    <pre className="sql-pre">
                      {askResult.safe_sql ?? askResult.sql}
                    </pre>
                  </div>
                )}

                {askResult.rows.length > 0 && askResult.columns.length > 0 && (
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          {askResult.columns.map((col) => (
                            <th key={col}>{col}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {askResult.rows.slice(0, 25).map((row, idx) => (
                          <tr key={idx}>
                            {askResult.columns.map((col) => (
                              <td key={col}>
                                {row[col] === null || row[col] === undefined
                                  ? "—"
                                  : String(row[col])}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}

                {askResult.execution_trace.length > 0 && (
                  <div>
                    <div
                      className="muted"
                      style={{ fontWeight: 600, marginBottom: "0.35rem" }}
                    >
                      Agent Execution Trace
                    </div>
                    <div className="trace-list">
                      {askResult.execution_trace.map((step, i) => (
                        <div key={`${step.agent}-${i}`} className="trace-step">
                          <strong>{step.agent}</strong>: {step.outcome}
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </section>
        )}

        {/* 3. Data Quality & Anomalies */}
        {showPanel("quality") && (
          <section className="panel" aria-labelledby="quality-heading">
            <div className="panel-header">
              <div>
                <h2 id="quality-heading">Data Quality &amp; Anomalies</h2>
                <p className="panel-subtitle">
                  Deterministic completeness, integrity, and statistical anomaly
                  audit via <code>GET /quality/report</code>
                </p>
              </div>
              {quality && (
                <span className={statusPillClass(quality.overall_status)}>
                  {quality.overall_status}
                </span>
              )}
            </div>

            {!quality ? (
              <p className="muted">
                {loadingDashboard
                  ? "Running quality audit..."
                  : "No quality report available."}
              </p>
            ) : (
              <>
                <div className="health-meter">
                  <div className="health-meter-head">
                    <span>Data Health Score</span>
                    <span>{quality.health_score.toFixed(1)} / 100</span>
                  </div>
                  <div className="bar-track" style={{ height: "12px" }}>
                    <div
                      className={`bar-fill ${
                        quality.health_score >= 85
                          ? "ok"
                          : quality.health_score >= 65
                          ? "warn"
                          : "fail"
                      }`}
                      style={{ width: `${Math.min(100, quality.health_score)}%` }}
                    />
                  </div>
                </div>

                <div className="kpi-grid">
                  <div className="kpi-card">
                    <div className="kpi-label">Total Checks</div>
                    <div className="kpi-value">{quality.total_checks}</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Passed Checks</div>
                    <div className="kpi-value">
                      {quality.total_checks - quality.failed_checks}
                    </div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Failed Checks</div>
                    <div className="kpi-value">{quality.failed_checks}</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Total Issues Flagged</div>
                    <div className="kpi-value">{quality.total_issues}</div>
                  </div>
                </div>

                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Check</th>
                        <th>Category</th>
                        <th>Status</th>
                        <th>Severity</th>
                        <th>Issues</th>
                        <th>Summary</th>
                      </tr>
                    </thead>
                    <tbody>
                      {quality.checks.map((chk) => (
                        <tr key={chk.check_name}>
                          <td>
                            <code>{chk.check_name}</code>
                          </td>
                          <td>{chk.category}</td>
                          <td>
                            <span className={statusPillClass(chk.status)}>
                              {chk.status}
                            </span>
                          </td>
                          <td>{chk.severity}</td>
                          <td>{chk.issue_count}</td>
                          <td>{chk.summary}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </section>
        )}

        {/* 4. Human Approval Queue */}
        {showPanel("approvals") && (
          <section className="panel" aria-labelledby="approvals-heading">
            <div className="panel-header">
              <div>
                <h2 id="approvals-heading">Human Approval Queue</h2>
                <p className="panel-subtitle">
                  Governance queue via <code>GET /approvals</code>,{" "}
                  <code>POST /approvals/{"{id}"}/approve</code>, and{" "}
                  <code>/reject</code>
                </p>
              </div>
              <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
                {(["all", "pending", "approved", "rejected"] as const).map(
                  (f) => (
                    <button
                      key={f}
                      type="button"
                      className={`tab-btn ${approvalFilter === f ? "active" : ""}`}
                      onClick={() => setApprovalFilter(f)}
                    >
                      {f.charAt(0).toUpperCase() + f.slice(1)}
                    </button>
                  )
                )}
              </div>
            </div>

            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: "0.75rem",
                marginBottom: "1rem",
                flexWrap: "wrap",
              }}
            >
              <label className="checkbox-label" style={{ fontSize: "0.84rem" }}>
                Reviewer:
                <input
                  type="text"
                  className="input"
                  style={{ maxWidth: "200px", padding: "0.35rem 0.6rem" }}
                  value={reviewerName}
                  onChange={(e) => setReviewerName(e.target.value)}
                />
              </label>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => void refreshApprovals()}
              >
                Refresh Queue
              </button>
            </div>

            {approvalError && (
              <div className="error-banner" style={{ marginBottom: "0.9rem" }}>
                {approvalError}
              </div>
            )}

            {filteredApprovals.length === 0 ? (
              <p className="muted">
                No approval requests match this filter. Try asking{" "}
                <em>&ldquo;Show SMB customer segment orders&rdquo;</em> or
                toggling <code>require_approval</code> in Ask DataPilot.
              </p>
            ) : (
              <div className="approval-list">
                {filteredApprovals.map((rec) => (
                  <div key={rec.id} className="approval-card">
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        flexWrap: "wrap",
                        gap: "0.5rem",
                      }}
                    >
                      <div style={{ display: "flex", gap: "0.5rem", alignItems: "center" }}>
                        <span className={statusPillClass(rec.status)}>
                          {rec.status}
                        </span>
                        <code>{rec.id}</code>
                      </div>
                      <span className="muted">
                        Created: {new Date(rec.created_at).toLocaleString()}
                      </span>
                    </div>

                    <div>
                      <strong>Question:</strong> {rec.question}
                      <div className="muted" style={{ marginTop: "0.2rem" }}>
                        Reason: {rec.reason}
                      </div>
                    </div>

                    <pre className="sql-pre">{rec.sql}</pre>

                    {rec.status === "pending" ? (
                      <div className="approval-actions">
                        <input
                          type="text"
                          className="input"
                          placeholder="Optional reviewer note..."
                          value={reviewNotes[rec.id] ?? ""}
                          onChange={(e) =>
                            setReviewNotes((prev) => ({
                              ...prev,
                              [rec.id]: e.target.value,
                            }))
                          }
                        />
                        <button
                          type="button"
                          className="btn btn-approve"
                          disabled={resolvingId === rec.id}
                          onClick={() =>
                            void handleApprovalAction(rec.id, "approve")
                          }
                        >
                          {resolvingId === rec.id ? "Working..." : "Approve & Run"}
                        </button>
                        <button
                          type="button"
                          className="btn btn-reject"
                          disabled={resolvingId === rec.id}
                          onClick={() =>
                            void handleApprovalAction(rec.id, "reject")
                          }
                        >
                          Reject
                        </button>
                      </div>
                    ) : (
                      <div className="muted">
                        Resolved by <strong>{rec.reviewer ?? "reviewer"}</strong>
                        {rec.note ? ` — "${rec.note}"` : ""}
                        {rec.execution_result &&
                          ` (Executed: ${rec.execution_result.row_count} rows)`}
                      </div>
                    )}

                    <details>
                      <summary>
                        Audit Log ({rec.audit_log.length} entries)
                      </summary>
                      <ul
                        style={{
                          margin: "0.45rem 0 0",
                          paddingLeft: "1.2rem",
                          fontSize: "0.8rem",
                        }}
                      >
                        {rec.audit_log.map((entry, idx) => (
                          <li key={idx}>
                            <strong>{entry.action}</strong>{" "}
                            {entry.actor ? `by ${entry.actor}` : ""} at{" "}
                            {new Date(entry.timestamp).toLocaleString()}
                            {entry.note ? ` — ${entry.note}` : ""}
                          </li>
                        ))}
                      </ul>
                    </details>
                  </div>
                ))}
              </div>
            )}
          </section>
        )}
      </main>
    </div>
  );
}
