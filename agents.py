"""LangGraph multi-agent orchestration and human approval workflow for DataPilot AI."""

from __future__ import annotations

import re
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Literal, Optional, TypedDict

import numpy as np
import pandas as pd
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from sqlalchemy.engine import Engine

from data_quality import DataQualityEngine
from db import get_schema_metadata
from sql_safety import SQLSafetyError, SQLSafetyValidator, execute_readonly_query

SQLGeneratorFn = Callable[[str, dict[str, Any]], str]

SENSITIVE_KEYWORDS_PATTERN = re.compile(
    r"\b(pii|email|phone|ssn|tax_id|salary|password|credit_card|bank_account|export|dump|chargeback)\b",
    re.IGNORECASE,
)
CUSTOMERS_TABLE_PATTERN = re.compile(
    r"\b(?:from|join)\s+[\"`\[]?customers[\"`\]]?\b",
    re.IGNORECASE,
)


class ApprovalNotFoundError(KeyError):
    """Raised when an approval ID does not exist."""


class AuditLogEntry(BaseModel):
    """Single immutable audit trail event on an approval record."""

    timestamp: datetime
    action: Literal["created", "approved", "rejected", "executed"]
    actor: Optional[str] = None
    note: Optional[str] = None
    details: dict[str, Any] = Field(default_factory=dict)


class ApprovalRecord(BaseModel):
    """Human-in-the-loop approval record with full audit trail."""

    id: str
    status: Literal["pending", "approved", "rejected"]
    question: str
    sql: str
    reason: str
    created_at: datetime
    resolved_at: Optional[datetime] = None
    reviewer: Optional[str] = None
    note: Optional[str] = None
    audit_log: list[AuditLogEntry] = Field(default_factory=list)


class ApprovalManager:
    """Thread-safe manager storing human approval requests and their audit trails."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: dict[str, ApprovalRecord] = {}

    def reset(self) -> None:
        """Clear all stored approval records (useful for test isolation)."""
        with self._lock:
            self._records.clear()

    def create_approval(
        self,
        question: str,
        sql: str,
        reason: str,
        requested_by: Optional[str] = None,
    ) -> ApprovalRecord:
        now = datetime.now(timezone.utc)
        approval_id = f"apr_{uuid.uuid4().hex[:12]}"
        record = ApprovalRecord(
            id=approval_id,
            status="pending",
            question=question,
            sql=sql,
            reason=reason,
            created_at=now,
            audit_log=[
                AuditLogEntry(
                    timestamp=now,
                    action="created",
                    actor=requested_by,
                    note=reason,
                    details={"sql": sql},
                )
            ],
        )
        with self._lock:
            self._records[approval_id] = record
            return record.model_copy(deep=True)

    def get_approval(self, approval_id: str) -> ApprovalRecord:
        with self._lock:
            if approval_id not in self._records:
                raise ApprovalNotFoundError(f"Approval '{approval_id}' not found.")
            return self._records[approval_id].model_copy(deep=True)

    def list_approvals(
        self, status: Optional[Literal["pending", "approved", "rejected"]] = None
    ) -> list[ApprovalRecord]:
        with self._lock:
            records = list(self._records.values())
            if status is not None:
                records = [r for r in records if r.status == status]
            records.sort(key=lambda r: r.created_at, reverse=True)
            return [r.model_copy(deep=True) for r in records]

    def approve(
        self,
        approval_id: str,
        reviewer: Optional[str] = None,
        note: Optional[str] = None,
    ) -> ApprovalRecord:
        with self._lock:
            if approval_id not in self._records:
                raise ApprovalNotFoundError(f"Approval '{approval_id}' not found.")
            record = self._records[approval_id]
            if record.status != "pending":
                raise ValueError(
                    f"Approval '{approval_id}' is already {record.status}."
                )
            now = datetime.now(timezone.utc)
            record.status = "approved"
            record.resolved_at = now
            record.reviewer = reviewer or "reviewer"
            record.note = note
            record.audit_log.append(
                AuditLogEntry(
                    timestamp=now,
                    action="approved",
                    actor=record.reviewer,
                    note=note,
                )
            )
            return record.model_copy(deep=True)

    def reject(
        self,
        approval_id: str,
        reviewer: Optional[str] = None,
        note: Optional[str] = None,
    ) -> ApprovalRecord:
        with self._lock:
            if approval_id not in self._records:
                raise ApprovalNotFoundError(f"Approval '{approval_id}' not found.")
            record = self._records[approval_id]
            if record.status != "pending":
                raise ValueError(
                    f"Approval '{approval_id}' is already {record.status}."
                )
            now = datetime.now(timezone.utc)
            record.status = "rejected"
            record.resolved_at = now
            record.reviewer = reviewer or "reviewer"
            record.note = note
            record.audit_log.append(
                AuditLogEntry(
                    timestamp=now,
                    action="rejected",
                    actor=record.reviewer,
                    note=note,
                )
            )
            return record.model_copy(deep=True)

    def record_execution(
        self,
        approval_id: str,
        actor: Optional[str] = None,
        row_count: int = 0,
    ) -> ApprovalRecord:
        with self._lock:
            if approval_id not in self._records:
                raise ApprovalNotFoundError(f"Approval '{approval_id}' not found.")
            record = self._records[approval_id]
            record.audit_log.append(
                AuditLogEntry(
                    timestamp=datetime.now(timezone.utc),
                    action="executed",
                    actor=actor,
                    note=f"Executed approved query ({row_count} rows).",
                    details={"row_count": row_count},
                )
            )
            return record.model_copy(deep=True)


_default_approval_manager = ApprovalManager()


def get_approval_manager() -> ApprovalManager:
    """Return the default singleton ApprovalManager."""
    return _default_approval_manager


def reset_approval_manager() -> None:
    """Reset the default singleton ApprovalManager."""
    _default_approval_manager.reset()


class AgentState(TypedDict, total=False):
    """Shared state passed through the LangGraph multi-agent workflow."""

    question: str
    require_approval: bool
    reviewer: Optional[str]
    approval_id: Optional[str]

    mode: Literal["sql", "quality", "analytics"]
    generated_sql: Optional[str]
    safe_sql: Optional[str]
    sql_warnings: list[str]

    validation_passed: bool
    validation_reason: str
    needs_approval: bool
    approval_reason: str
    approval_status: Optional[Literal["pending", "approved", "rejected"]]

    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    analysis_summary: dict[str, Any]
    quality_report: Optional[dict[str, Any]]
    kpis_summary: Optional[dict[str, Any]]

    status: Literal["completed", "pending_approval", "rejected", "blocked", "error"]
    answer: str
    executive_summary: str
    chart_data: dict[str, Any]
    execution_trace: list[dict[str, Any]]
    error: Optional[str]


def _infer_sql_dialect(engine: Engine) -> Optional[str]:
    name = (engine.dialect.name or "").lower()
    if "postgres" in name:
        return "postgres"
    if "sqlite" in name:
        return "sqlite"
    return None


def _rule_based_sql_generator(
    question: str,
    _schema: dict[str, Any],
    dialect: Optional[str] = "sqlite",
) -> tuple[Literal["sql", "quality", "analytics"], Optional[str]]:
    """Deterministic fallback intent classifier & SQL generator for offline/CI execution."""
    q = question.strip().lower()

    # Data quality & anomaly audit intent
    quality_terms = (
        "quality",
        "audit",
        "anomaly",
        "anomalies",
        "defect",
        "health score",
        "missing value",
        "null",
        "duplicate",
    )
    if any(term in q for term in quality_terms):
        return "quality", None

    # Returns by product / high-return SKUs
    if ("return" in q or "refund" in q) and any(
        w in q for w in ("product", "sku", "item", "highest", "top", "category")
    ):
        sql = (
            "SELECT p.sku, p.name, p.category, "
            "COUNT(*) AS total_orders, "
            "SUM(CASE WHEN t.is_return THEN 1 ELSE 0 END) AS return_count, "
            "ROUND(100.0 * SUM(CASE WHEN t.is_return THEN 1 ELSE 0 END) / COUNT(*), 2) AS return_rate_pct, "
            "ROUND(p.return_rate_baseline * 100.0, 2) AS baseline_rate_pct, "
            "ROUND(SUM(t.total_amount), 2) AS total_amount "
            "FROM transactions t "
            "JOIN products p ON p.id = t.product_id "
            "GROUP BY p.id, p.sku, p.name, p.category, p.return_rate_baseline "
            "ORDER BY return_rate_pct DESC, return_count DESC "
            "LIMIT 20"
        )
        return "sql", sql

    # Customer / segment queries (checked before generic trend/product so "segment trends" hits customers)
    if any(w in q for w in ("customer", "segment", "enterprise", "smb", "mid-market", "consumer", "pii")):
        sql = (
            "SELECT c.segment, "
            "COUNT(DISTINCT c.id) AS customer_count, "
            "COUNT(t.id) AS transaction_count, "
            "ROUND(SUM(t.total_amount), 2) AS total_revenue, "
            "ROUND(AVG(t.total_amount), 2) AS avg_order_value "
            "FROM transactions t "
            "JOIN customers c ON c.id = t.customer_id "
            "GROUP BY c.segment "
            "ORDER BY total_revenue DESC "
            "LIMIT 20"
        )
        return "sql", sql

    # Monthly / time trend
    if any(w in q for w in ("month", "monthly", "trend", "over time", "quarter", "seasonal")):
        month_expr = (
            "TO_CHAR(t.order_date, 'YYYY-MM')"
            if dialect == "postgres"
            else "strftime('%Y-%m', t.order_date)"
        )
        sql = (
            f"SELECT {month_expr} AS month, "
            "COUNT(*) AS transaction_count, "
            "ROUND(SUM(CASE WHEN t.status != 'cancelled' AND t.total_amount >= 0 THEN t.total_amount ELSE 0 END), 2) AS gross_sales, "
            "ROUND(SUM(CASE WHEN t.is_return THEN ABS(t.total_amount) ELSE 0 END), 2) AS return_value, "
            "ROUND(SUM(CASE WHEN t.status != 'cancelled' AND t.total_amount >= 0 THEN t.total_amount ELSE 0 END) "
            "- SUM(CASE WHEN t.is_return THEN ABS(t.total_amount) ELSE 0 END), 2) AS net_revenue "
            "FROM transactions t "
            "GROUP BY month "
            "ORDER BY month ASC "
            "LIMIT 50"
        )
        return "sql", sql

    # Revenue / sales by region
    if any(w in q for w in ("region", "country", "uk", "europe", "geography", "area")):
        sql = (
            "SELECT r.name AS region, r.country_code, "
            "COUNT(*) AS transaction_count, "
            "ROUND(SUM(CASE WHEN t.status != 'cancelled' AND t.total_amount >= 0 THEN t.total_amount ELSE 0 END), 2) AS gross_sales, "
            "ROUND(SUM(CASE WHEN t.is_return THEN ABS(t.total_amount) ELSE 0 END), 2) AS return_value, "
            "ROUND(SUM(CASE WHEN t.status != 'cancelled' AND t.total_amount >= 0 THEN t.total_amount ELSE 0 END) "
            "- SUM(CASE WHEN t.is_return THEN ABS(t.total_amount) ELSE 0 END), 2) AS net_revenue "
            "FROM transactions t "
            "JOIN regions r ON r.id = t.region_id "
            "GROUP BY r.id, r.name, r.country_code "
            "ORDER BY net_revenue DESC "
            "LIMIT 50"
        )
        return "sql", sql

    # Product / category performance
    if any(w in q for w in ("product", "sku", "category", "top selling", "best selling")):
        sql = (
            "SELECT p.category, p.sku, p.name, "
            "COUNT(*) AS transaction_count, "
            "SUM(t.quantity) AS units_sold, "
            "ROUND(SUM(t.total_amount), 2) AS total_revenue "
            "FROM transactions t "
            "JOIN products p ON p.id = t.product_id "
            "GROUP BY p.category, p.sku, p.name "
            "ORDER BY total_revenue DESC "
            "LIMIT 20"
        )
        return "sql", sql

    # Overall KPI / default SQL
    sql = (
        "SELECT r.name AS region, "
        "COUNT(*) AS transaction_count, "
        "ROUND(SUM(t.total_amount), 2) AS total_revenue, "
        "ROUND(100.0 * SUM(CASE WHEN t.is_return THEN 1 ELSE 0 END) / COUNT(*), 2) AS return_rate_pct "
        "FROM transactions t "
        "JOIN regions r ON r.id = t.region_id "
        "GROUP BY r.id, r.name "
        "ORDER BY total_revenue DESC "
        "LIMIT 20"
    )
    return "sql", sql


class DataPilotOrchestrator:
    """Coordinates SQL, validation, analysis, and reporting agents via LangGraph."""

    def __init__(
        self,
        engine: Engine,
        approval_manager: Optional[ApprovalManager] = None,
        sql_generator: Optional[SQLGeneratorFn] = None,
        max_rows: int = 500,
    ) -> None:
        self.engine = engine
        self.approval_manager = approval_manager or get_approval_manager()
        self.sql_generator = sql_generator
        self.max_rows = max_rows
        self.dialect = _infer_sql_dialect(engine)
        self.validator = SQLSafetyValidator(max_rows=max_rows, dialect=self.dialect)
        self.graph = self._build_graph()

    def _append_trace(
        self,
        state: AgentState,
        agent: str,
        outcome: str,
        details: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        trace = list(state.get("execution_trace") or [])
        trace.append(
            {
                "agent": agent,
                "outcome": outcome,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "details": details or {},
            }
        )
        return trace

    def _sql_agent_node(self, state: AgentState) -> dict[str, Any]:
        question = (state.get("question") or "").strip()
        schema_meta = get_schema_metadata(self.engine)

        # If resuming an already-created approval, reuse its stored SQL if available
        approval_id = state.get("approval_id")
        if approval_id:
            try:
                record = self.approval_manager.get_approval(approval_id)
                if record.sql == "[DATA_QUALITY_AUDIT]":
                    trace = self._append_trace(
                        state,
                        "sql_agent",
                        "resumed_quality_mode",
                        {"approval_id": approval_id},
                    )
                    return {
                        "mode": "quality",
                        "generated_sql": None,
                        "execution_trace": trace,
                    }
                trace = self._append_trace(
                    state,
                    "sql_agent",
                    "resumed_approved_sql",
                    {"approval_id": approval_id, "sql": record.sql},
                )
                return {
                    "mode": "sql",
                    "generated_sql": record.sql,
                    "execution_trace": trace,
                }
            except ApprovalNotFoundError:
                pass

        if self.sql_generator is not None:
            generated_sql = self.sql_generator(question, schema_meta)
            mode: Literal["sql", "quality", "analytics"] = "sql"
            trace = self._append_trace(
                state,
                "sql_agent",
                "custom_sql_generated",
                {"mode": mode, "sql": generated_sql},
            )
            return {
                "mode": mode,
                "generated_sql": generated_sql,
                "execution_trace": trace,
            }

        mode, generated_sql = _rule_based_sql_generator(
            question, schema_meta, dialect=self.dialect
        )
        trace = self._append_trace(
            state,
            "sql_agent",
            "rule_based_plan",
            {"mode": mode, "sql": generated_sql},
        )
        return {
            "mode": mode,
            "generated_sql": generated_sql,
            "execution_trace": trace,
        }

    def _detect_approval_requirement(
        self,
        question: str,
        sql_text: Optional[str],
        require_approval: bool,
    ) -> tuple[bool, str]:
        reasons: list[str] = []
        if require_approval:
            reasons.append("Explicit human approval requested by caller.")
        if sql_text and CUSTOMERS_TABLE_PATTERN.search(sql_text):
            reasons.append("Query accesses sensitive customers table.")
        if SENSITIVE_KEYWORDS_PATTERN.search(question) or (
            sql_text and SENSITIVE_KEYWORDS_PATTERN.search(sql_text)
        ):
            reasons.append("Request references sensitive PII, financial, or bulk-export terms.")

        if reasons:
            return True, " ".join(reasons)
        return False, ""

    def _validation_agent_node(self, state: AgentState) -> dict[str, Any]:
        question = (state.get("question") or "").strip()
        mode = state.get("mode", "sql")
        generated_sql = state.get("generated_sql")
        require_approval = bool(state.get("require_approval", False))
        approval_id = state.get("approval_id")

        if not question:
            trace = self._append_trace(
                state, "validation_agent", "blocked", {"reason": "Question cannot be empty."}
            )
            return {
                "validation_passed": False,
                "validation_reason": "Question cannot be empty.",
                "needs_approval": False,
                "status": "blocked",
                "error": "Question cannot be empty.",
                "execution_trace": trace,
            }

        safe_sql: Optional[str] = None
        sql_warnings: list[str] = []

        if mode == "sql":
            if not generated_sql:
                reason = "No SQL query was generated."
                trace = self._append_trace(
                    state, "validation_agent", "blocked", {"reason": reason}
                )
                return {
                    "validation_passed": False,
                    "validation_reason": reason,
                    "needs_approval": False,
                    "status": "blocked",
                    "error": reason,
                    "execution_trace": trace,
                }

            validation = self.validator.validate(generated_sql, max_rows=self.max_rows)
            if not validation.is_valid:
                trace = self._append_trace(
                    state,
                    "validation_agent",
                    "blocked",
                    {"reason": validation.reason, "sql": generated_sql},
                )
                return {
                    "validation_passed": False,
                    "validation_reason": validation.reason,
                    "needs_approval": False,
                    "status": "blocked",
                    "error": validation.reason,
                    "execution_trace": trace,
                }
            safe_sql = validation.safe_sql
            sql_warnings = validation.warnings

        # Check if resuming with an approval_id
        if approval_id:
            try:
                record = self.approval_manager.get_approval(approval_id)
            except ApprovalNotFoundError as exc:
                trace = self._append_trace(
                    state, "validation_agent", "error", {"reason": str(exc)}
                )
                return {
                    "validation_passed": False,
                    "validation_reason": str(exc),
                    "needs_approval": False,
                    "status": "error",
                    "error": str(exc),
                    "execution_trace": trace,
                }

            if record.status == "rejected":
                reason = record.note or f"Approval '{approval_id}' was rejected by {record.reviewer}."
                trace = self._append_trace(
                    state,
                    "validation_agent",
                    "rejected",
                    {"approval_id": approval_id, "reason": reason},
                )
                return {
                    "validation_passed": True,
                    "validation_reason": "Query validated but rejected by reviewer.",
                    "safe_sql": safe_sql,
                    "sql_warnings": sql_warnings,
                    "needs_approval": True,
                    "approval_id": approval_id,
                    "approval_status": "rejected",
                    "approval_reason": reason,
                    "status": "rejected",
                    "execution_trace": trace,
                }
            if record.status == "pending":
                trace = self._append_trace(
                    state,
                    "validation_agent",
                    "pending_approval",
                    {"approval_id": approval_id, "reason": record.reason},
                )
                return {
                    "validation_passed": True,
                    "validation_reason": "Awaiting human approval.",
                    "safe_sql": safe_sql,
                    "sql_warnings": sql_warnings,
                    "needs_approval": True,
                    "approval_id": approval_id,
                    "approval_status": "pending",
                    "approval_reason": record.reason,
                    "status": "pending_approval",
                    "execution_trace": trace,
                }

            # record.status == "approved" -> proceed to execution
            trace = self._append_trace(
                state,
                "validation_agent",
                "approved_for_execution",
                {"approval_id": approval_id, "reviewer": record.reviewer},
            )
            return {
                "validation_passed": True,
                "validation_reason": "Validated and human-approved.",
                "safe_sql": safe_sql,
                "sql_warnings": sql_warnings,
                "needs_approval": False,
                "approval_id": approval_id,
                "approval_status": "approved",
                "approval_reason": record.reason,
                "execution_trace": trace,
            }

        # Fresh request: check if human approval is required
        needs_approval, approval_reason = self._detect_approval_requirement(
            question=question,
            sql_text=safe_sql or generated_sql,
            require_approval=require_approval,
        )
        if needs_approval:
            record = self.approval_manager.create_approval(
                question=question,
                sql=safe_sql or "[DATA_QUALITY_AUDIT]",
                reason=approval_reason,
                requested_by=state.get("reviewer"),
            )
            trace = self._append_trace(
                state,
                "validation_agent",
                "pending_approval",
                {"approval_id": record.id, "reason": approval_reason},
            )
            return {
                "validation_passed": True,
                "validation_reason": "SQL validated; awaiting human approval.",
                "safe_sql": safe_sql,
                "sql_warnings": sql_warnings,
                "needs_approval": True,
                "approval_id": record.id,
                "approval_status": "pending",
                "approval_reason": approval_reason,
                "status": "pending_approval",
                "execution_trace": trace,
            }

        trace = self._append_trace(
            state,
            "validation_agent",
            "validated",
            {"mode": mode, "warnings": sql_warnings},
        )
        return {
            "validation_passed": True,
            "validation_reason": "Query validated as safe read-only execution.",
            "safe_sql": safe_sql,
            "sql_warnings": sql_warnings,
            "needs_approval": False,
            "approval_status": None,
            "approval_reason": "",
            "execution_trace": trace,
        }

    def _route_after_validation(
        self, state: AgentState
    ) -> Literal["analysis_agent", "reporting_agent"]:
        if not state.get("validation_passed", False):
            return "reporting_agent"
        if state.get("needs_approval", False):
            return "reporting_agent"
        return "analysis_agent"

    def _analysis_agent_node(self, state: AgentState) -> dict[str, Any]:
        mode = state.get("mode", "sql")

        if mode == "quality":
            dq = DataQualityEngine(self.engine)
            report = dq.run_quality_audit()
            kpis = dq.get_kpis_summary()
            report_dict = report.model_dump()

            check_rows = [
                {
                    "check_name": c["check_name"],
                    "category": c["category"],
                    "status": c["status"],
                    "severity": c["severity"],
                    "issue_count": c["issue_count"],
                    "summary": c["summary"],
                }
                for c in report_dict["checks"]
            ]
            analysis_summary = {
                "overall_status": report_dict["overall_status"],
                "health_score": report_dict["health_score"],
                "total_checks": report_dict["total_checks"],
                "failed_checks": report_dict["failed_checks"],
                "total_issues": report_dict["total_issues"],
                "gross_sales": kpis["gross_sales"],
                "net_revenue": kpis["net_revenue"],
                "return_rate": kpis["return_rate"],
                "transaction_count": kpis["transaction_count"],
            }
            chart_data = {
                "chart_type": "bar",
                "title": "Data Quality Audit Checks",
                "labels": [c["check_name"] for c in check_rows],
                "series": [
                    {
                        "name": "issue_count",
                        "data": [c["issue_count"] for c in check_rows],
                    }
                ],
                "table": check_rows,
            }
            trace = self._append_trace(
                state,
                "analysis_agent",
                "quality_audit_completed",
                {
                    "health_score": report_dict["health_score"],
                    "total_issues": report_dict["total_issues"],
                },
            )
            return {
                "columns": list(check_rows[0].keys()) if check_rows else [],
                "rows": check_rows,
                "row_count": len(check_rows),
                "analysis_summary": analysis_summary,
                "quality_report": report_dict,
                "kpis_summary": kpis,
                "chart_data": chart_data,
                "status": "completed",
                "execution_trace": trace,
            }

        # SQL mode: execute safely and analyze with pandas/numpy
        safe_sql = state.get("safe_sql") or state.get("generated_sql") or ""
        try:
            exec_res = execute_readonly_query(
                engine=self.engine,
                sql=safe_sql,
                max_rows=self.max_rows,
            )
        except SQLSafetyError as exc:
            trace = self._append_trace(
                state, "analysis_agent", "blocked", {"error": str(exc)}
            )
            return {
                "status": "blocked",
                "error": str(exc),
                "execution_trace": trace,
            }
        except Exception as exc:
            trace = self._append_trace(
                state, "analysis_agent", "error", {"error": str(exc)}
            )
            return {
                "status": "error",
                "error": f"Query execution failed: {exc}",
                "execution_trace": trace,
            }

        columns = exec_res["columns"]
        rows = exec_res["rows"]
        row_count = exec_res["row_count"]
        df = pd.DataFrame(rows, columns=columns)

        numeric_stats: dict[str, dict[str, float]] = {}
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist() if not df.empty else []
        for col in numeric_cols:
            series = pd.to_numeric(df[col], errors="coerce").dropna()
            if not series.empty:
                numeric_stats[col] = {
                    "sum": round(float(series.sum()), 2),
                    "mean": round(float(series.mean()), 2),
                    "median": round(float(series.median()), 2),
                    "min": round(float(series.min()), 2),
                    "max": round(float(series.max()), 2),
                }

        top_record = rows[0] if rows else None
        analysis_summary = {
            "row_count": row_count,
            "column_count": len(columns),
            "numeric_stats": numeric_stats,
            "top_record": top_record,
        }

        # Build chart-ready structure (first non-numeric column as labels, numeric columns as series)
        label_cols = [c for c in columns if c not in numeric_cols]
        labels = (
            [str(r[label_cols[0]]) for r in rows[:25]]
            if label_cols
            else [str(i + 1) for i in range(min(row_count, 25))]
        )
        chart_series = [
            {
                "name": col,
                "data": [
                    round(float(r[col]), 2) if r.get(col) is not None else 0.0
                    for r in rows[:25]
                ],
            }
            for col in numeric_cols[:4]
        ]
        chart_data = {
            "chart_type": "line" if label_cols and "month" in label_cols[0].lower() else "bar",
            "title": state.get("question", "Analysis Results"),
            "labels": labels,
            "series": chart_series,
            "table": rows[:50],
        }

        approval_id = state.get("approval_id")
        if approval_id and state.get("approval_status") == "approved":
            try:
                self.approval_manager.record_execution(
                    approval_id=approval_id,
                    actor=state.get("reviewer"),
                    row_count=row_count,
                )
            except ApprovalNotFoundError:
                pass

        trace = self._append_trace(
            state,
            "analysis_agent",
            "sql_analysis_completed",
            {"row_count": row_count, "columns": columns},
        )
        return {
            "columns": columns,
            "rows": rows,
            "row_count": row_count,
            "safe_sql": exec_res["safe_sql"],
            "sql_warnings": exec_res.get("warnings", []),
            "analysis_summary": analysis_summary,
            "chart_data": chart_data,
            "status": "completed",
            "execution_trace": trace,
        }

    def _reporting_agent_node(self, state: AgentState) -> dict[str, Any]:
        status = state.get("status", "completed")
        question = state.get("question", "")
        mode = state.get("mode", "sql")

        if status == "pending_approval":
            approval_id = state.get("approval_id")
            reason = state.get("approval_reason", "Human approval required.")
            answer = (
                f"Execution paused pending human approval (approval_id={approval_id}). "
                f"Reason: {reason}"
            )
            exec_summary = (
                f"Approval required before executing query for '{question}'. "
                f"Use /approvals/{approval_id}/approve or /reject to resolve."
            )
            trace = self._append_trace(
                state,
                "reporting_agent",
                "reported_pending_approval",
                {"approval_id": approval_id},
            )
            return {
                "answer": answer,
                "executive_summary": exec_summary,
                "chart_data": state.get("chart_data") or {},
                "execution_trace": trace,
            }

        if status == "rejected":
            approval_id = state.get("approval_id")
            reason = state.get("approval_reason", "Request rejected.")
            answer = f"Execution halted: approval {approval_id} was rejected. {reason}"
            trace = self._append_trace(
                state, "reporting_agent", "reported_rejection", {"approval_id": approval_id}
            )
            return {
                "answer": answer,
                "executive_summary": answer,
                "chart_data": {},
                "execution_trace": trace,
            }

        if status in ("blocked", "error"):
            err = state.get("error") or state.get("validation_reason") or "Execution blocked."
            answer = f"Query blocked: {err}"
            trace = self._append_trace(
                state, "reporting_agent", f"reported_{status}", {"error": err}
            )
            return {
                "answer": answer,
                "executive_summary": answer,
                "chart_data": {},
                "execution_trace": trace,
            }

        if mode == "quality":
            summary = state.get("analysis_summary") or {}
            health_score = summary.get("health_score", 0.0)
            overall_status = summary.get("overall_status", "unknown")
            failed_checks = summary.get("failed_checks", 0)
            total_checks = summary.get("total_checks", 0)
            total_issues = summary.get("total_issues", 0)
            net_revenue = summary.get("net_revenue", 0.0)
            return_rate = summary.get("return_rate", 0.0)

            answer = (
                f"Data quality audit status is '{overall_status}' with health score {health_score}/100 "
                f"({failed_checks}/{total_checks} failed checks, {total_issues} total issues flagged). "
                f"Net revenue across {summary.get('transaction_count', 0)} transactions is "
                f"{net_revenue:,.2f} with a {return_rate * 100:.2f}% return rate."
            )
            exec_summary = (
                f"Audit completed ({overall_status}, score {health_score}/100). "
                f"Detected {total_issues} total items across {total_checks} checks."
            )
            trace = self._append_trace(
                state, "reporting_agent", "reported_quality_summary", {"health_score": health_score}
            )
            return {
                "answer": answer,
                "executive_summary": exec_summary,
                "execution_trace": trace,
            }

        rows = state.get("rows") or []
        row_count = state.get("row_count", len(rows))
        summary = state.get("analysis_summary") or {}
        top_record = summary.get("top_record")

        if row_count == 0 or not top_record:
            answer = f"Query completed with 0 matching rows for: '{question}'."
            exec_summary = "No matching records were found."
        else:
            top_preview = ", ".join(f"{k}={v}" for k, v in list(top_record.items())[:5])
            numeric_stats = summary.get("numeric_stats") or {}
            stat_snippets = []
            for col, stats in list(numeric_stats.items())[:2]:
                stat_snippets.append(f"{col} sum={stats['sum']:,.2f}, avg={stats['mean']:,.2f}")
            stats_text = (" Key metrics: " + "; ".join(stat_snippets) + ".") if stat_snippets else ""
            answer = (
                f"Returned {row_count} rows for '{question}'. "
                f"Top result: {top_preview}.{stats_text}"
            )
            exec_summary = (
                f"Executed read-only SQL returning {row_count} rows. "
                f"Leading record: {top_preview}."
            )

        trace = self._append_trace(
            state,
            "reporting_agent",
            "reported_sql_results",
            {"row_count": row_count},
        )
        return {
            "answer": answer,
            "executive_summary": exec_summary,
            "execution_trace": trace,
        }

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("sql_agent", self._sql_agent_node)
        workflow.add_node("validation_agent", self._validation_agent_node)
        workflow.add_node("analysis_agent", self._analysis_agent_node)
        workflow.add_node("reporting_agent", self._reporting_agent_node)

        workflow.add_edge(START, "sql_agent")
        workflow.add_edge("sql_agent", "validation_agent")
        workflow.add_conditional_edges(
            "validation_agent",
            self._route_after_validation,
            {
                "analysis_agent": "analysis_agent",
                "reporting_agent": "reporting_agent",
            },
        )
        workflow.add_edge("analysis_agent", "reporting_agent")
        workflow.add_edge("reporting_agent", END)
        return workflow.compile()

    def run(
        self,
        question: str,
        require_approval: bool = False,
        reviewer: Optional[str] = None,
        approval_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Execute the full multi-agent LangGraph workflow for a natural language question."""
        initial_state: AgentState = {
            "question": question,
            "require_approval": require_approval,
            "reviewer": reviewer,
            "approval_id": approval_id,
            "execution_trace": [],
        }
        final_state = self.graph.invoke(initial_state)

        return {
            "status": final_state.get("status", "completed"),
            "question": question,
            "mode": final_state.get("mode", "sql"),
            "answer": final_state.get("answer", ""),
            "executive_summary": final_state.get("executive_summary", ""),
            "sql": final_state.get("generated_sql"),
            "safe_sql": final_state.get("safe_sql"),
            "columns": final_state.get("columns", []),
            "rows": final_state.get("rows", []),
            "row_count": final_state.get("row_count", 0),
            "analysis_summary": final_state.get("analysis_summary", {}),
            "chart_data": final_state.get("chart_data", {}),
            "quality_report": final_state.get("quality_report"),
            "kpis_summary": final_state.get("kpis_summary"),
            "approval_id": final_state.get("approval_id"),
            "approval_status": final_state.get("approval_status"),
            "approval_reason": final_state.get("approval_reason", ""),
            "warnings": final_state.get("sql_warnings", []),
            "error": final_state.get("error"),
            "execution_trace": final_state.get("execution_trace", []),
        }
