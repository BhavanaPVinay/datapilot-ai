"""Comprehensive Week 3 tests for LangGraph Multi-Agent Orchestration & Human Approval System."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agents import (
    ApprovalManager,
    DataPilotOrchestrator,
    get_approval_manager,
    reset_approval_manager,
)
from api import create_app
from db import get_engine, init_db
from seed_data import seed_database


@pytest.fixture(autouse=True)
def _clean_approvals():
    reset_approval_manager()
    yield
    reset_approval_manager()


@pytest.fixture()
def temp_db_url(tmp_path: Path) -> str:
    db_file = tmp_path / "test_week3.db"
    return f"sqlite:///{db_file.as_posix()}"


@pytest.fixture()
def seeded_engine(temp_db_url: str):
    engine = get_engine(temp_db_url)
    init_db(engine)
    seed_database(engine, num_transactions=5000)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture()
def api_client(temp_db_url: str):
    app = create_app(database_url=temp_db_url, seed_num_transactions=5000)
    with TestClient(app) as client:
        yield client


def test_orchestrator_returns_by_product(seeded_engine) -> None:
    orchestrator = DataPilotOrchestrator(seeded_engine)
    res = orchestrator.run("Which products have the highest return rate?")

    assert res["status"] == "completed"
    assert res["mode"] == "sql"
    assert res["row_count"] == 20
    assert "return_rate_pct" in res["columns"]
    # High-return SKUs seeded in Week 1 should lead the sorted results
    top_skus = {row["sku"] for row in res["rows"][:3]}
    assert top_skus & {"DP-ELC-103", "DP-ELC-104", "DP-APP-401"}
    assert res["rows"][0]["sku"] in res["answer"]
    assert res["chart_data"]["labels"]
    assert res["chart_data"]["series"]
    agents_executed = [step["agent"] for step in res["execution_trace"]]
    assert agents_executed == [
        "sql_agent",
        "validation_agent",
        "analysis_agent",
        "reporting_agent",
    ]


def test_orchestrator_revenue_by_region_and_monthly_trend(seeded_engine) -> None:
    orchestrator = DataPilotOrchestrator(seeded_engine)

    region_res = orchestrator.run("Show net revenue by region")
    assert region_res["status"] == "completed"
    assert region_res["row_count"] == 8
    assert sum(r["transaction_count"] for r in region_res["rows"]) == 5000
    assert region_res["rows"][0]["region"] in region_res["answer"]

    trend_res = orchestrator.run("Show monthly revenue trend over time")
    assert trend_res["status"] == "completed"
    assert trend_res["row_count"] >= 12
    months = [r["month"] for r in trend_res["rows"]]
    assert months == sorted(months)
    assert trend_res["chart_data"]["chart_type"] == "line"


def test_orchestrator_data_quality_audit(seeded_engine) -> None:
    orchestrator = DataPilotOrchestrator(seeded_engine)
    res = orchestrator.run("Run a data quality audit and summarize anomalies")

    assert res["status"] == "completed"
    assert res["mode"] == "quality"
    assert res["quality_report"] is not None
    assert res["kpis_summary"] is not None
    assert res["quality_report"]["total_checks"] == 5
    assert res["quality_report"]["failed_checks"] == 0
    assert str(res["quality_report"]["health_score"]) in res["answer"]


def test_pluggable_sql_generator_and_safety_blocking(seeded_engine) -> None:
    # Safe custom generator
    safe_orch = DataPilotOrchestrator(
        seeded_engine,
        sql_generator=lambda q, schema: "SELECT COUNT(*) AS tx_total FROM transactions",
    )
    safe_res = safe_orch.run("Count all transactions")
    assert safe_res["status"] == "completed"
    assert safe_res["rows"] == [{"tx_total": 5000}]
    assert "LIMIT 500" in safe_res["safe_sql"].upper()

    # Unsafe custom generator must be blocked by validation_agent
    unsafe_orch = DataPilotOrchestrator(
        seeded_engine,
        sql_generator=lambda q, schema: "DELETE FROM transactions",
    )
    unsafe_res = unsafe_orch.run("Delete everything")
    assert unsafe_res["status"] == "blocked"
    assert unsafe_res["rows"] == []
    assert "Disallowed" in unsafe_res["error"] or "read-only" in unsafe_res["error"]
    agents_executed = [step["agent"] for step in unsafe_res["execution_trace"]]
    assert "analysis_agent" not in agents_executed
    assert agents_executed == ["sql_agent", "validation_agent", "reporting_agent"]


def test_approval_manager_unit_and_singleton_reset() -> None:
    mgr = get_approval_manager()
    rec = mgr.create_approval(
        question="Export customer segment metrics",
        sql="SELECT segment, COUNT(*) FROM customers GROUP BY segment",
        reason="Accesses customers table",
        requested_by="alice",
    )
    assert rec.status == "pending"
    assert len(rec.audit_log) == 1
    assert rec.audit_log[0].action == "created"

    listed = mgr.list_approvals()
    assert len(listed) == 1
    assert listed[0].id == rec.id

    approved = mgr.approve(rec.id, reviewer="bob", note="Verified read-only")
    assert approved.status == "approved"
    assert approved.reviewer == "bob"
    assert approved.note == "Verified read-only"
    assert approved.resolved_at is not None
    assert [e.action for e in approved.audit_log] == ["created", "approved"]

    reset_approval_manager()
    assert mgr.list_approvals() == []


def test_api_ask_and_human_approval_flow(api_client: TestClient) -> None:
    # 1. Existing Week 1 & Week 2 endpoints stay intact
    assert api_client.get("/health").status_code == 200
    assert api_client.get("/schema").status_code == 200
    assert api_client.get("/quality/report").status_code == 200
    assert api_client.get("/analytics/summary").status_code == 200

    # 2. Direct /ask without approval needed
    direct_resp = api_client.post(
        "/ask",
        json={
            "question": "Show revenue by region",
            "require_approval": False,
            "reviewer": None,
        },
    )
    assert direct_resp.status_code == 200
    direct_data = direct_resp.json()
    assert direct_data["status"] == "completed"
    assert direct_data["row_count"] == 8

    # 3. Trigger pending approval explicitly via require_approval=True
    pending_resp = api_client.post(
        "/ask",
        json={
            "question": "Which products have the highest return rate?",
            "require_approval": True,
            "reviewer": "analyst_1",
        },
    )
    assert pending_resp.status_code == 200
    pending_data = pending_resp.json()
    assert pending_data["status"] == "pending_approval"
    assert pending_data["approval_status"] == "pending"
    assert pending_data["rows"] == []
    approval_id = pending_data["approval_id"]
    assert approval_id is not None

    # 4. Trigger sensitive customer table approval automatically even with require_approval=False
    sensitive_resp = api_client.post(
        "/ask",
        json={
            "question": "Show revenue by customer segment",
            "require_approval": False,
            "reviewer": "analyst_2",
        },
    )
    assert sensitive_resp.status_code == 200
    sensitive_data = sensitive_resp.json()
    assert sensitive_data["status"] == "pending_approval"
    sensitive_id = sensitive_data["approval_id"]
    assert sensitive_id != approval_id

    # 5. List pending approvals via GET /approvals
    list_resp = api_client.get("/approvals?status=pending")
    assert list_resp.status_code == 200
    list_data = list_resp.json()
    assert list_data["count"] == 2
    ids = {a["id"] for a in list_data["approvals"]}
    assert ids == {approval_id, sensitive_id}

    # 6. Approve first request and verify execution + audit trail
    approve_resp = api_client.post(
        f"/approvals/{approval_id}/approve",
        json={"reviewer": "lead_reviewer", "note": "Approved for product return analysis"},
    )
    assert approve_resp.status_code == 200
    approve_data = approve_resp.json()
    assert approve_data["status"] == "approved"
    assert approve_data["reviewer"] == "lead_reviewer"
    assert approve_data["note"] == "Approved for product return analysis"
    assert [e["action"] for e in approve_data["audit_log"]] == [
        "created",
        "approved",
        "executed",
    ]
    assert approve_data["execution_result"]["status"] == "completed"
    assert approve_data["execution_result"]["row_count"] == 20

    # Double-approve must return 400
    dup_approve = api_client.post(f"/approvals/{approval_id}/approve", json={})
    assert dup_approve.status_code == 400

    # 7. Reject second request and verify audit trail + resume check
    reject_resp = api_client.post(
        f"/approvals/{sensitive_id}/reject",
        json={"reviewer": "compliance_officer", "note": "Customer segment query denied"},
    )
    assert reject_resp.status_code == 200
    reject_data = reject_resp.json()
    assert reject_data["status"] == "rejected"
    assert reject_data["reviewer"] == "compliance_officer"
    assert [e["action"] for e in reject_data["audit_log"]] == ["created", "rejected"]

    resumed_rejected = api_client.post(
        "/ask",
        json={
            "question": "Show revenue by customer segment",
            "approval_id": sensitive_id,
        },
    )
    assert resumed_rejected.status_code == 200
    assert resumed_rejected.json()["status"] == "rejected"
    assert resumed_rejected.json()["rows"] == []

    # 8. Unknown approval ID returns 404
    missing_resp = api_client.post("/approvals/apr_does_not_exist/approve", json={})
    assert missing_resp.status_code == 404
