"""FastAPI application for DataPilot AI."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Literal, Optional

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from agents import (
    ApprovalManager,
    ApprovalNotFoundError,
    DataPilotOrchestrator,
    get_approval_manager,
)
from data_quality import DataQualityEngine
from db import get_engine, get_schema_metadata, init_db
from eval_suite import run_evaluation
from seed_data import seed_database
from sql_safety import SQLSafetyError, execute_readonly_query


class SQLExecuteRequest(BaseModel):
    """Request payload for executing a read-only SQL query."""

    sql: str = Field(..., description="Read-only SQL SELECT query to execute.")
    max_rows: int = Field(
        default=500,
        ge=1,
        le=500,
        description="Maximum number of rows to return (clamped at 500).",
    )


class SQLExecuteResponse(BaseModel):
    """Structured query result returned by POST /sql/execute."""

    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    safe_sql: str
    warnings: list[str] = Field(default_factory=list)


class AskRequest(BaseModel):
    """Natural language analytics / quality question payload for POST /ask."""

    question: str = Field(..., description="Natural language analytical or data quality question.")
    require_approval: bool = Field(
        default=False,
        description="Whether to pause and require human approval before execution.",
    )
    reviewer: Optional[str] = Field(
        default=None,
        description="Optional requester or reviewer identifier.",
    )
    approval_id: Optional[str] = Field(
        default=None,
        description="Optional resolved approval ID to resume execution.",
    )


class ApprovalActionRequest(BaseModel):
    """Optional payload for approving or rejecting an approval request."""

    reviewer: Optional[str] = Field(default=None, description="Reviewer identifier.")
    note: Optional[str] = Field(default=None, description="Optional review note.")
    execute: bool = Field(
        default=True,
        description="Whether to execute the approved query immediately upon approval.",
    )


def _ensure_engine(app: FastAPI, database_url: Optional[str] = None, num_transactions: int = 5000) -> Engine:
    engine = getattr(app.state, "engine", None)
    if engine is None:
        engine = get_engine(database_url)
        init_db(engine)
        seed_database(engine, num_transactions=num_transactions)
        app.state.engine = engine
    return engine


def create_app(
    database_url: Optional[str] = None,
    seed_num_transactions: int = 5000,
    approval_manager: Optional[ApprovalManager] = None,
) -> FastAPI:
    """Create and configure the DataPilot AI FastAPI application."""

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        engine = _ensure_engine(
            app_instance,
            database_url=database_url,
            num_transactions=seed_num_transactions,
        )
        try:
            yield
        finally:
            engine.dispose()
            app_instance.state.engine = None

    app = FastAPI(
        title="DataPilot AI",
        description="Autonomous AI Data Analyst and Data Quality Engineering Platform",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "datapilot-ai"}

    @app.get("/schema")
    def schema(request: Request) -> dict[str, Any]:
        engine = _ensure_engine(
            request.app,
            database_url=database_url,
            num_transactions=seed_num_transactions,
        )
        tables = get_schema_metadata(engine)
        return {
            "table_names": list(tables.keys()),
            "tables": tables,
        }

    @app.post("/sql/execute", response_model=SQLExecuteResponse)
    def sql_execute(payload: SQLExecuteRequest, request: Request) -> SQLExecuteResponse:
        engine = _ensure_engine(
            request.app,
            database_url=database_url,
            num_transactions=seed_num_transactions,
        )
        try:
            result = execute_readonly_query(
                engine=engine,
                sql=payload.sql,
                max_rows=payload.max_rows,
            )
        except SQLSafetyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except SQLAlchemyError as exc:
            raise HTTPException(status_code=400, detail=f"SQL execution error: {exc}") from exc

        return SQLExecuteResponse(**result)

    @app.get("/quality/report")
    def quality_report(request: Request) -> dict[str, Any]:
        engine = _ensure_engine(
            request.app,
            database_url=database_url,
            num_transactions=seed_num_transactions,
        )
        return DataQualityEngine(engine).run_quality_audit().model_dump()

    @app.get("/analytics/summary")
    def analytics_summary(request: Request) -> dict[str, Any]:
        engine = _ensure_engine(
            request.app,
            database_url=database_url,
            num_transactions=seed_num_transactions,
        )
        return DataQualityEngine(engine).get_kpis_summary()

    def _get_manager(request: Request) -> ApprovalManager:
        mgr = getattr(request.app.state, "approval_manager", None)
        if mgr is None:
            mgr = approval_manager or get_approval_manager()
            request.app.state.approval_manager = mgr
        return mgr

    @app.post("/ask")
    def ask(payload: AskRequest, request: Request) -> dict[str, Any]:
        engine = _ensure_engine(
            request.app,
            database_url=database_url,
            num_transactions=seed_num_transactions,
        )
        mgr = _get_manager(request)
        orchestrator = DataPilotOrchestrator(engine=engine, approval_manager=mgr)
        result = orchestrator.run(
            question=payload.question,
            require_approval=payload.require_approval,
            reviewer=payload.reviewer,
            approval_id=payload.approval_id,
        )
        return result

    @app.get("/approvals")
    def list_approvals(
        request: Request,
        status: Optional[Literal["pending", "approved", "rejected"]] = Query(default=None),
    ) -> dict[str, Any]:
        mgr = _get_manager(request)
        records = [r.model_dump() for r in mgr.list_approvals(status=status)]
        return {
            "count": len(records),
            "approvals": records,
        }

    @app.post("/approvals/{approval_id}/approve")
    def approve_request(
        approval_id: str,
        request: Request,
        payload: Optional[ApprovalActionRequest] = Body(default=None),
    ) -> dict[str, Any]:
        mgr = _get_manager(request)
        action = payload or ApprovalActionRequest()
        try:
            record = mgr.approve(
                approval_id=approval_id,
                reviewer=action.reviewer,
                note=action.note,
            )
        except ApprovalNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        execution_result: Optional[dict[str, Any]] = None
        if action.execute:
            engine = _ensure_engine(
                request.app,
                database_url=database_url,
                num_transactions=seed_num_transactions,
            )
            orchestrator = DataPilotOrchestrator(engine=engine, approval_manager=mgr)
            execution_result = orchestrator.run(
                question=record.question,
                reviewer=record.reviewer,
                approval_id=record.id,
            )
            # Refresh record to include the execution audit_log entry
            record = mgr.get_approval(approval_id)

        response = record.model_dump()
        response["execution_result"] = execution_result
        return response

    @app.post("/approvals/{approval_id}/reject")
    def reject_request(
        approval_id: str,
        request: Request,
        payload: Optional[ApprovalActionRequest] = Body(default=None),
    ) -> dict[str, Any]:
        mgr = _get_manager(request)
        action = payload or ApprovalActionRequest()
        try:
            record = mgr.reject(
                approval_id=approval_id,
                reviewer=action.reviewer,
                note=action.note,
            )
        except ApprovalNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return record.model_dump()

    @app.get("/eval/summary")
    def eval_summary(request: Request) -> dict[str, Any]:
        engine = _ensure_engine(
            request.app,
            database_url=database_url,
            num_transactions=seed_num_transactions,
        )
        return run_evaluation(engine=engine)

    return app


app = create_app()
