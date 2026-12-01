"""FastAPI application for DataPilot AI."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from data_quality import DataQualityEngine
from db import get_engine, get_schema_metadata, init_db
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

    return app


app = create_app()
