"""Comprehensive Week 1 tests for DataPilot AI."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, inspect, select

from api import create_app
from db import (
    DEFAULT_DATABASE_URL,
    Customer,
    Product,
    Region,
    Transaction,
    get_database_url,
    get_engine,
    get_schema_metadata,
    get_session,
    init_db,
)
from seed_data import seed_database
from sql_safety import SQLSafetyError, SQLSafetyValidator, execute_readonly_query


@pytest.fixture()
def temp_db_url(tmp_path: Path) -> str:
    db_file = tmp_path / "test_datapilot.db"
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


def test_database_url_default_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert get_database_url() == DEFAULT_DATABASE_URL

    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://user:pass@localhost:5432/datapilot")
    assert get_database_url() == "postgresql+psycopg://user:pass@localhost:5432/datapilot"


def test_init_db_creates_normalized_tables(temp_db_url: str) -> None:
    engine = get_engine(temp_db_url)
    try:
        init_db(engine)
        table_names = set(inspect(engine).get_table_names())
        assert {"regions", "products", "customers", "transactions"}.issubset(table_names)

        schema = get_schema_metadata(engine)
        assert [col["name"] for col in schema["regions"]] == ["id", "name", "country_code"]
        assert [col["name"] for col in schema["products"]] == [
            "id",
            "sku",
            "name",
            "category",
            "unit_price",
            "return_rate_baseline",
        ]
        assert [col["name"] for col in schema["customers"]] == [
            "id",
            "segment",
            "region_id",
            "signup_date",
            "is_active",
        ]
        assert [col["name"] for col in schema["transactions"]] == [
            "id",
            "order_ref",
            "customer_id",
            "product_id",
            "region_id",
            "order_date",
            "quantity",
            "unit_price",
            "discount",
            "total_amount",
            "is_return",
            "status",
        ]
    finally:
        engine.dispose()


def test_idempotent_and_deterministic_seeding(temp_db_url: str) -> None:
    engine = get_engine(temp_db_url)
    try:
        init_db(engine)
        first = seed_database(engine, num_transactions=5000)
        assert first["seeded"] is True
        assert first["transactions"] == 5000
        assert first["regions"] >= 5
        assert first["products"] >= 10
        assert first["customers"] >= 250

        # Calling again without force=True must be idempotent
        second = seed_database(engine, num_transactions=5000)
        assert second["seeded"] is False
        assert second["transactions"] == 5000

        with get_session(engine) as session:
            snapshot_1 = session.scalars(
                select(Transaction.order_ref).order_by(Transaction.id).limit(20)
            ).all()
            tx_total = session.scalar(select(func.count(Transaction.id)))
            return_count = session.scalar(
                select(func.count(Transaction.id)).where(Transaction.is_return.is_(True))
            )
            anomaly_neg_or_zero = session.scalar(
                select(func.count(Transaction.id)).where(Transaction.total_amount <= 0)
            )
            assert tx_total == 5000
            assert return_count > 0
            assert anomaly_neg_or_zero > 0

        # Force re-seed must produce identical deterministic dataset
        forced = seed_database(engine, num_transactions=5000, force=True)
        assert forced["seeded"] is True
        assert forced["transactions"] == 5000

        with get_session(engine) as session:
            snapshot_2 = session.scalars(
                select(Transaction.order_ref).order_by(Transaction.id).limit(20)
            ).all()
            assert snapshot_1 == snapshot_2
    finally:
        engine.dispose()


@pytest.mark.parametrize(
    "bad_sql",
    [
        "",
        "   \n\t  ",
        "-- comment only",
        "SELECT 1; SELECT 2;",
        "SELECT * FROM transactions; DROP TABLE transactions;",
        "INSERT INTO regions (name, country_code) VALUES ('Test', 'GB')",
        "UPDATE products SET unit_price = 0.01",
        "DELETE FROM transactions WHERE id = 1",
        "DROP TABLE transactions",
        "ALTER TABLE products ADD COLUMN notes TEXT",
        "TRUNCATE TABLE transactions",
        "CREATE TABLE evil (id INT)",
        "GRANT ALL PRIVILEGES ON transactions TO public",
        "REVOKE ALL ON transactions FROM public",
        "ATTACH DATABASE 'evil.db' AS evil",
        "PRAGMA table_info(transactions)",
        "WITH d AS (DELETE FROM transactions RETURNING id) SELECT * FROM d",
        "SELECT * INTO backup_tx FROM transactions",
        "SELECT * FROM transactions FOR UPDATE",
    ],
)
def test_sql_safety_validator_rejects_unsafe_queries(bad_sql: str) -> None:
    validator = SQLSafetyValidator(max_rows=500)
    result = validator.validate(bad_sql)
    assert result.is_valid is False
    assert result.reason


def test_sql_safety_validator_enforces_and_clamps_limits() -> None:
    validator = SQLSafetyValidator(max_rows=500, dialect="sqlite")

    # Adds LIMIT when missing
    res_missing = validator.validate("SELECT id, order_ref FROM transactions")
    assert res_missing.is_valid is True
    assert "LIMIT 500" in res_missing.safe_sql.upper()
    assert res_missing.warnings

    # Clamps LIMIT when greater than max_rows
    res_high = validator.validate("SELECT id FROM transactions LIMIT 2500")
    assert res_high.is_valid is True
    assert "LIMIT 500" in res_high.safe_sql.upper()
    assert "2500" not in res_high.safe_sql
    assert res_high.warnings

    # Preserves smaller LIMIT
    res_small = validator.validate("SELECT id FROM transactions LIMIT 25")
    assert res_small.is_valid is True
    assert "LIMIT 25" in res_small.safe_sql.upper()
    assert res_small.warnings == []

    # Allows CTEs and JOINs
    res_cte = validator.validate(
        """
        WITH regional_sales AS (
            SELECT r.name AS region, SUM(t.total_amount) AS revenue
            FROM transactions t
            JOIN regions r ON r.id = t.region_id
            GROUP BY r.name
        )
        SELECT region, revenue FROM regional_sales ORDER BY revenue DESC
        """
    )
    assert res_cte.is_valid is True
    assert "LIMIT 500" in res_cte.safe_sql.upper()


def test_execute_readonly_query_returns_bounded_dicts(seeded_engine) -> None:
    result = execute_readonly_query(
        seeded_engine,
        "SELECT id, order_ref, total_amount FROM transactions ORDER BY id",
        max_rows=500,
    )
    assert result["columns"] == ["id", "order_ref", "total_amount"]
    assert result["row_count"] == 500
    assert len(result["rows"]) == 500
    assert isinstance(result["rows"][0], dict)
    assert "LIMIT 500" in result["safe_sql"].upper()

    with pytest.raises(SQLSafetyError):
        execute_readonly_query(seeded_engine, "DROP TABLE customers")


def test_api_health_schema_and_sql_execute(api_client: TestClient) -> None:
    # GET /health
    health_resp = api_client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok", "service": "datapilot-ai"}

    # GET /schema
    schema_resp = api_client.get("/schema")
    assert schema_resp.status_code == 200
    schema_data = schema_resp.json()
    assert {"regions", "products", "customers", "transactions"}.issubset(
        set(schema_data["table_names"])
    )
    assert "tables" in schema_data
    assert any(col["name"] == "order_ref" for col in schema_data["tables"]["transactions"])

    # POST /sql/execute - valid aggregate query
    exec_resp = api_client.post(
        "/sql/execute",
        json={
            "sql": (
                "SELECT r.name AS region, COUNT(*) AS order_count "
                "FROM transactions t JOIN regions r ON r.id = t.region_id "
                "GROUP BY r.name ORDER BY order_count DESC"
            )
        },
    )
    assert exec_resp.status_code == 200
    exec_data = exec_resp.json()
    assert exec_data["columns"] == ["region", "order_count"]
    assert exec_data["row_count"] >= 5
    assert sum(row["order_count"] for row in exec_data["rows"]) == 5000
    assert "LIMIT 500" in exec_data["safe_sql"].upper()

    # POST /sql/execute - row limit clamping on large query
    clamp_resp = api_client.post(
        "/sql/execute",
        json={"sql": "SELECT id, order_ref FROM transactions LIMIT 2000"},
    )
    assert clamp_resp.status_code == 200
    clamp_data = clamp_resp.json()
    assert clamp_data["row_count"] == 500
    assert "LIMIT 500" in clamp_data["safe_sql"].upper()

    # POST /sql/execute - destructive query blocked
    bad_resp = api_client.post(
        "/sql/execute",
        json={"sql": "DELETE FROM transactions"},
    )
    assert bad_resp.status_code == 400
    assert "Disallowed" in bad_resp.json()["detail"] or "read-only" in bad_resp.json()["detail"]

    # POST /sql/execute - empty query blocked
    empty_resp = api_client.post("/sql/execute", json={"sql": "   "})
    assert empty_resp.status_code == 400
