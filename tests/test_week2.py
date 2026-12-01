"""Comprehensive Week 2 tests for DataPilot AI Data Quality & Anomaly Engine."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from api import create_app
from data_quality import DataQualityEngine, QualityReport
from db import Transaction, get_engine, get_session, init_db
from seed_data import seed_database


@pytest.fixture()
def temp_db_url(tmp_path: Path) -> str:
    db_file = tmp_path / "test_week2.db"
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


def test_quality_engine_on_seeded_database(seeded_engine) -> None:
    dq = DataQualityEngine(seeded_engine)
    report = dq.run_quality_audit()

    assert isinstance(report, QualityReport)
    assert report.total_checks == 5
    assert report.failed_checks == 0
    assert report.overall_status in ("healthy", "warning")
    assert 75.0 <= report.health_score <= 100.0
    assert report.generated_at is not None

    checks_by_name = {c.check_name: c for c in report.checks}
    assert set(checks_by_name.keys()) == {
        "null_checks",
        "duplicate_checks",
        "validity_checks",
        "transaction_anomalies",
        "return_and_regional_anomalies",
    }

    assert checks_by_name["null_checks"].status == "pass"
    assert checks_by_name["null_checks"].issue_count == 0
    assert checks_by_name["duplicate_checks"].status == "pass"
    assert checks_by_name["duplicate_checks"].issue_count == 0
    assert checks_by_name["validity_checks"].status == "pass"
    assert checks_by_name["validity_checks"].issue_count == 0

    # Seeded dataset includes realistic high-return SKUs and seasonal MoM shifts
    assert checks_by_name["transaction_anomalies"].issue_count > 0
    assert checks_by_name["return_and_regional_anomalies"].issue_count > 0


def test_kpis_summary_on_seeded_database(seeded_engine) -> None:
    dq = DataQualityEngine(seeded_engine)
    kpis = dq.get_kpis_summary()

    assert kpis["transaction_count"] == 5000
    assert kpis["gross_sales"] > 0
    assert kpis["return_value"] > 0
    assert kpis["net_revenue"] == pytest.approx(
        round(kpis["gross_sales"] - kpis["return_value"], 2),
        abs=0.02,
    )
    assert 0.0 < kpis["return_rate"] < 0.30
    assert len(kpis["by_region"]) == 8
    assert len(kpis["by_month"]) >= 12
    months = [m["month"] for m in kpis["by_month"]]
    assert months == sorted(months)


def test_injected_defects_detected_accurately(seeded_engine, tmp_path: Path) -> None:
    baseline_report = DataQualityEngine(seeded_engine).run_quality_audit()

    # Copy seeded tables into a relaxed SQLite database (no UNIQUE/NOT NULL/FK constraints)
    # so we can inject real NULLs, duplicate order_refs, orphan FKs, invalid discounts/amounts,
    # and extreme statistical outliers cleanly.
    defect_db_url = f"sqlite:///{(tmp_path / 'defect_test.db').as_posix()}"
    defect_engine = get_engine(defect_db_url)

    try:
        with seeded_engine.connect() as src_conn, defect_engine.begin() as dst_conn:
            for tbl in ("regions", "products", "customers", "transactions"):
                df = pd.read_sql_query(text(f"SELECT * FROM {tbl}"), src_conn)
                df.to_sql(tbl, dst_conn, if_exists="replace", index=False)

        with defect_engine.begin() as conn:
            # 1. Inject NULL value in key column (status=NULL, order_ref=NULL)
            conn.execute(
                text(
                    """
                    INSERT INTO transactions
                    (id, order_ref, customer_id, product_id, region_id, order_date, quantity, unit_price, discount, total_amount, is_return, status)
                    VALUES
                    (90001, NULL, 1, 1, 1, '2026-11-15', 2, 100.0, 0.0, 200.0, 0, NULL)
                    """
                )
            )
            # 2. Inject duplicate order_ref
            existing_ref = conn.execute(text("SELECT order_ref FROM transactions WHERE id = 1")).scalar_one()
            conn.execute(
                text(
                    """
                    INSERT INTO transactions
                    (id, order_ref, customer_id, product_id, region_id, order_date, quantity, unit_price, discount, total_amount, is_return, status)
                    VALUES
                    (90002, :dup_ref, 1, 1, 1, '2026-11-16', 1, 149.99, 0.0, 149.99, 0, 'completed')
                    """
                ),
                {"dup_ref": existing_ref},
            )
            # 3. Inject invalid discount (> 1) & inconsistent total_amount & negative quantity
            conn.execute(
                text(
                    """
                    INSERT INTO transactions
                    (id, order_ref, customer_id, product_id, region_id, order_date, quantity, unit_price, discount, total_amount, is_return, status)
                    VALUES
                    (90003, 'ORD-DEFECT-90003', 1, 1, 1, '2026-11-17', -3, 149.99, 1.5, 9999.0, 0, 'bogus_status')
                    """
                )
            )
            # 4. Inject extreme transaction amount outlier (valid math so validity passes, anomaly fails)
            conn.execute(
                text(
                    """
                    INSERT INTO transactions
                    (id, order_ref, customer_id, product_id, region_id, order_date, quantity, unit_price, discount, total_amount, is_return, status)
                    VALUES
                    (90004, 'ORD-OUTLIER-90004', 1, 1, 1, '2026-11-18', 1000, 500.0, 0.0, 500000.0, 0, 'completed')
                    """
                )
            )

        defect_report = DataQualityEngine(defect_engine).run_quality_audit()
        checks = {c.check_name: c for c in defect_report.checks}

        assert defect_report.overall_status == "critical"
        assert defect_report.failed_checks >= 4
        assert defect_report.total_issues > baseline_report.total_issues
        assert defect_report.health_score < baseline_report.health_score

        assert checks["null_checks"].status == "fail"
        assert checks["null_checks"].issue_count == 2  # order_ref + status

        assert checks["duplicate_checks"].status == "fail"
        assert checks["duplicate_checks"].details["duplicate_order_refs"] == 1

        assert checks["validity_checks"].status == "fail"
        assert checks["validity_checks"].details["non_positive_quantity"] == 1
        assert checks["validity_checks"].details["invalid_discount"] == 1
        assert checks["validity_checks"].details["invalid_status"] == 1
        assert checks["validity_checks"].details["inconsistent_total_amount"] >= 1

        assert checks["transaction_anomalies"].status == "fail"
        assert checks["transaction_anomalies"].details["extreme_outlier_count"] >= 1
    finally:
        defect_engine.dispose()


def test_validity_and_outlier_detection_on_orm_schema(seeded_engine) -> None:
    with get_session(seeded_engine) as session:
        session.add(
            Transaction(
                order_ref="ORD-ORM-DEFECT-1",
                customer_id=1,
                product_id=1,
                region_id=1,
                order_date=date(2026, 11, 20),
                quantity=2,
                unit_price=100.0,
                discount=1.4,
                total_amount=500.0,
                is_return=False,
                status="completed",
            )
        )
        session.add(
            Transaction(
                order_ref="ORD-ORM-OUTLIER-2",
                customer_id=1,
                product_id=1,
                region_id=1,
                order_date=date(2026, 11, 21),
                quantity=500,
                unit_price=1000.0,
                discount=0.0,
                total_amount=500000.0,
                is_return=False,
                status="completed",
            )
        )
        session.commit()

    report = DataQualityEngine(seeded_engine).run_quality_audit()
    checks = {c.check_name: c for c in report.checks}
    assert checks["validity_checks"].status == "fail"
    assert checks["transaction_anomalies"].status == "fail"
    assert report.failed_checks >= 2


def test_api_quality_and_analytics_endpoints(api_client: TestClient) -> None:
    # Ensure Week 1 endpoints remain healthy
    assert api_client.get("/health").status_code == 200
    assert api_client.get("/schema").status_code == 200

    # Week 2: GET /quality/report
    qr_resp = api_client.get("/quality/report")
    assert qr_resp.status_code == 200
    qr = qr_resp.json()
    assert qr["total_checks"] == 5
    assert qr["failed_checks"] == 0
    assert qr["overall_status"] in ("healthy", "warning")
    assert isinstance(qr["health_score"], float)
    assert len(qr["checks"]) == 5
    assert "generated_at" in qr

    # Week 2: GET /analytics/summary
    kpi_resp = api_client.get("/analytics/summary")
    assert kpi_resp.status_code == 200
    kpi = kpi_resp.json()
    assert kpi["transaction_count"] == 5000
    assert kpi["gross_sales"] > 0
    assert kpi["net_revenue"] == pytest.approx(
        round(kpi["gross_sales"] - kpi["return_value"], 2),
        abs=0.02,
    )
    assert len(kpi["by_region"]) == 8
    assert len(kpi["by_month"]) >= 12
