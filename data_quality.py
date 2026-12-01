"""Autonomous Data Quality & Anomaly Engine for DataPilot AI."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.engine import Engine

VALID_TRANSACTION_STATUSES: frozenset[str] = frozenset(
    {"completed", "returned", "refunded", "cancelled", "pending"}
)


class QualityCheckResult(BaseModel):
    """Structured outcome for a single data quality or anomaly check."""

    check_name: str
    category: str
    status: Literal["pass", "warn", "fail"]
    passed: bool
    severity: Literal["info", "low", "medium", "high", "critical"]
    issue_count: int
    affected_rate: float
    summary: str
    details: dict[str, Any] = Field(default_factory=dict)
    sample_records: list[dict[str, Any]] = Field(default_factory=list)


class QualityReport(BaseModel):
    """Comprehensive audit report produced by DataQualityEngine."""

    overall_status: Literal["healthy", "warning", "critical"]
    health_score: float
    total_checks: int
    failed_checks: int
    total_issues: int
    checks: list[QualityCheckResult]
    generated_at: datetime


class DataQualityEngine:
    """Runs deterministic quality, integrity, statistical, and KPI checks over the database."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def _load_tables(self) -> dict[str, pd.DataFrame]:
        table_names = ("regions", "products", "customers", "transactions")
        tables: dict[str, pd.DataFrame] = {}
        with self.engine.connect() as conn:
            for name in table_names:
                tables[name] = pd.read_sql_query(text(f"SELECT * FROM {name}"), conn)
        return tables

    @staticmethod
    def _missing_mask(series: pd.Series) -> pd.Series:
        na_mask = series.isna()
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            blank_mask = series.fillna("__NOT_NA__").astype(str).str.strip() == ""
            return na_mask | blank_mask
        return na_mask

    @staticmethod
    def _to_bool_series(series: pd.Series) -> pd.Series:
        if pd.api.types.is_bool_dtype(series):
            return series.fillna(False)
        return series.fillna(0).astype(bool)

    def _check_nulls(self, tables: dict[str, pd.DataFrame]) -> QualityCheckResult:
        key_columns: dict[str, list[str]] = {
            "regions": ["id", "name", "country_code"],
            "products": ["id", "sku", "name", "category", "unit_price", "return_rate_baseline"],
            "customers": ["id", "segment", "region_id", "signup_date", "is_active"],
            "transactions": [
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
            ],
        }

        missing_by_column: dict[str, int] = {}
        sample_records: list[dict[str, Any]] = []
        total_rows = 0
        total_missing_cells = 0

        for table_name, cols in key_columns.items():
            df = tables[table_name]
            total_rows += len(df)
            if df.empty:
                continue
            for col in cols:
                if col not in df.columns:
                    continue
                mask = self._missing_mask(df[col])
                count = int(mask.sum())
                if count > 0:
                    missing_by_column[f"{table_name}.{col}"] = count
                    total_missing_cells += count
                    if len(sample_records) < 5:
                        bad_ids = df.loc[mask, "id"].head(3).tolist() if "id" in df.columns else []
                        sample_records.append(
                            {"table": table_name, "column": col, "missing_count": count, "sample_ids": bad_ids}
                        )

        rate = round(total_missing_cells / max(total_rows, 1), 6)
        if total_missing_cells > 0:
            return QualityCheckResult(
                check_name="null_checks",
                category="completeness",
                status="fail",
                passed=False,
                severity="high",
                issue_count=total_missing_cells,
                affected_rate=rate,
                summary=f"Found {total_missing_cells} missing/null values across {len(missing_by_column)} key columns.",
                details={"missing_by_column": missing_by_column},
                sample_records=sample_records,
            )

        return QualityCheckResult(
            check_name="null_checks",
            category="completeness",
            status="pass",
            passed=True,
            severity="info",
            issue_count=0,
            affected_rate=0.0,
            summary="No null or empty values found in key columns across all tables.",
            details={"checked_tables": list(key_columns.keys())},
        )

    def _check_duplicates(self, tables: dict[str, pd.DataFrame]) -> QualityCheckResult:
        tx_df = tables["transactions"]
        prod_df = tables["products"]
        reg_df = tables["regions"]

        dup_order_ref_count = 0
        dup_composite_count = 0
        dup_sku_count = 0
        dup_region_count = 0
        sample_records: list[dict[str, Any]] = []

        if not tx_df.empty:
            valid_ref_mask = ~self._missing_mask(tx_df["order_ref"])
            dup_ref_mask = valid_ref_mask & tx_df["order_ref"].duplicated(keep="first")
            dup_order_ref_count = int(dup_ref_mask.sum())
            if dup_order_ref_count > 0:
                for _, row in tx_df.loc[dup_ref_mask, ["id", "order_ref", "order_date", "total_amount"]].head(5).iterrows():
                    sample_records.append({"type": "duplicate_order_ref", **row.to_dict()})

            composite_cols = [
                "customer_id",
                "product_id",
                "region_id",
                "order_date",
                "quantity",
                "unit_price",
                "discount",
                "total_amount",
                "status",
            ]
            dup_comp_mask = tx_df.duplicated(subset=composite_cols, keep="first") & (~dup_ref_mask)
            dup_composite_count = int(dup_comp_mask.sum())
            if dup_composite_count > 0 and len(sample_records) < 5:
                for _, row in tx_df.loc[dup_comp_mask, ["id", "order_ref", "customer_id", "product_id", "total_amount"]].head(5 - len(sample_records)).iterrows():
                    sample_records.append({"type": "duplicate_transaction_row", **row.to_dict()})

        if not prod_df.empty:
            dup_sku_mask = (~self._missing_mask(prod_df["sku"])) & prod_df["sku"].duplicated(keep="first")
            dup_sku_count = int(dup_sku_mask.sum())

        if not reg_df.empty:
            dup_reg_mask = (~self._missing_mask(reg_df["name"])) & reg_df["name"].duplicated(keep="first")
            dup_region_count = int(dup_reg_mask.sum())

        total_dups = dup_order_ref_count + dup_composite_count + dup_sku_count + dup_region_count
        rate = round(total_dups / max(len(tx_df), 1), 6)

        if total_dups > 0:
            return QualityCheckResult(
                check_name="duplicate_checks",
                category="uniqueness",
                status="fail",
                passed=False,
                severity="high",
                issue_count=total_dups,
                affected_rate=rate,
                summary=f"Detected {total_dups} duplicate records (order_ref={dup_order_ref_count}, composite={dup_composite_count}).",
                details={
                    "duplicate_order_refs": dup_order_ref_count,
                    "duplicate_composite_rows": dup_composite_count,
                    "duplicate_skus": dup_sku_count,
                    "duplicate_regions": dup_region_count,
                },
                sample_records=sample_records,
            )

        return QualityCheckResult(
            check_name="duplicate_checks",
            category="uniqueness",
            status="pass",
            passed=True,
            severity="info",
            issue_count=0,
            affected_rate=0.0,
            summary="No duplicate order_ref values or duplicate rows detected.",
            details={
                "duplicate_order_refs": 0,
                "duplicate_composite_rows": 0,
                "duplicate_skus": 0,
                "duplicate_regions": 0,
            },
        )

    def _check_validity(self, tables: dict[str, pd.DataFrame]) -> QualityCheckResult:
        tx_df = tables["transactions"]
        cust_df = tables["customers"]
        prod_df = tables["products"]
        reg_df = tables["regions"]

        if tx_df.empty:
            return QualityCheckResult(
                check_name="validity_checks",
                category="validity",
                status="pass",
                passed=True,
                severity="info",
                issue_count=0,
                affected_rate=0.0,
                summary="No transactions present to validate.",
                details={},
            )

        qty = pd.to_numeric(tx_df["quantity"], errors="coerce")
        price = pd.to_numeric(tx_df["unit_price"], errors="coerce")
        discount = pd.to_numeric(tx_df["discount"], errors="coerce")
        total = pd.to_numeric(tx_df["total_amount"], errors="coerce")
        status_str = tx_df["status"].astype(str).str.strip().str.lower()

        bad_qty = qty.notna() & (qty <= 0)
        bad_price = price.notna() & (price <= 0)
        bad_discount = discount.notna() & ((discount < 0.0) | (discount > 1.0))
        bad_status = tx_df["status"].notna() & (~status_str.isin(VALID_TRANSACTION_STATUSES))

        expected = (qty * price * (1.0 - discount)).round(2)
        valid_math_inputs = qty.notna() & price.notna() & discount.notna() & total.notna()

        is_cancelled = status_str == "cancelled"
        is_refunded = status_str == "refunded"
        bad_total_standard = (~is_cancelled) & (~is_refunded) & ((total - expected).abs() > 0.02)
        bad_total_cancelled = is_cancelled & ((total.abs() > 0.02) & ((total - expected).abs() > 0.02))
        bad_total_refunded = is_refunded & ((total.abs() - expected.abs()).abs() > 0.02)
        bad_total = valid_math_inputs & (bad_total_standard | bad_total_cancelled | bad_total_refunded)

        valid_customer_ids = set(cust_df["id"].dropna().tolist())
        valid_product_ids = set(prod_df["id"].dropna().tolist())
        valid_region_ids = set(reg_df["id"].dropna().tolist())

        orphan_customer = tx_df["customer_id"].notna() & (~tx_df["customer_id"].isin(valid_customer_ids))
        orphan_product = tx_df["product_id"].notna() & (~tx_df["product_id"].isin(valid_product_ids))
        orphan_region = tx_df["region_id"].notna() & (~tx_df["region_id"].isin(valid_region_ids))
        orphan_cust_region_count = (
            int((cust_df["region_id"].notna() & (~cust_df["region_id"].isin(valid_region_ids))).sum())
            if not cust_df.empty
            else 0
        )

        any_tx_defect = (
            bad_qty
            | bad_price
            | bad_discount
            | bad_status
            | bad_total
            | orphan_customer
            | orphan_product
            | orphan_region
        )

        tx_defect_count = int(any_tx_defect.sum())
        total_issues = tx_defect_count + orphan_cust_region_count
        rate = round(total_issues / max(len(tx_df), 1), 6)

        breakdown = {
            "non_positive_quantity": int(bad_qty.sum()),
            "non_positive_unit_price": int(bad_price.sum()),
            "invalid_discount": int(bad_discount.sum()),
            "invalid_status": int(bad_status.sum()),
            "inconsistent_total_amount": int(bad_total.sum()),
            "orphan_customer_id": int(orphan_customer.sum()),
            "orphan_product_id": int(orphan_product.sum()),
            "orphan_region_id": int(orphan_region.sum()),
            "orphan_customer_region_id": orphan_cust_region_count,
        }

        sample_records: list[dict[str, Any]] = []
        if tx_defect_count > 0:
            sample_cols = ["id", "order_ref", "quantity", "unit_price", "discount", "total_amount", "status"]
            for _, row in tx_df.loc[any_tx_defect, sample_cols].head(5).iterrows():
                sample_records.append(row.to_dict())

        if total_issues > 0:
            severity: Literal["high", "critical"] = "critical" if rate > 0.01 else "high"
            return QualityCheckResult(
                check_name="validity_checks",
                category="validity",
                status="fail",
                passed=False,
                severity=severity,
                issue_count=total_issues,
                affected_rate=rate,
                summary=f"Detected {total_issues} domain/referential validity violations.",
                details=breakdown,
                sample_records=sample_records,
            )

        return QualityCheckResult(
            check_name="validity_checks",
            category="validity",
            status="pass",
            passed=True,
            severity="info",
            issue_count=0,
            affected_rate=0.0,
            summary="All quantities, prices, discounts, totals, statuses, and foreign keys are valid.",
            details=breakdown,
        )

    def _check_transaction_anomalies(self, tables: dict[str, pd.DataFrame]) -> QualityCheckResult:
        tx_df = tables["transactions"]
        if tx_df.empty:
            return QualityCheckResult(
                check_name="transaction_anomalies",
                category="anomaly",
                status="pass",
                passed=True,
                severity="info",
                issue_count=0,
                affected_rate=0.0,
                summary="No transactions available for statistical anomaly analysis.",
            )

        amounts = pd.to_numeric(tx_df["total_amount"], errors="coerce").dropna()
        if len(amounts) < 10:
            return QualityCheckResult(
                check_name="transaction_anomalies",
                category="anomaly",
                status="pass",
                passed=True,
                severity="info",
                issue_count=0,
                affected_rate=0.0,
                summary="Insufficient transaction volume for robust statistical anomaly detection.",
            )

        q1 = float(np.percentile(amounts, 25))
        q3 = float(np.percentile(amounts, 75))
        iqr = q3 - q1
        p99 = float(np.percentile(amounts, 99))
        median = float(np.median(amounts))
        mad = float(np.median(np.abs(amounts - median)))

        # Scale estimator for modified z-score with IQR/std fallback when MAD=0
        scale = mad if mad > 1e-9 else (iqr / 1.349 if iqr > 1e-9 else float(np.std(amounts)))
        if scale > 1e-9:
            mod_z = 0.6745 * (amounts - median) / scale
        else:
            mod_z = pd.Series(0.0, index=amounts.index)

        iqr_upper = q3 + 3.0 * iqr
        extreme_upper = max(q3 + 25.0 * iqr, p99 * 10.0, 100_000.0)

        negative_mask = amounts < 0
        high_outlier_mask = (amounts > iqr_upper) & (amounts >= p99) & (mod_z > 3.5)
        extreme_outlier_mask = (amounts > extreme_upper) & (mod_z > 50.0)

        anomaly_mask = negative_mask | high_outlier_mask | extreme_outlier_mask
        anomaly_count = int(anomaly_mask.sum())
        extreme_count = int(extreme_outlier_mask.sum())
        negative_count = int(negative_mask.sum())
        high_count = int((high_outlier_mask & (~extreme_outlier_mask)).sum())
        rate = round(anomaly_count / len(amounts), 6)

        sample_records: list[dict[str, Any]] = []
        if anomaly_count > 0:
            flagged_df = tx_df.loc[anomaly_mask[anomaly_mask].index].copy()
            flagged_df["_abs_amount"] = flagged_df["total_amount"].abs()
            flagged_df = flagged_df.sort_values("_abs_amount", ascending=False)
            for _, row in flagged_df[["id", "order_ref", "quantity", "unit_price", "total_amount", "status"]].head(5).iterrows():
                sample_records.append(row.to_dict())

        details = {
            "median": round(median, 2),
            "mad": round(mad, 2),
            "q1": round(q1, 2),
            "q3": round(q3, 2),
            "iqr": round(iqr, 2),
            "iqr_upper_fence": round(iqr_upper, 2),
            "p99": round(p99, 2),
            "extreme_threshold": round(extreme_upper, 2),
            "negative_amount_count": negative_count,
            "high_outlier_count": high_count,
            "extreme_outlier_count": extreme_count,
        }

        if extreme_count > 0 or rate > 0.05:
            return QualityCheckResult(
                check_name="transaction_anomalies",
                category="anomaly",
                status="fail",
                passed=False,
                severity="critical" if extreme_count > 0 else "high",
                issue_count=anomaly_count,
                affected_rate=rate,
                summary=(
                    f"Detected {anomaly_count} anomalous transaction amounts including "
                    f"{extreme_count} extreme statistical outliers."
                ),
                details=details,
                sample_records=sample_records,
            )

        if anomaly_count > 0:
            return QualityCheckResult(
                check_name="transaction_anomalies",
                category="anomaly",
                status="warn",
                passed=True,
                severity="medium",
                issue_count=anomaly_count,
                affected_rate=rate,
                summary=(
                    f"Detected {anomaly_count} moderate amount anomalies "
                    f"(negative={negative_count}, high_value={high_count})."
                ),
                details=details,
                sample_records=sample_records,
            )

        return QualityCheckResult(
            check_name="transaction_anomalies",
            category="anomaly",
            status="pass",
            passed=True,
            severity="info",
            issue_count=0,
            affected_rate=0.0,
            summary="Transaction amounts fall within expected robust statistical bounds.",
            details=details,
        )

    def _check_return_and_regional_anomalies(self, tables: dict[str, pd.DataFrame]) -> QualityCheckResult:
        tx_df = tables["transactions"]
        prod_df = tables["products"]
        reg_df = tables["regions"]

        if tx_df.empty or prod_df.empty or reg_df.empty:
            return QualityCheckResult(
                check_name="return_and_regional_anomalies",
                category="business_rule",
                status="pass",
                passed=True,
                severity="info",
                issue_count=0,
                affected_rate=0.0,
                summary="Insufficient data for product return and regional shift analysis.",
            )

        tx = tx_df.copy()
        tx["is_return_bool"] = self._to_bool_series(tx["is_return"])
        tx["total_num"] = pd.to_numeric(tx["total_amount"], errors="coerce").fillna(0.0)
        tx["order_dt"] = pd.to_datetime(tx["order_date"], errors="coerce")
        tx["month"] = tx["order_dt"].dt.to_period("M").astype(str)

        # 1. Product return rates vs baseline
        prod_stats = (
            tx.groupby("product_id", as_index=False)
            .agg(tx_count=("id", "count"), actual_return_rate=("is_return_bool", "mean"))
            .merge(
                prod_df[["id", "sku", "name", "return_rate_baseline"]],
                left_on="product_id",
                right_on="id",
                how="inner",
            )
        )
        prod_stats = prod_stats[prod_stats["tx_count"] >= 20].copy()
        prod_stats["rate_delta"] = prod_stats["actual_return_rate"] - prod_stats["return_rate_baseline"]
        flagged_products = prod_stats[
            (prod_stats["rate_delta"] >= 0.04)
            | (
                (prod_stats["actual_return_rate"] > prod_stats["return_rate_baseline"] * 1.4)
                & (prod_stats["actual_return_rate"] >= 0.15)
            )
        ]
        severe_products = prod_stats[
            (prod_stats["rate_delta"] >= 0.25) | (prod_stats["actual_return_rate"] >= 0.50)
        ]

        # 2. Month-over-month revenue & return rate shifts
        monthly = (
            tx.dropna(subset=["order_dt"])
            .groupby("month", as_index=False)
            .agg(
                revenue=("total_num", "sum"),
                return_rate=("is_return_bool", "mean"),
                tx_count=("id", "count"),
            )
            .sort_values("month")
        )
        mom_anomalies: list[dict[str, Any]] = []
        if len(monthly) >= 2:
            monthly["rev_pct_change"] = monthly["revenue"].pct_change()
            monthly["ret_delta"] = monthly["return_rate"].diff()
            for _, row in monthly.iloc[1:].iterrows():
                rev_chg = row["rev_pct_change"]
                ret_d = row["ret_delta"]
                if (pd.notna(rev_chg) and abs(float(rev_chg)) >= 0.30) or (
                    pd.notna(ret_d) and abs(float(ret_d)) >= 0.04
                ):
                    mom_anomalies.append(
                        {
                            "month": str(row["month"]),
                            "revenue": round(float(row["revenue"]), 2),
                            "revenue_mom_pct": round(float(rev_chg) * 100, 2) if pd.notna(rev_chg) else 0.0,
                            "return_rate": round(float(row["return_rate"]), 4),
                            "return_rate_mom_delta": round(float(ret_d), 4) if pd.notna(ret_d) else 0.0,
                        }
                    )

        # 3. Regional return rate shifts relative to global baseline
        global_ret_rate = float(tx["is_return_bool"].mean())
        reg_stats = (
            tx.groupby("region_id", as_index=False)
            .agg(tx_count=("id", "count"), return_rate=("is_return_bool", "mean"), revenue=("total_num", "sum"))
            .merge(reg_df[["id", "name", "country_code"]], left_on="region_id", right_on="id", how="inner")
        )
        reg_stats["delta_vs_global"] = reg_stats["return_rate"] - global_ret_rate
        flagged_regions = reg_stats[
            (reg_stats["tx_count"] >= 20) & (reg_stats["delta_vs_global"].abs() >= 0.04)
        ]

        product_anomalies_list = [
            {
                "sku": str(r["sku"]),
                "name": str(r["name"]),
                "tx_count": int(r["tx_count"]),
                "baseline_return_rate": round(float(r["return_rate_baseline"]), 4),
                "actual_return_rate": round(float(r["actual_return_rate"]), 4),
                "delta": round(float(r["rate_delta"]), 4),
            }
            for _, r in flagged_products.sort_values("rate_delta", ascending=False).iterrows()
        ]
        regional_anomalies_list = [
            {
                "region": str(r["name"]),
                "country_code": str(r["country_code"]),
                "tx_count": int(r["tx_count"]),
                "return_rate": round(float(r["return_rate"]), 4),
                "delta_vs_global": round(float(r["delta_vs_global"]), 4),
            }
            for _, r in flagged_regions.iterrows()
        ]

        issue_count = len(product_anomalies_list) + len(mom_anomalies) + len(regional_anomalies_list)
        denom = max(len(prod_stats) + len(monthly) + len(reg_stats), 1)
        rate = round(issue_count / denom, 6)

        sample_records: list[dict[str, Any]] = (
            [{"type": "product_return_spike", **p} for p in product_anomalies_list[:3]]
            + [{"type": "mom_shift", **m} for m in mom_anomalies[:2]]
        )

        details = {
            "flagged_products": product_anomalies_list,
            "mom_shifts": mom_anomalies,
            "flagged_regions": regional_anomalies_list,
            "global_return_rate": round(global_ret_rate, 4),
        }

        if len(severe_products) > 0:
            return QualityCheckResult(
                check_name="return_and_regional_anomalies",
                category="business_rule",
                status="fail",
                passed=False,
                severity="high",
                issue_count=issue_count,
                affected_rate=rate,
                summary=f"Severe product return spikes detected ({len(severe_products)} products >=25pp above baseline or >=50%).",
                details=details,
                sample_records=sample_records,
            )

        if issue_count > 0:
            return QualityCheckResult(
                check_name="return_and_regional_anomalies",
                category="business_rule",
                status="warn",
                passed=True,
                severity="medium",
                issue_count=issue_count,
                affected_rate=rate,
                summary=(
                    f"Detected {len(product_anomalies_list)} product return anomalies, "
                    f"{len(mom_anomalies)} MoM shifts, and {len(regional_anomalies_list)} regional deviations."
                ),
                details=details,
                sample_records=sample_records,
            )

        return QualityCheckResult(
            check_name="return_and_regional_anomalies",
            category="business_rule",
            status="pass",
            passed=True,
            severity="info",
            issue_count=0,
            affected_rate=0.0,
            summary="Product return rates and regional/monthly trends are within expected bounds.",
            details=details,
        )

    def run_quality_audit(self) -> QualityReport:
        """Execute all deterministic data quality and anomaly checks and build QualityReport."""
        tables = self._load_tables()
        checks = [
            self._check_nulls(tables),
            self._check_duplicates(tables),
            self._check_validity(tables),
            self._check_transaction_anomalies(tables),
            self._check_return_and_regional_anomalies(tables),
        ]

        total_checks = len(checks)
        failed_checks = sum(1 for c in checks if c.status == "fail")
        warn_checks = sum(1 for c in checks if c.status == "warn")
        total_issues = sum(c.issue_count for c in checks)

        # Deterministic health score in [0, 100]
        score = 100.0
        score -= failed_checks * 15.0
        score -= warn_checks * 4.0
        for check in checks:
            if check.check_name in ("null_checks", "duplicate_checks", "validity_checks") and check.issue_count > 0:
                score -= min(10.0, max(1.0, check.affected_rate * 400.0))
        health_score = round(max(0.0, min(100.0, score)), 2)

        if failed_checks > 0:
            overall_status: Literal["healthy", "warning", "critical"] = "critical"
        elif warn_checks > 0:
            overall_status = "warning"
        else:
            overall_status = "healthy"

        return QualityReport(
            overall_status=overall_status,
            health_score=health_score,
            total_checks=total_checks,
            failed_checks=failed_checks,
            total_issues=total_issues,
            checks=checks,
            generated_at=datetime.now(timezone.utc),
        )

    def get_kpis_summary(self) -> dict[str, Any]:
        """Compute core business KPIs and breakdowns by region and month."""
        tables = self._load_tables()
        tx_df = tables["transactions"]
        reg_df = tables["regions"]

        if tx_df.empty:
            return {
                "gross_sales": 0.0,
                "return_value": 0.0,
                "net_revenue": 0.0,
                "return_rate": 0.0,
                "transaction_count": 0,
                "by_region": [],
                "by_month": [],
            }

        tx = tx_df.copy()
        tx["is_return_bool"] = self._to_bool_series(tx["is_return"])
        tx["status_norm"] = tx["status"].astype(str).str.strip().str.lower()
        tx["qty_num"] = pd.to_numeric(tx["quantity"], errors="coerce").fillna(0.0)
        tx["price_num"] = pd.to_numeric(tx["unit_price"], errors="coerce").fillna(0.0)
        tx["disc_num"] = pd.to_numeric(tx["discount"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
        tx["total_num"] = pd.to_numeric(tx["total_amount"], errors="coerce").fillna(0.0)

        # Gross sales excludes cancelled orders; uses positive line value before return deduction
        non_cancelled = tx["status_norm"] != "cancelled"
        tx["gross_line"] = np.where(
            non_cancelled,
            np.where(
                tx["total_num"] >= 0,
                tx["total_num"],
                (tx["qty_num"] * tx["price_num"] * (1.0 - tx["disc_num"])).round(2),
            ),
            0.0,
        )
        tx["return_line"] = np.where(tx["is_return_bool"], tx["total_num"].abs(), 0.0)
        tx["net_line"] = tx["gross_line"] - tx["return_line"]

        gross_sales = round(float(tx["gross_line"].sum()), 2)
        return_value = round(float(tx["return_line"].sum()), 2)
        net_revenue = round(gross_sales - return_value, 2)
        transaction_count = int(len(tx))
        return_rate = round(float(tx["is_return_bool"].mean()), 4)

        # Breakdown by region
        reg_merged = tx.merge(
            reg_df[["id", "name", "country_code"]],
            left_on="region_id",
            right_on="id",
            how="left",
            suffixes=("", "_reg"),
        )
        reg_merged["name"] = reg_merged["name"].fillna("Unknown")
        reg_merged["country_code"] = reg_merged["country_code"].fillna("XX")

        by_region_df = (
            reg_merged.groupby(["region_id", "name", "country_code"], as_index=False)
            .agg(
                gross_sales=("gross_line", "sum"),
                return_value=("return_line", "sum"),
                net_revenue=("net_line", "sum"),
                return_rate=("is_return_bool", "mean"),
                transaction_count=("id", "count"),
            )
            .sort_values("net_revenue", ascending=False)
        )
        by_region = [
            {
                "region_id": int(r["region_id"]),
                "region_name": str(r["name"]),
                "country_code": str(r["country_code"]),
                "gross_sales": round(float(r["gross_sales"]), 2),
                "return_value": round(float(r["return_value"]), 2),
                "net_revenue": round(float(r["net_revenue"]), 2),
                "return_rate": round(float(r["return_rate"]), 4),
                "transaction_count": int(r["transaction_count"]),
            }
            for _, r in by_region_df.iterrows()
        ]

        # Breakdown by month
        tx["month"] = pd.to_datetime(tx["order_date"], errors="coerce").dt.to_period("M").astype(str)
        by_month_df = (
            tx[tx["month"] != "NaT"]
            .groupby("month", as_index=False)
            .agg(
                gross_sales=("gross_line", "sum"),
                return_value=("return_line", "sum"),
                net_revenue=("net_line", "sum"),
                return_rate=("is_return_bool", "mean"),
                transaction_count=("id", "count"),
            )
            .sort_values("month", ascending=True)
        )
        by_month = [
            {
                "month": str(r["month"]),
                "gross_sales": round(float(r["gross_sales"]), 2),
                "return_value": round(float(r["return_value"]), 2),
                "net_revenue": round(float(r["net_revenue"]), 2),
                "return_rate": round(float(r["return_rate"]), 4),
                "transaction_count": int(r["transaction_count"]),
            }
            for _, r in by_month_df.iterrows()
        ]

        return {
            "gross_sales": gross_sales,
            "return_value": return_value,
            "net_revenue": net_revenue,
            "return_rate": return_rate,
            "transaction_count": transaction_count,
            "by_region": by_region,
            "by_month": by_month,
        }
