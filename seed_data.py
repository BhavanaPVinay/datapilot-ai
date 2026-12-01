"""Deterministic synthetic dataset generator for DataPilot AI."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
from sqlalchemy import delete, func, insert, select
from sqlalchemy.engine import Engine

from db import Customer, Product, Region, Transaction, get_session, init_db

DEFAULT_SEED = 42
ANCHOR_END_DATE = date(2026, 11, 30)
LOOKBACK_DAYS = 456  # ~15 months (5 quarters) ending 2026-11-30

REGIONS_CATALOG: list[tuple[str, str]] = [
    ("London & South East", "GB"),
    ("Midlands & Wales", "GB"),
    ("North & Scotland", "GB"),
    ("DACH Europe", "DE"),
    ("France & Benelux", "FR"),
    ("North America East", "US"),
    ("North America West", "US"),
    ("APAC Hub", "SG"),
]

# (sku, name, category, unit_price, return_rate_baseline)
PRODUCTS_CATALOG: list[tuple[str, str, str, float, float]] = [
    ("DP-ELC-101", "ProBook USB-C Dock", "Electronics", 149.99, 0.04),
    ("DP-ELC-102", "UltraView 27 4K Monitor", "Electronics", 389.00, 0.03),
    ("DP-ELC-103", "AeroPulse Wireless Headset", "Electronics", 119.50, 0.22),  # high-return SKU
    ("DP-ELC-104", "SmartBand Gen3 Wearable", "Electronics", 89.00, 0.26),     # high-return SKU
    ("DP-ELC-105", "ThunderBolt NVMe Enclosure", "Electronics", 74.99, 0.05),
    ("DP-OFF-201", "ErgoMesh Task Chair", "Office Furniture", 329.00, 0.04),
    ("DP-OFF-202", "SitStand Dual Motor Desk", "Office Furniture", 549.00, 0.03),
    ("DP-OFF-203", "Acoustic Desk Partition", "Office Furniture", 125.00, 0.02),
    ("DP-OFF-204", "LED Architect Task Lamp", "Office Furniture", 64.50, 0.03),
    ("DP-ACC-301", "Mechanical Tactile Keyboard", "Accessories", 134.00, 0.04),
    ("DP-ACC-302", "Precision Vertical Mouse", "Accessories", 59.99, 0.05),
    ("DP-ACC-303", "Braided GaN 100W Charger", "Accessories", 49.00, 0.03),
    ("DP-ACC-304", "Aluminum Laptop Riser", "Accessories", 39.50, 0.02),
    ("DP-APP-401", "Merino Commuter Jacket", "Corporate Apparel", 165.00, 0.19),  # high-return SKU
    ("DP-APP-402", "TechFleece Quarter-Zip", "Corporate Apparel", 78.00, 0.11),
    ("DP-APP-403", "Weatherproof Commuter Pack", "Corporate Apparel", 112.00, 0.04),
    ("DP-SW-501", "DataPilot Team License (Annual)", "Software & Services", 499.00, 0.01),
    ("DP-SW-502", "Cloud Backup Add-on (1TB)", "Software & Services", 120.00, 0.01),
    ("DP-SW-503", "Onboarding & Audit Pack", "Software & Services", 850.00, 0.02),
    ("DP-SW-504", "Priority Hardware Care", "Software & Services", 95.00, 0.02),
]

CUSTOMER_SEGMENTS = ["Enterprise", "Mid-Market", "SMB", "Consumer"]
SEGMENT_WEIGHTS = [0.15, 0.25, 0.35, 0.25]

# Monthly seasonality multipliers (Jan=1 .. Dec=12) creating realistic Q1 dips & Q4 peaks
MONTHLY_SEASONALITY: dict[int, float] = {
    1: 0.58,   # Jan post-holiday dip
    2: 0.64,   # Feb seasonal dip
    3: 0.92,
    4: 0.95,
    5: 1.00,
    6: 1.08,   # Mid-year quarter close
    7: 0.88,
    8: 0.78,   # Aug summer dip
    9: 1.05,
    10: 1.15,
    11: 1.45,  # Black Friday / Q4 peak
    12: 1.38,  # Year-end peak
}


def _build_date_distribution(rng: np.random.Generator, count: int) -> list[date]:
    """Sample deterministic order dates over LOOKBACK_DAYS with seasonal weighting."""
    start_date = ANCHOR_END_DATE - timedelta(days=LOOKBACK_DAYS - 1)
    all_dates = [start_date + timedelta(days=offset) for offset in range(LOOKBACK_DAYS)]
    weights = np.array([MONTHLY_SEASONALITY[d.month] for d in all_dates], dtype=np.float64)
    probs = weights / weights.sum()
    chosen_indices = rng.choice(len(all_dates), size=count, replace=True, p=probs)
    return [all_dates[int(idx)] for idx in chosen_indices]


def seed_database(
    engine: Engine,
    num_transactions: int = 5000,
    force: bool = False,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Populate regions, products, customers, and transactions deterministically.

    Idempotent by default: if rows already exist in transactions (or core tables)
    and force=False, skips seeding and returns existing counts.
    """
    init_db(engine)

    with get_session(engine) as session:
        existing_tx_count = session.scalar(select(func.count(Transaction.id))) or 0
        existing_region_count = session.scalar(select(func.count(Region.id))) or 0
        if not force and (existing_tx_count > 0 or existing_region_count > 0):
            return {
                "seeded": False,
                "regions": int(existing_region_count),
                "products": int(session.scalar(select(func.count(Product.id))) or 0),
                "customers": int(session.scalar(select(func.count(Customer.id))) or 0),
                "transactions": int(existing_tx_count),
            }

        if force:
            session.execute(delete(Transaction))
            session.execute(delete(Customer))
            session.execute(delete(Product))
            session.execute(delete(Region))
            session.commit()

        rng = np.random.default_rng(seed)

        # 1. Insert regions
        region_rows = [
            {"name": name, "country_code": code}
            for name, code in REGIONS_CATALOG
        ]
        session.execute(insert(Region), region_rows)
        session.flush()
        regions = session.scalars(select(Region).order_by(Region.id)).all()
        region_ids = [r.id for r in regions]
        # Give UK & DACH slightly higher traffic weights
        region_probs = np.array([0.24, 0.12, 0.10, 0.14, 0.10, 0.12, 0.10, 0.08], dtype=np.float64)
        region_probs = region_probs / region_probs.sum()

        # 2. Insert products
        product_rows = [
            {
                "sku": sku,
                "name": name,
                "category": category,
                "unit_price": price,
                "return_rate_baseline": ret_rate,
            }
            for sku, name, category, price, ret_rate in PRODUCTS_CATALOG
        ]
        session.execute(insert(Product), product_rows)
        session.flush()
        products = session.scalars(select(Product).order_by(Product.id)).all()

        # 3. Insert customers
        num_customers = max(250, min(1000, num_transactions // 10))
        customer_rows: list[dict[str, Any]] = []
        signup_anchor = ANCHOR_END_DATE - timedelta(days=900)
        for _ in range(num_customers):
            seg = str(rng.choice(CUSTOMER_SEGMENTS, p=SEGMENT_WEIGHTS))
            reg_id = int(rng.choice(region_ids, p=region_probs))
            signup_offset = int(rng.integers(0, 840))
            is_active = bool(rng.random() < 0.91)
            customer_rows.append(
                {
                    "segment": seg,
                    "region_id": reg_id,
                    "signup_date": signup_anchor + timedelta(days=signup_offset),
                    "is_active": is_active,
                }
            )
        session.execute(insert(Customer), customer_rows)
        session.flush()
        customers = session.scalars(select(Customer).order_by(Customer.id)).all()

        # 4. Generate transactions
        order_dates = _build_date_distribution(rng, num_transactions)
        discount_choices = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.25], dtype=np.float64)
        discount_probs = np.array([0.55, 0.15, 0.14, 0.08, 0.05, 0.03], dtype=np.float64)

        customer_ids = np.array([c.id for c in customers], dtype=np.int64)
        customer_region_map = {c.id: c.region_id for c in customers}
        customer_segment_map = {c.id: c.segment for c in customers}
        num_products = len(products)

        tx_rows: list[dict[str, Any]] = []
        for idx in range(num_transactions):
            cust_id = int(rng.choice(customer_ids))
            segment = customer_segment_map[cust_id]
            # 85% orders in customer's home region, 15% cross-region
            if rng.random() < 0.85:
                reg_id = customer_region_map[cust_id]
            else:
                reg_id = int(rng.choice(region_ids, p=region_probs))

            product = products[int(rng.integers(0, num_products))]
            o_date = order_dates[idx]

            # Quantity by segment, with occasional bulk outliers
            if segment == "Enterprise":
                qty = int(rng.integers(2, 16))
            elif segment == "Mid-Market":
                qty = int(rng.integers(1, 9))
            elif segment == "SMB":
                qty = int(rng.integers(1, 5))
            else:
                qty = int(rng.integers(1, 3))

            unit_price = float(product.unit_price)
            discount = float(rng.choice(discount_choices, p=discount_probs))

            # Effective return probability (elevated during Q3 2026 quality incident on wearables/headset)
            ret_prob = float(product.return_rate_baseline)
            if product.sku in ("DP-ELC-103", "DP-ELC-104") and o_date >= date(2026, 7, 1):
                ret_prob = min(0.45, ret_prob * 1.45)

            roll = float(rng.random())
            is_anomaly = (idx % 97 == 0)  # ~1% realistic edge/anomaly rows

            if is_anomaly:
                anomaly_kind = idx % 3
                if anomaly_kind == 0:
                    # Bulk outlier order
                    qty = int(rng.integers(25, 65))
                    discount = 0.30
                    is_return = False
                    status = "completed"
                    total_amount = round(qty * unit_price * (1.0 - discount), 2)
                elif anomaly_kind == 1:
                    # Full promotional credit / zero-net order
                    discount = 1.0
                    is_return = False
                    status = "completed"
                    total_amount = 0.0
                else:
                    # Negative refund/chargeback adjustment
                    is_return = True
                    status = "refunded"
                    total_amount = round(-abs(qty * unit_price * (1.0 - discount)), 2)
            else:
                is_return = roll < ret_prob
                if is_return:
                    status = "returned" if rng.random() < 0.72 else "refunded"
                    total_amount = round(qty * unit_price * (1.0 - discount), 2)
                elif roll < ret_prob + 0.03:
                    status = "cancelled"
                    total_amount = 0.0
                elif roll < ret_prob + 0.05:
                    status = "pending"
                    total_amount = round(qty * unit_price * (1.0 - discount), 2)
                else:
                    status = "completed"
                    total_amount = round(qty * unit_price * (1.0 - discount), 2)

            tx_rows.append(
                {
                    "order_ref": f"ORD-{o_date.strftime('%Y%m')}-{idx + 1:06d}",
                    "customer_id": cust_id,
                    "product_id": product.id,
                    "region_id": reg_id,
                    "order_date": o_date,
                    "quantity": qty,
                    "unit_price": unit_price,
                    "discount": discount,
                    "total_amount": total_amount,
                    "is_return": is_return,
                    "status": status,
                }
            )

        # Insert in chunks to stay well below SQLite/Postgres parameter limits
        chunk_size = 1000
        for start in range(0, len(tx_rows), chunk_size):
            session.execute(insert(Transaction), tx_rows[start : start + chunk_size])

        session.commit()

        return {
            "seeded": True,
            "regions": len(regions),
            "products": len(products),
            "customers": len(customers),
            "transactions": len(tx_rows),
        }
