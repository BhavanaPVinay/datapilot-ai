"""Database configuration, ORM models, and session/engine helpers for DataPilot AI."""

from __future__ import annotations

import os
from datetime import date
from typing import Optional

from sqlalchemy import (
    Boolean,
    Date,
    Float,
    ForeignKey,
    Integer,
    String,
    create_engine,
    event,
    inspect,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

DEFAULT_DATABASE_URL = "sqlite:///./datapilot_dev.db"


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


class Region(Base):
    """Geographic sales region."""

    __tablename__ = "regions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False, unique=True)
    country_code: Mapped[str] = mapped_column(String(10), nullable=False, index=True)

    customers: Mapped[list["Customer"]] = relationship(back_populates="region")
    transactions: Mapped[list["Transaction"]] = relationship(back_populates="region")


class Product(Base):
    """Catalog product with baseline return rate expectation."""

    __tablename__ = "products"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sku: Mapped[str] = mapped_column(String(50), nullable=False, unique=True, index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    category: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    unit_price: Mapped[float] = mapped_column(Float, nullable=False)
    return_rate_baseline: Mapped[float] = mapped_column(Float, nullable=False)

    transactions: Mapped[list["Transaction"]] = relationship(back_populates="product")


class Customer(Base):
    """Customer account belonging to a segment and region."""

    __tablename__ = "customers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    segment: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    region_id: Mapped[int] = mapped_column(ForeignKey("regions.id"), nullable=False, index=True)
    signup_date: Mapped[date] = mapped_column(Date, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    region: Mapped["Region"] = relationship(back_populates="customers")
    transactions: Mapped[list["Transaction"]] = relationship(back_populates="customer")


class Transaction(Base):
    """Order line / sales transaction fact table."""

    __tablename__ = "transactions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_ref: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), nullable=False, index=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id"), nullable=False, index=True)
    region_id: Mapped[int] = mapped_column(ForeignKey("regions.id"), nullable=False, index=True)
    order_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    unit_price: Mapped[float] = mapped_column(Float, nullable=False)
    discount: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    total_amount: Mapped[float] = mapped_column(Float, nullable=False)
    is_return: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)

    customer: Mapped["Customer"] = relationship(back_populates="transactions")
    product: Mapped["Product"] = relationship(back_populates="transactions")
    region: Mapped["Region"] = relationship(back_populates="transactions")


def get_database_url() -> str:
    """Return DATABASE_URL from the environment or the local SQLite default."""
    url = os.getenv("DATABASE_URL", "").strip()
    return url if url else DEFAULT_DATABASE_URL


def get_engine(database_url: Optional[str] = None) -> Engine:
    """Create a SQLAlchemy Engine for SQLite or PostgreSQL (postgresql+psycopg://)."""
    url = (database_url or get_database_url()).strip()
    is_sqlite = url.startswith("sqlite")

    engine_kwargs: dict = {"future": True}
    if is_sqlite:
        engine_kwargs["connect_args"] = {"check_same_thread": False}
    else:
        engine_kwargs["pool_pre_ping"] = True

    engine = create_engine(url, **engine_kwargs)

    if is_sqlite:
        @event.listens_for(engine, "connect")
        def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def init_db(engine: Optional[Engine] = None) -> Engine:
    """Initialize all relational tables in the target database and return the engine."""
    target_engine = engine or get_engine()
    Base.metadata.create_all(bind=target_engine)
    return target_engine


def get_session(engine: Optional[Engine] = None) -> Session:
    """Create and return a new SQLAlchemy ORM Session."""
    target_engine = engine or get_engine()
    session_factory = sessionmaker(
        bind=target_engine,
        autoflush=False,
        expire_on_commit=False,
    )
    return session_factory()


def get_schema_metadata(engine: Optional[Engine] = None) -> dict[str, list[dict[str, object]]]:
    """Inspect and return table names and column metadata from the database."""
    target_engine = engine or get_engine()
    inspector = inspect(target_engine)
    schema: dict[str, list[dict[str, object]]] = {}

    for table_name in inspector.get_table_names():
        pk_columns = set(inspector.get_pk_constraint(table_name).get("constrained_columns") or [])
        fk_map: dict[str, str] = {}
        for fk in inspector.get_foreign_keys(table_name):
            referred_table = fk.get("referred_table")
            referred_cols = fk.get("referred_columns") or []
            for idx, col_name in enumerate(fk.get("constrained_columns") or []):
                ref_col = referred_cols[idx] if idx < len(referred_cols) else ""
                fk_map[col_name] = f"{referred_table}.{ref_col}" if referred_table else ""

        columns = []
        for col in inspector.get_columns(table_name):
            col_name = str(col["name"])
            col_info: dict[str, object] = {
                "name": col_name,
                "type": str(col["type"]),
                "nullable": bool(col.get("nullable", True)),
                "primary_key": col_name in pk_columns,
            }
            if col_name in fk_map:
                col_info["foreign_key"] = fk_map[col_name]
            columns.append(col_info)
        schema[table_name] = columns

    return schema
