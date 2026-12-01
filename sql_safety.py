"""SQL safety validation and read-only query execution using sqlglot."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Optional

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError
from sqlalchemy import text
from sqlalchemy.engine import Engine

BLOCKED_AST_NODE_NAMES: tuple[str, ...] = (
    "Insert",
    "Update",
    "Delete",
    "Drop",
    "Alter",
    "Create",
    "Command",
    "Pragma",
    "Attach",
    "Detach",
    "Grant",
    "Revoke",
    "TruncateTable",
    "Merge",
    "Set",
    "Transaction",
    "Commit",
    "Rollback",
    "Copy",
    "LoadData",
    "Use",
)

BLOCKED_AST_TYPES: tuple[type[exp.Expression], ...] = tuple(
    node_cls
    for name in BLOCKED_AST_NODE_NAMES
    if (node_cls := getattr(exp, name, None)) is not None
)

BLOCKED_COMMAND_KEYWORDS: frozenset[str] = frozenset(
    {
        "INSERT",
        "UPDATE",
        "DELETE",
        "DROP",
        "ALTER",
        "TRUNCATE",
        "CREATE",
        "GRANT",
        "REVOKE",
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "REPLACE",
        "MERGE",
        "COPY",
        "CALL",
        "EXEC",
        "EXECUTE",
        "VACUUM",
        "REINDEX",
        "SET",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
    }
)

ALLOWED_ROOT_TYPES: tuple[type[exp.Expression], ...] = tuple(
    cls
    for cls in (
        getattr(exp, "Select", None),
        getattr(exp, "Union", None),
        getattr(exp, "Intersect", None),
        getattr(exp, "Except", None),
        getattr(exp, "Subquery", None),
    )
    if cls is not None
)


class SQLSafetyError(ValueError):
    """Raised when a SQL query fails read-only safety validation."""


@dataclass
class SQLValidationResult:
    """Structured result returned by SQLSafetyValidator.validate()."""

    is_valid: bool
    safe_sql: str
    reason: str
    warnings: list[str] = field(default_factory=list)


class SQLSafetyValidator:
    """Validates that SQL queries are single, read-only SELECT statements with bounded LIMIT."""

    def __init__(self, max_rows: int = 500, dialect: Optional[str] = None) -> None:
        if max_rows <= 0:
            raise ValueError("max_rows must be a positive integer.")
        self.max_rows = max_rows
        self.dialect = dialect

    def validate(self, sql: str, max_rows: Optional[int] = None) -> SQLValidationResult:
        """Parse and validate a SQL query, enforcing read-only access and a row limit."""
        effective_max_rows = max_rows if max_rows is not None else self.max_rows
        if effective_max_rows <= 0:
            return SQLValidationResult(
                is_valid=False,
                safe_sql="",
                reason="max_rows must be a positive integer.",
                warnings=[],
            )

        if not isinstance(sql, str) or not sql.strip():
            return SQLValidationResult(
                is_valid=False,
                safe_sql="",
                reason="SQL query cannot be empty.",
                warnings=[],
            )

        try:
            parsed = sqlglot.parse(sql, read=self.dialect)
        except ParseError as exc:
            return SQLValidationResult(
                is_valid=False,
                safe_sql="",
                reason=f"SQL syntax error: {exc}",
                warnings=[],
            )

        statements = [stmt for stmt in parsed if stmt is not None]
        if not statements:
            return SQLValidationResult(
                is_valid=False,
                safe_sql="",
                reason="SQL query contains no executable statements.",
                warnings=[],
            )

        if len(statements) > 1:
            return SQLValidationResult(
                is_valid=False,
                safe_sql="",
                reason="Multiple SQL statements are not allowed.",
                warnings=[],
            )

        stmt = statements[0]

        # Reject anything whose root is not a read-only query expression
        if not isinstance(stmt, ALLOWED_ROOT_TYPES):
            stmt_name = type(stmt).__name__.upper()
            return SQLValidationResult(
                is_valid=False,
                safe_sql="",
                reason=f"Only read-only SELECT queries are allowed (got {stmt_name}).",
                warnings=[],
            )

        # Deep AST walk to block any nested DML/DDL/admin expressions (e.g. inside CTEs)
        for node in stmt.walk():
            if isinstance(node, BLOCKED_AST_TYPES):
                node_name = type(node).__name__.upper()
                if isinstance(node, exp.Command):
                    cmd_head = str(node.this or "").strip().upper()
                    node_name = cmd_head or "COMMAND"
                return SQLValidationResult(
                    is_valid=False,
                    safe_sql="",
                    reason=f"Disallowed SQL operation detected: {node_name}.",
                    warnings=[],
                )

            if isinstance(node, exp.Select):
                if node.args.get("into") is not None:
                    return SQLValidationResult(
                        is_valid=False,
                        safe_sql="",
                        reason="SELECT INTO is not allowed in read-only mode.",
                        warnings=[],
                    )
                if node.args.get("locks"):
                    return SQLValidationResult(
                        is_valid=False,
                        safe_sql="",
                        reason="Row-locking clauses (FOR UPDATE/SHARE) are not allowed.",
                        warnings=[],
                    )

        # Check leading keyword safety as an additional guard against unparsed commands
        first_token = self._first_meaningful_token(stmt)
        if first_token in BLOCKED_COMMAND_KEYWORDS:
            return SQLValidationResult(
                is_valid=False,
                safe_sql="",
                reason=f"Disallowed SQL statement: {first_token}.",
                warnings=[],
            )

        # Enforce maximum row limit
        warnings: list[str] = []
        bounded_stmt, limit_error = self._enforce_limit(stmt, effective_max_rows, warnings)
        if limit_error is not None:
            return SQLValidationResult(
                is_valid=False,
                safe_sql="",
                reason=limit_error,
                warnings=warnings,
            )

        safe_sql = bounded_stmt.sql(dialect=self.dialect)
        return SQLValidationResult(
            is_valid=True,
            safe_sql=safe_sql,
            reason="Query validated as read-only SELECT.",
            warnings=warnings,
        )

    @staticmethod
    def _first_meaningful_token(stmt: exp.Expression) -> str:
        rendered = stmt.sql().lstrip()
        if not rendered:
            return ""
        return rendered.split(None, 1)[0].upper()

    @staticmethod
    def _enforce_limit(
        stmt: exp.Expression,
        max_rows: int,
        warnings: list[str],
    ) -> tuple[exp.Expression, Optional[str]]:
        limit_node = stmt.args.get("limit") if hasattr(stmt, "args") else None

        if isinstance(stmt, exp.Select):
            if limit_node is None:
                warnings.append(f"Applied default LIMIT {max_rows}.")
                return stmt.limit(max_rows, copy=True), None

            limit_expr = limit_node.expression
            if isinstance(limit_expr, exp.Literal) and not limit_expr.is_string:
                try:
                    requested_limit = int(limit_expr.this)
                except (TypeError, ValueError):
                    requested_limit = None

                if requested_limit is not None:
                    if requested_limit < 0:
                        return stmt, "LIMIT must be non-negative."
                    if requested_limit > max_rows:
                        warnings.append(
                            f"Clamped LIMIT from {requested_limit} to {max_rows}."
                        )
                        return stmt.limit(max_rows, copy=True), None
                    return stmt, None

            # Non-literal LIMIT (e.g., LIMIT ALL or arithmetic expression) -> wrap safely
            warnings.append(f"Wrapped query with outer LIMIT {max_rows}.")
            wrapped = exp.select("*").from_(stmt.subquery(alias="_datapilot_q")).limit(max_rows)
            return wrapped, None

        # Union / Intersect / Except / Subquery: inspect existing limit or wrap safely
        if limit_node is not None:
            limit_expr = limit_node.expression
            if isinstance(limit_expr, exp.Literal) and not limit_expr.is_string:
                try:
                    requested_limit = int(limit_expr.this)
                except (TypeError, ValueError):
                    requested_limit = None
                if requested_limit is not None:
                    if requested_limit < 0:
                        return stmt, "LIMIT must be non-negative."
                    if requested_limit <= max_rows:
                        return stmt, None

        warnings.append(f"Wrapped set/subquery expression with LIMIT {max_rows}.")
        inner = stmt if isinstance(stmt, exp.Subquery) else stmt.subquery(alias="_datapilot_q")
        if isinstance(stmt, exp.Subquery) and not stmt.alias:
            inner = stmt.as_("_datapilot_q")
        wrapped = exp.select("*").from_(inner).limit(max_rows)
        return wrapped, None


def _infer_dialect(engine: Engine) -> Optional[str]:
    dialect_name = (engine.dialect.name or "").lower()
    if "postgres" in dialect_name:
        return "postgres"
    if "sqlite" in dialect_name:
        return "sqlite"
    return None


def _normalize_cell(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    return value


def execute_readonly_query(
    engine: Engine,
    sql: str,
    max_rows: int = 500,
) -> dict[str, Any]:
    """Validate and execute a read-only SQL query against the given SQLAlchemy engine."""
    dialect = _infer_dialect(engine)
    validator = SQLSafetyValidator(max_rows=max_rows, dialect=dialect)
    validation = validator.validate(sql, max_rows=max_rows)
    if not validation.is_valid:
        raise SQLSafetyError(validation.reason)

    with engine.connect() as conn:
        result = conn.execute(text(validation.safe_sql))
        columns = list(result.keys())
        rows = [
            {col: _normalize_cell(val) for col, val in zip(columns, row)}
            for row in result.fetchall()
        ]
        # Ensure no uncommitted transaction state persists
        conn.rollback()

    return {
        "columns": columns,
        "rows": rows,
        "row_count": len(rows),
        "safe_sql": validation.safe_sql,
        "warnings": validation.warnings,
    }
