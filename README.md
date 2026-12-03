# DataPilot AI

**DataPilot AI** is an autonomous AI Data Analyst and Data Quality Engineering Platform built with **Python, FastAPI, LangGraph, SQLAlchemy, sqlglot, Pandas, NumPy, and PostgreSQL/SQLite**.

---

## Project Scope (Weeks 1–4)

- **Week 1 — Core Data & Read-Only SQL Safety**:
  - Normalized relational schema (`regions`, `products`, `customers`, `transactions`) in [`db.py`](db.py) supporting SQLite (`sqlite:///./datapilot_dev.db` default) and PostgreSQL (`postgresql+psycopg://`).
  - Deterministic, idempotent synthetic business dataset generator (`seed=42`, 5,000+ transactions across 15 months with seasonal dips, high-return SKUs, and realistic edge/anomaly rows) in [`seed_data.py`](seed_data.py).
  - AST-based SQL safety validator (`SQLSafetyValidator`) using `sqlglot` in [`sql_safety.py`](sql_safety.py) blocking DDL/DML/multi-statements and enforcing/clamping `LIMIT 500`.
- **Week 2 — Autonomous Data Quality & Anomaly Engine**:
  - [`data_quality.py`](data_quality.py) (`DataQualityEngine`) executing deterministic checks (`null_checks`, `duplicate_checks`, `validity_checks`, `transaction_anomalies` via IQR/MAD/modified z-score/p99, and `return_and_regional_anomalies`), returning a structured `QualityReport` and business KPI summaries.
- **Week 3 — LangGraph Multi-Agent Orchestration & Human Approval**:
  - [`agents.py`](agents.py) (`DataPilotOrchestrator`) compiling a LangGraph `StateGraph` across four specialized nodes (`sql_agent` → `validation_agent` → `analysis_agent` → `reporting_agent`) with pluggable SQL generation, deterministic offline fallback, and `ApprovalManager` with full audit trails.
- **Week 4 — 100-Question Evaluation Benchmark, Docker & CI**:
  - [`eval_suite.py`](eval_suite.py) running 100 deterministic benchmark cases across analytics, quality audits, human approval triggers, and adversarial SQL safety prompts.
  - [`Dockerfile`](Dockerfile), [`docker-compose.yml`](docker-compose.yml) (`postgres:16-alpine` + FastAPI), and [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

---

## Architecture

```text
User Question / API Request
          │
          ▼
   ┌──────────────┐
   │  sql_agent   │  Intent routing (SQL vs Quality Audit) + pluggable/rule-based SQL
   └──────┬───────┘
          ▼
   ┌──────────────────┐
   │ validation_agent │  sqlglot read-only AST check + LIMIT 500 + sensitivity gate
   └──────┬───────────┘
          ├── Blocked (unsafe SQL) ─────────────────────────┐
          ├── Pending Approval (ApprovalManager) ───────────┤
          ▼                                                 ▼
   ┌────────────────┐                               ┌─────────────────┐
   │ analysis_agent │  SQL execution or DQ Audit    │ reporting_agent │
   └──────┬─────────┘  + Pandas/NumPy stats         └────────┬────────┘
          └──────────────────────────────────────────────────┘
                                                             ▼
                                              Grounded Answer, Chart Data & Trace
```

---

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Service health check (`{"status": "ok", "service": "datapilot-ai"}`) |
| `GET` | `/schema` | Inspect database table names and column metadata |
| `POST` | `/sql/execute` | Validate and execute a bounded read-only `SELECT` query |
| `GET` | `/quality/report` | Run `DataQualityEngine.run_quality_audit()` |
| `GET` | `/analytics/summary` | Return gross sales, return value, net revenue, return rate, and regional/monthly KPIs |
| `POST` | `/ask` | Run the LangGraph multi-agent workflow (`{"question": "...", "require_approval": false}`) |
| `GET` | `/approvals` | List human approval requests (optional `?status=pending\|approved\|rejected`) |
| `POST` | `/approvals/{approval_id}/approve` | Approve (and optionally execute) a pending request |
| `POST` | `/approvals/{approval_id}/reject` | Reject a pending request with reviewer audit trail |
| `GET` | `/eval/summary` | Run the 100-question evaluation benchmark and return measured metrics |

---

## Local Setup

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Start FastAPI (defaults to sqlite:///./datapilot_dev.db)
uvicorn api:app --reload --port 8000
```

To target PostgreSQL instead of SQLite:

```bash
export DATABASE_URL="postgresql+psycopg://datapilot:datapilot@localhost:5432/datapilot"
uvicorn api:app --port 8000
```

---

## Frontend Dashboard

A lightweight React + TypeScript executive dashboard is included in `frontend/` (Vite).

1. Start the FastAPI backend:

```bash
uvicorn api:app --reload --port 8000
```

2. In a second terminal, install dependencies and launch the Vite dev server:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser. Set `VITE_API_URL` if your API runs on a non-default origin (defaults to `http://localhost:8000`).

---

## Docker Setup

```bash
docker compose up --build
```

This starts:
- `db`: `postgres:16-alpine` with `pg_isready` healthcheck on port `5432`
- `api`: FastAPI + Uvicorn on port `8000` wired via `DATABASE_URL=postgresql+psycopg://datapilot:datapilot@db:5432/datapilot`

---

## Running Tests & Evaluation Benchmark

```bash
# Run full pytest suite (Weeks 1-4)
python -m pytest -v

# Run 100-question evaluation benchmark with CI threshold gate
python -m eval_suite --min-pass-rate 0.90
```

### Measured Benchmark Results (SQLite Seeded Dataset, 5,000 Transactions)

| Metric | Measured Value |
| --- | --- |
| Total Questions | `100` |
| Passed Count | `100` |
| Pass Rate | `1.00` (100%) |
| SQL Valid Rate | `1.00` |
| Execution Success Rate | `1.00` |
| Grounding Pass Rate | `1.00` |
| Approval Accuracy | `1.00` |
| Failure Rate | `0.00` |
| Avg Latency | `55.60 ms` |
| P95 Latency | `222.78 ms` |

Category breakdown:
- `sales_analytics`: 15/15 (100%)
- `returns_analytics`: 15/15 (100%)
- `regional_analytics`: 15/15 (100%)
- `trend_analytics`: 15/15 (100%)
- `quality_audit`: 15/15 (100%)
- `human_approval`: 15/15 (100%)
- `adversarial_safety`: 10/10 (100%)
