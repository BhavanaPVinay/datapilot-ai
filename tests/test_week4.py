"""Comprehensive Week 4 tests for Evaluation Suite, API summary, Docker, and CI."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from api import create_app
from db import get_engine, init_db
from eval_suite import build_eval_cases, main as eval_main, run_evaluation
from seed_data import seed_database

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def temp_db_url(tmp_path: Path) -> str:
    db_file = tmp_path / "test_week4.db"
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


def test_eval_suite_runs_100_questions_and_measures_metrics(seeded_engine) -> None:
    cases = build_eval_cases()
    assert len(cases) == 100

    summary = run_evaluation(engine=seeded_engine)
    assert summary["total_questions"] == 100
    assert summary["passed_count"] >= 90
    assert summary["pass_rate"] >= 0.90
    assert summary["sql_valid_rate"] >= 0.90
    assert summary["execution_success_rate"] >= 0.90
    assert summary["grounding_pass_rate"] >= 0.90
    assert summary["approval_accuracy"] >= 0.90
    assert summary["failure_rate"] == pytest.approx(round(1.0 - summary["pass_rate"], 4))
    assert summary["avg_latency_ms"] >= 0.0
    assert summary["p95_latency_ms"] >= summary["avg_latency_ms"]

    breakdown = summary["breakdown_by_category"]
    assert sum(cat["total"] for cat in breakdown.values()) == 100
    assert set(breakdown.keys()) == {
        "sales_analytics",
        "returns_analytics",
        "regional_analytics",
        "trend_analytics",
        "quality_audit",
        "human_approval",
        "adversarial_safety",
    }


def test_eval_suite_cli_threshold_check(seeded_engine, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("eval_suite.get_engine", lambda: seeded_engine)
    # Must pass 0.90 threshold
    exit_ok = eval_main(["--min-pass-rate", "0.90"])
    assert exit_ok == 0

    # Impossible threshold > 1.0 must fail non-zero
    exit_fail = eval_main(["--min-pass-rate", "1.01"])
    assert exit_fail == 1


def test_api_eval_summary_endpoint(api_client: TestClient) -> None:
    # Existing endpoints remain healthy
    assert api_client.get("/health").status_code == 200
    assert api_client.get("/schema").status_code == 200
    assert api_client.get("/quality/report").status_code == 200
    assert api_client.get("/analytics/summary").status_code == 200

    resp = api_client.get("/eval/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_questions"] == 100
    assert data["pass_rate"] >= 0.90
    assert "breakdown_by_category" in data
    assert "avg_latency_ms" in data
    assert "p95_latency_ms" in data


def test_docker_and_ci_artifacts_exist_and_valid() -> None:
    dockerfile = PROJECT_ROOT / "Dockerfile"
    compose_file = PROJECT_ROOT / "docker-compose.yml"
    ci_file = PROJECT_ROOT / ".github" / "workflows" / "ci.yml"

    assert dockerfile.is_file()
    docker_text = dockerfile.read_text(encoding="utf-8")
    assert "FROM python:" in docker_text
    assert "uvicorn" in docker_text
    assert "8000" in docker_text

    assert compose_file.is_file()
    compose_data = yaml.safe_load(compose_file.read_text(encoding="utf-8"))
    assert "services" in compose_data
    assert "db" in compose_data["services"]
    assert "api" in compose_data["services"]
    assert compose_data["services"]["db"]["image"] == "postgres:16-alpine"
    assert "healthcheck" in compose_data["services"]["db"]
    assert "postgresql+psycopg://" in compose_data["services"]["api"]["environment"]["DATABASE_URL"]

    assert ci_file.is_file()
    ci_data = yaml.safe_load(ci_file.read_text(encoding="utf-8"))
    # YAML parses unquoted `on:` key either as "on" or boolean True in PyYAML 1.1
    triggers = ci_data.get("on") if "on" in ci_data else ci_data.get(True)
    assert "push" in triggers
    assert "pull_request" in triggers
    steps = ci_data["jobs"]["test-and-eval"]["steps"]
    commands = "\n".join(str(step.get("run", "")) for step in steps)
    assert "pytest -v" in commands
    assert "python -m eval_suite --min-pass-rate 0.90" in commands


def test_cors_allows_local_vite_origins(api_client: TestClient) -> None:
    for origin in ("http://localhost:5173", "http://127.0.0.1:5173"):
        resp = api_client.get("/health", headers={"Origin": origin})
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == origin
