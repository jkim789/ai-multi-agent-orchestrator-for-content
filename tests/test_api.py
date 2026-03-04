"""Tests for FastAPI endpoints."""

import pytest
from fastapi.testclient import TestClient

import main as main_module
from main import app
from database.db import init_db


@pytest.fixture(autouse=True)
def setup_db(tmp_path, monkeypatch):
    """Set up a temporary database and auth config for each test."""
    db_path = str(tmp_path / "test.db")
    monkeypatch.setenv("DATABASE_PATH", db_path)

    # Configure a permissive but realistic rate limit for tests.
    monkeypatch.setattr(main_module, "RATE_LIMIT_MAX_REQUESTS", 1000)
    monkeypatch.setattr(main_module, "RATE_LIMIT_WINDOW_SECONDS", 60)
    main_module._reset_rate_limit_state()

    # Ensure the access-code gate is enabled and consistent for all tests.
    monkeypatch.setenv("APP_ACCESS_CODE", "test-access-code")
    main_module.APP_ACCESS_CODE = "test-access-code"

    import database.db as db_module

    db_module.DATABASE_PATH = db_path
    init_db()


@pytest.fixture
def client():
    """Create a test client for the FastAPI app with auth header."""
    return TestClient(app, headers={"X-Access-Code": "test-access-code"})


def test_health_endpoint(client):
    """GET /api/health returns healthy status with expected fields."""
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert data["version"] == "1.0.0"
    assert "Researcher" in data["agents"]
    assert "Writer" in data["agents"]
    assert "Editor" in data["agents"]
    assert "research-tools" in data["mcp_servers"]


def test_create_task(client):
    """POST /api/tasks creates a task and returns 202."""
    res = client.post("/api/tasks", json={
        "topic": "Test topic for unit tests",
        "require_approval": False,
        "custom_instructions": "",
    })
    assert res.status_code == 202
    data = res.json()
    assert "task_id" in data
    assert data["status"] == "processing"
    assert "created_at" in data


def test_create_task_with_approval(client):
    """POST /api/tasks with approval flag returns 202."""
    res = client.post("/api/tasks", json={
        "topic": "Approval test topic",
        "require_approval": True,
    })
    assert res.status_code == 202
    data = res.json()
    assert data["status"] == "processing"


def test_create_task_validation(client):
    """POST /api/tasks with invalid body returns 422."""
    res = client.post("/api/tasks", json={"topic": ""})
    assert res.status_code == 422


def test_create_task_rate_limit(client, monkeypatch):
    """POST /api/tasks returns 429 when per-IP rate limit is exceeded."""
    monkeypatch.setattr(main_module, "RATE_LIMIT_MAX_REQUESTS", 1)
    monkeypatch.setattr(main_module, "RATE_LIMIT_WINDOW_SECONDS", 60)
    main_module._reset_rate_limit_state()

    first = client.post("/api/tasks", json={"topic": "First request"})
    assert first.status_code == 202

    second = client.post("/api/tasks", json={"topic": "Second request"})
    assert second.status_code == 429
    assert "Retry-After" in second.headers


def test_list_tasks(client):
    """GET /api/tasks returns a list."""
    res = client.get("/api/tasks")
    assert res.status_code == 200
    assert isinstance(res.json(), list)


def test_get_task_not_found(client):
    """GET /api/tasks/{id} returns 404 for nonexistent task."""
    res = client.get("/api/tasks/nonexistent-id")
    assert res.status_code == 404


def test_get_task_detail(client):
    """GET /api/tasks/{id} returns task detail after creation."""
    create_res = client.post("/api/tasks", json={"topic": "Detail test"})
    task_id = create_res.json()["task_id"]

    res = client.get(f"/api/tasks/{task_id}")
    assert res.status_code == 200
    data = res.json()
    assert data["task_id"] == task_id
    assert data["topic"] == "Detail test"


def test_get_traces(client):
    """GET /api/tasks/{id}/traces returns trace list."""
    create_res = client.post("/api/tasks", json={"topic": "Trace test"})
    task_id = create_res.json()["task_id"]

    res = client.get(f"/api/tasks/{task_id}/traces")
    assert res.status_code == 200
    assert isinstance(res.json(), list)


def test_get_traces_not_found(client):
    """GET /api/tasks/{id}/traces returns 404 for nonexistent task."""
    res = client.get("/api/tasks/nonexistent-id/traces")
    assert res.status_code == 404


def test_approve_wrong_status(client):
    """POST /api/tasks/{id}/approve returns 400 if not awaiting approval."""
    create_res = client.post("/api/tasks", json={"topic": "Approve wrong status"})
    task_id = create_res.json()["task_id"]

    res = client.post(f"/api/tasks/{task_id}/approve", json={"approved": True, "feedback": ""})
    assert res.status_code == 400


def test_reject_wrong_status(client):
    """POST /api/tasks/{id}/reject returns 400 if not awaiting approval."""
    create_res = client.post("/api/tasks", json={"topic": "Reject wrong status"})
    task_id = create_res.json()["task_id"]

    res = client.post(f"/api/tasks/{task_id}/reject", json={"approved": False, "feedback": "needs work"})
    assert res.status_code == 400


def test_root_serves_html(client):
    """GET / returns the frontend HTML page."""
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
