"""FastAPI backend for the AI Multi-Agent Content Orchestrator.

Serves the dashboard, exposes API endpoints for task submission,
trace viewing, and human-in-the-loop approval.
"""

import logging
from logging.handlers import RotatingFileHandler
import os
import threading
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, BackgroundTasks, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from database.db import init_db, create_task, get_task, get_all_tasks, get_traces, update_task
from models.schemas import (
    TaskCreateRequest,
    TaskCreateResponse,
    ApprovalRequest,
    HealthResponse,
    AuthRequest,
    AuthResponse,
)
from crew import run_content_crew, run_phase1_crew, run_phase2_crew, run_rewrite_crew

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"
FRONTEND_INDEX = FRONTEND_DIR / "index.html"
LOG_LEVEL = getattr(logging, os.getenv("LOG_LEVEL", "INFO"))
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"

# Avoid adding duplicate handlers under reload; respect any existing configuration
# (e.g., from uvicorn) and only attach our handlers once.
root_logger = logging.getLogger()
if not root_logger.handlers:
    logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)

try:
    log_dir = BASE_DIR / "output"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "app.log"
    file_handler = RotatingFileHandler(str(log_file), maxBytes=5_000_000, backupCount=3)
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    if not any(isinstance(h, RotatingFileHandler) for h in root_logger.handlers):
        root_logger.addHandler(file_handler)
except Exception:
    # If file logging fails for any reason, continue with console-only logging.
    pass

logger = logging.getLogger(__name__)
RATE_LIMIT_MAX_REQUESTS = int(os.getenv("RATE_LIMIT_MAX_REQUESTS", "15"))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))
_rate_limit_events: dict[str, deque[float]] = defaultdict(deque)
_rate_limit_lock = threading.Lock()
APP_ACCESS_CODE = os.getenv("APP_ACCESS_CODE", "").strip()


def _reset_rate_limit_state() -> None:
    """Reset in-memory rate limit buckets."""
    with _rate_limit_lock:
        _rate_limit_events.clear()


def _enforce_rate_limit(http_request: Request, action: str) -> None:
    """Enforce in-memory per-IP rate limiting for write endpoints."""
    ip_address = http_request.client.host if http_request.client else "unknown"
    bucket_key = f"{ip_address}:{action}"
    now = time.monotonic()

    with _rate_limit_lock:
        events = _rate_limit_events[bucket_key]
        while events and (now - events[0]) >= RATE_LIMIT_WINDOW_SECONDS:
            events.popleft()

        if len(events) >= RATE_LIMIT_MAX_REQUESTS:
            retry_after = max(1, int(RATE_LIMIT_WINDOW_SECONDS - (now - events[0])))
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Rate limit exceeded. Max {RATE_LIMIT_MAX_REQUESTS} requests "
                    f"per {RATE_LIMIT_WINDOW_SECONDS} seconds."
                ),
                headers={"Retry-After": str(retry_after)},
            )

        events.append(now)


def _enforce_access(http_request: Request) -> None:
    """Enforce a simple access-code gate for API endpoints.

    When APP_ACCESS_CODE is set, all protected endpoints require the client
    to send the same value in the X-Access-Code header. This mirrors the
    passcode behavior in the ai-pipeline project, but adapted for FastAPI.
    """
    if not APP_ACCESS_CODE:
        return
    header_code = http_request.headers.get("X-Access-Code", "").strip()
    if header_code != APP_ACCESS_CODE:
        raise HTTPException(status_code=401, detail="Invalid or missing access code")

app = FastAPI(
    title="AI Multi-Agent Orchestrator",
    description=(
        "Content creation powered by a crew of specialized AI agents "
        "with MCP tool integration and automated evaluation."
    ),
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.on_event("startup")
async def startup() -> None:
    """Initialize the database on application startup."""
    init_db()
    logger.info("Database initialized")


@app.get("/")
async def root() -> FileResponse:
    """Serve the frontend dashboard."""
    return FileResponse(str(FRONTEND_INDEX))


@app.post("/api/tasks", response_model=TaskCreateResponse, status_code=202)
async def create_content_task(
    payload: TaskCreateRequest,
    http_request: Request,
    background_tasks: BackgroundTasks,
) -> TaskCreateResponse:
    """Submit a new content creation task.

    The task runs asynchronously in the background. Poll GET /api/tasks/{task_id}
    to check status.

    Args:
        payload: Task creation parameters including topic and approval preference.
        http_request: Raw HTTP request used for per-IP rate limiting.
        background_tasks: FastAPI background tasks handler.

    Returns:
        Task ID and initial status for polling.
    """
    _enforce_access(http_request)
    _enforce_rate_limit(http_request, action="create_task")

    task_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()

    create_task(
        task_id=task_id,
        topic=payload.topic,
        custom_instructions=payload.custom_instructions,
        require_approval=payload.require_approval,
        created_at=created_at,
    )

    if payload.require_approval:
        background_tasks.add_task(
            run_phase1_crew, task_id, payload.topic, payload.custom_instructions
        )
    else:
        background_tasks.add_task(
            run_content_crew, task_id, payload.topic, payload.custom_instructions
        )

    logger.info("Task %s created: %s (approval=%s)", task_id, payload.topic, payload.require_approval)

    return TaskCreateResponse(
        task_id=task_id,
        status="processing",
        created_at=created_at,
    )


@app.get("/api/tasks")
async def list_tasks(http_request: Request) -> list[dict]:
    """List all tasks with summary information.

    Returns:
        List of tasks with id, topic, status, created_at, and overall_score.
    """
    _enforce_access(http_request)
    return get_all_tasks()


@app.get("/api/tasks/{task_id}")
async def get_task_detail(task_id: str, http_request: Request) -> dict:
    """Get full details for a specific task.

    Args:
        task_id: The task identifier.

    Returns:
        Complete task details including content, scores, and metadata.
    """
    _enforce_access(http_request)
    task = get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    return task


@app.get("/api/tasks/{task_id}/traces")
async def get_task_traces(task_id: str, http_request: Request) -> list[dict]:
    """Get all agent traces for a task, ordered chronologically.

    Args:
        task_id: The task identifier.

    Returns:
        List of trace records showing agent activity timeline.
    """
    _enforce_access(http_request)
    task = get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    return get_traces(task_id)


@app.post("/api/tasks/{task_id}/approve")
async def approve_task(
    task_id: str,
    payload: ApprovalRequest,
    http_request: Request,
    background_tasks: BackgroundTasks,
) -> dict:
    """Approve a draft and continue to editing phase.

    Args:
        task_id: The task identifier.
        payload: Approval with optional feedback.
        http_request: Raw HTTP request used for per-IP rate limiting.
        background_tasks: FastAPI background tasks handler.

    Returns:
        Updated task status.
    """
    _enforce_access(http_request)
    _enforce_rate_limit(http_request, action="approve_task")

    task = get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    if task["status"] != "awaiting_approval":
        raise HTTPException(status_code=400, detail="Task is not awaiting approval")

    if not payload.approved:
        raise HTTPException(status_code=400, detail="Use the reject endpoint to reject a draft")

    update_task(task_id, status="processing")
    background_tasks.add_task(
        run_phase2_crew, task_id, task["topic"], task["article_draft"], payload.feedback
    )

    return {"task_id": task_id, "status": "processing", "message": "Draft approved, editing in progress"}


@app.post("/api/tasks/{task_id}/reject")
async def reject_task(
    task_id: str,
    payload: ApprovalRequest,
    http_request: Request,
    background_tasks: BackgroundTasks,
) -> dict:
    """Reject a draft and trigger a rewrite with feedback.

    Args:
        task_id: The task identifier.
        payload: Rejection with feedback for the rewrite.
        http_request: Raw HTTP request used for per-IP rate limiting.
        background_tasks: FastAPI background tasks handler.

    Returns:
        Updated task status.
    """
    _enforce_access(http_request)
    _enforce_rate_limit(http_request, action="reject_task")

    task = get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    if task["status"] != "awaiting_approval":
        raise HTTPException(status_code=400, detail="Task is not awaiting approval")
    if payload.approved:
        raise HTTPException(status_code=400, detail="Use the approve endpoint to approve a draft")

    update_task(task_id, status="processing")
    background_tasks.add_task(
        run_rewrite_crew, task_id, task["topic"], task.get("research_brief", ""), payload.feedback
    )

    return {"task_id": task_id, "status": "processing", "message": "Draft rejected, rewriting with feedback"}


@app.get("/api/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint.

    Returns:
        System status, version, available agents, and MCP servers.
    """
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        agents=["Researcher", "Writer", "Editor", "Social Media (placeholder)"],
        mcp_servers=["research-tools"],
    )


@app.post("/api/auth", response_model=AuthResponse)
async def authenticate(payload: AuthRequest) -> AuthResponse:
    """Verify access code before allowing use of the dashboard APIs."""
    expected = APP_ACCESS_CODE
    if not expected:
        return AuthResponse(ok=True)
    if payload.access_code.strip() != expected:
        raise HTTPException(status_code=401, detail="Invalid access code")
    return AuthResponse(ok=True)


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("APP_PORT", "8011"))
    host = os.getenv("APP_HOST", "0.0.0.0")
    uvicorn.run("main:app", host=host, port=port, reload=True)
