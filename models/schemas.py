"""Pydantic models for request/response validation."""

from pydantic import BaseModel, Field
from typing import Optional


class TaskCreateRequest(BaseModel):
    """Request body for creating a new content creation task."""
    topic: str = Field(..., min_length=3, description="The topic to create content about")
    require_approval: bool = Field(default=False, description="Whether to pause for human approval before editing")
    custom_instructions: str = Field(default="", description="Optional custom instructions for the content")


class TaskCreateResponse(BaseModel):
    """Response after creating a new task."""
    task_id: str
    status: str
    created_at: str


class ApprovalRequest(BaseModel):
    """Request body for approving or rejecting a draft."""
    approved: bool
    feedback: str = Field(default="", description="Optional feedback for the writer if rejecting")


class HealthResponse(BaseModel):
    """Response for the health check endpoint."""
    status: str
    version: str
    agents: list[str]
    mcp_servers: list[str]


class AuthRequest(BaseModel):
    """Request body for access-code authentication."""
    access_code: str = Field(..., min_length=1, description="Access code for the orchestrator dashboard")


class AuthResponse(BaseModel):
    """Response indicating whether authentication succeeded."""
    ok: bool
