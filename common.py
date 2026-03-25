"""
Schemas for task status polling, health checks, and system responses.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Base(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, populate_by_name=True)


# ── Task Status ───────────────────────────────────────────────────────────────
TaskState = Literal["PENDING", "STARTED", "PROGRESS", "SUCCESS", "FAILURE", "REVOKED"]


class TaskStatusResponse(_Base):
    task_id: str
    state: TaskState
    progress: int | None = Field(None, ge=0, le=100)
    result: Any | None = None
    error: str | None = None
    created_at: datetime | None = None
    completed_at: datetime | None = None


# ── Health Check ──────────────────────────────────────────────────────────────
class ComponentHealth(_Base):
    name: str
    status: Literal["healthy", "degraded", "unhealthy"]
    latency_ms: float | None = None
    detail: str | None = None


class HealthResponse(_Base):
    status: Literal["healthy", "degraded", "unhealthy"]
    version: str
    environment: str
    timestamp: datetime
    components: list[ComponentHealth]


# ── Generic Responses ─────────────────────────────────────────────────────────
class MessageResponse(_Base):
    message: str
    detail: str | None = None


class ErrorResponse(_Base):
    error: str
    detail: str | None = None
    request_id: str | None = None
