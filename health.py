"""
/api/v1/health  — component health checks
/metrics        — Prometheus scrape endpoint (mounted at root level)
/api/v1/tasks/{task_id} — Celery task status polling
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.responses import Response
from qdrant_client import AsyncQdrantClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.metrics import metrics_output
from app.db import get_db
from app.schemas.common import ComponentHealth, HealthResponse, TaskStatusResponse
from app.services.vector_store import get_vector_client, probe_qdrant

router = APIRouter(tags=["Observability"])
settings = get_settings()

VERSION = "1.0.0"


# ── GET /health ───────────────────────────────────────────────────────────────
@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Comprehensive component health check",
)
async def health_check(
    db: Annotated[AsyncSession, Depends(get_db)],
    vc: Annotated[AsyncQdrantClient, Depends(get_vector_client)],
) -> HealthResponse:
    components: list[ComponentHealth] = []
    overall = "healthy"

    # ── PostgreSQL ─────────────────────────────────────────────────────────────
    try:
        t0 = time.perf_counter()
        await db.execute(text("SELECT 1"))
        pg_latency = (time.perf_counter() - t0) * 1000
        components.append(ComponentHealth(name="postgresql", status="healthy", latency_ms=round(pg_latency, 2)))
    except Exception as exc:
        overall = "degraded"
        components.append(ComponentHealth(name="postgresql", status="unhealthy", detail=str(exc)))

    # ── Qdrant ─────────────────────────────────────────────────────────────────
    qdrant_ok, qdrant_latency = await probe_qdrant(vc)
    components.append(
        ComponentHealth(
            name="qdrant",
            status="healthy" if qdrant_ok else "unhealthy",
            latency_ms=round(qdrant_latency, 2),
        )
    )
    if not qdrant_ok:
        overall = "degraded"

    # ── Redis / Celery (ping broker) ───────────────────────────────────────────
    try:
        import redis as redis_lib
        t0 = time.perf_counter()
        r = redis_lib.from_url(settings.redis_url, socket_connect_timeout=2)
        r.ping()
        redis_latency = (time.perf_counter() - t0) * 1000
        components.append(ComponentHealth(name="redis", status="healthy", latency_ms=round(redis_latency, 2)))
    except Exception as exc:
        overall = "degraded"
        components.append(ComponentHealth(name="redis", status="unhealthy", detail=str(exc)))

    return HealthResponse(
        status=overall,
        version=VERSION,
        environment=settings.app_env,
        timestamp=datetime.now(timezone.utc),
        components=components,
    )


# ── GET /metrics (Prometheus scrape) ──────────────────────────────────────────
@router.get("/metrics", include_in_schema=False)
async def prometheus_metrics() -> Response:
    body, content_type = metrics_output()
    return Response(content=body, media_type=content_type)


# ── GET /tasks/{task_id} ──────────────────────────────────────────────────────
@router.get(
    "/tasks/{task_id}",
    response_model=TaskStatusResponse,
    summary="Poll Celery task status",
)
async def get_task_status(task_id: str) -> TaskStatusResponse:
    from app.tasks.celery_app import celery_app
    from celery.result import AsyncResult

    result: AsyncResult = celery_app.AsyncResult(task_id)
    state = result.state  # PENDING | STARTED | PROGRESS | SUCCESS | FAILURE

    progress = None
    task_result = None
    error = None

    if state == "PROGRESS":
        meta = result.info or {}
        progress = meta.get("percent")
    elif state == "SUCCESS":
        task_result = result.result
    elif state == "FAILURE":
        error = str(result.result)

    return TaskStatusResponse(
        task_id=task_id,
        state=state,
        progress=progress,
        result=task_result,
        error=error,
    )
