"""
Application factory for the Vector-Based Product Recommendation Service.

Startup sequence:
  1. Configure structured logging
  2. Create PostgreSQL tables (idempotent)
  3. Connect to Qdrant and ensure collections exist
  4. Register middleware and routers
  5. Expose /api/v1/* and /metrics
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1 import api_router
from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.db import create_all_tables
from app.middleware import MetricsMiddleware
from app.services.vector_store import (
    close_qdrant_client,
    ensure_collections,
    get_qdrant_client,
)

settings = get_settings()
configure_logging()
logger = get_logger(__name__)


# ── Lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage startup and graceful shutdown."""
    logger.info("=== Recommendation Service starting (env=%s) ===", settings.app_env)

    # 1. Initialise database tables
    logger.info("Creating/verifying PostgreSQL tables...")
    await create_all_tables()

    # 2. Connect to Qdrant and bootstrap collections
    logger.info("Connecting to Qdrant at %s...", settings.qdrant_url)
    qdrant = await get_qdrant_client()
    await ensure_collections(qdrant)
    logger.info("Qdrant ready.")

    logger.info("=== Service ready — listening on %s:%d ===", settings.app_host, settings.app_port)
    yield

    # ── Shutdown ──────────────────────────────────────────────────────────────
    logger.info("Shutting down — closing Qdrant connection...")
    await close_qdrant_client()
    logger.info("=== Recommendation Service stopped ===")


# ── App Factory ───────────────────────────────────────────────────────────────
def create_app() -> FastAPI:
    app = FastAPI(
        title="Vector-Based Product Recommendation Service",
        description=(
            "High-scale semantic product recommendations powered by "
            "Qdrant vector similarity search, Celery async embedding pipelines, "
            "and real-time business-logic reranking."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # ── CORS ──────────────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if not settings.is_production else [],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Prometheus latency middleware ─────────────────────────────────────────
    app.add_middleware(MetricsMiddleware)

    # ── Routers ───────────────────────────────────────────────────────────────
    app.include_router(api_router)

    # ── Global exception handlers ─────────────────────────────────────────────
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", "unknown")
        logger.exception("Unhandled exception [request_id=%s]: %s", request_id, exc)
        return JSONResponse(
            status_code=500,
            content={
                "error": "Internal server error",
                "request_id": request_id,
            },
        )

    # ── Root redirect ──────────────────────────────────────────────────────────
    @app.get("/", include_in_schema=False)
    async def root():
        return {
            "service": "Vector-Based Product Recommendation API",
            "version": "1.0.0",
            "docs": "/docs",
            "health": "/api/v1/health",
            "metrics": "/api/v1/metrics",
        }

    return app


app = create_app()
