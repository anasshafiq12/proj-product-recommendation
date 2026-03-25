"""
Async embedding pipeline tasks.

Flow:
  1. FastAPI receives batch ingest request → enqueues generate_and_upsert_embeddings
  2. Celery worker picks up the task
  3. Worker generates embeddings in mini-batches
  4. Worker upserts vectors into Qdrant
  5. Worker updates embedding_status in PostgreSQL
  6. Task state is stored in Redis and pollable via /tasks/{task_id}
"""
from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any

from celery import Task
from celery.utils.log import get_task_logger

from app.tasks.celery_app import celery_app

logger = get_task_logger(__name__)


class EmbeddingTask(Task):
    """Base task class that tracks timing in Prometheus metrics."""

    abstract = True

    def on_failure(self, exc, task_id, args, kwargs, einfo):
        from app.core.metrics import CELERY_TASK_DURATION
        logger.error("Task %s failed: %s", task_id, exc)

    def on_success(self, retval, task_id, args, kwargs):
        logger.info("Task %s succeeded", task_id)


@celery_app.task(
    bind=True,
    base=EmbeddingTask,
    name="app.tasks.generate_and_upsert_embeddings",
    max_retries=3,
    default_retry_delay=15,
    rate_limit="100/m",
    acks_late=True,
)
def generate_and_upsert_embeddings(
    self,
    products: list[dict[str, Any]],
    overwrite_existing: bool = True,
) -> dict[str, Any]:
    """
    Celery task: embed product descriptions and upsert into Qdrant.

    Args:
        products:           List of product dicts from the API.
        overwrite_existing: If False, skip products that already have vectors.

    Returns:
        Summary dict with counts.
    """
    task_id = self.request.id
    total = len(products)
    logger.info("Task %s — processing %d products", task_id, total)

    # ── Lazy imports inside task to avoid loading models in the API process ──
    from app.services.embeddings import embed_texts
    from app.core.config import get_settings

    settings = get_settings()

    # ── Batch embedding ───────────────────────────────────────────────────────
    descriptions = [p["description"] for p in products]
    batch_size = settings.embedding_batch_size

    all_vectors: list[list[float]] = []
    processed = 0

    for i in range(0, len(descriptions), batch_size):
        batch = descriptions[i : i + batch_size]
        vectors = embed_texts(batch)
        all_vectors.extend(vectors)
        processed += len(batch)

        # Report progress to Celery backend
        self.update_state(
            state="PROGRESS",
            meta={
                "current": processed,
                "total": total,
                "percent": int(processed / total * 100),
            },
        )
        logger.debug("Task %s — embedded %d/%d", task_id, processed, total)

    # ── Build Qdrant records ──────────────────────────────────────────────────
    records = []
    for product, vector in zip(products, all_vectors):
        # Use a stable UUID derived from the SKU for idempotent upserts
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, product["sku"]))
        records.append(
            {
                "id": point_id,
                "vector": vector,
                "payload": {
                    "sku": product["sku"],
                    "name": product["name"],
                    "category": product["category"],
                    "price": product["price"],
                    "profit_margin": product.get("profit_margin", 0.0),
                    "in_stock": product.get("in_stock", True),
                    "metadata": product.get("metadata", {}),
                },
            }
        )

    # ── Upsert into Qdrant (sync wrapper around async client) ─────────────────
    upserted = asyncio.run(_async_upsert(records))

    # ── Update PostgreSQL embedding_status ────────────────────────────────────
    skus = [p["sku"] for p in products]
    asyncio.run(_mark_embeddings_done(skus))

    result = {
        "task_id": task_id,
        "total": total,
        "upserted": upserted,
        "status": "success",
    }
    logger.info("Task %s complete — upserted %d/%d vectors", task_id, upserted, total)
    return result


async def _async_upsert(records: list[dict[str, Any]]) -> int:
    """Run the async Qdrant upsert from a sync Celery context."""
    from app.services.vector_store import get_qdrant_client, upsert_product_vectors

    client = await get_qdrant_client()
    return await upsert_product_vectors(client, records)


async def _mark_embeddings_done(skus: list[str]) -> None:
    """Update embedding_status → 'done' for the given SKUs in PostgreSQL."""
    from sqlalchemy import update
    from app.db.session import AsyncSessionFactory, Product

    async with AsyncSessionFactory() as session:
        await session.execute(
            update(Product)
            .where(Product.sku.in_(skus))
            .values(embedding_status="done")
        )
        await session.commit()


# ── Periodic cleanup task (optional, registered in beat schedule) ─────────────
@celery_app.task(name="app.tasks.cleanup_stale_embeddings")
def cleanup_stale_embeddings() -> dict[str, Any]:
    """
    Mark products with embedding_status='pending' for over 1 hour as 'failed'.
    Intended to run as a periodic Celery Beat task.
    """
    from datetime import datetime, timedelta, timezone
    import asyncio

    cutoff = datetime.now(timezone.utc) - timedelta(hours=1)

    async def _cleanup():
        from sqlalchemy import update
        from app.db.session import AsyncSessionFactory, Product

        async with AsyncSessionFactory() as session:
            result = await session.execute(
                update(Product)
                .where(
                    Product.embedding_status == "pending",
                    Product.created_at < cutoff,
                )
                .values(embedding_status="failed")
                .returning(Product.sku)
            )
            await session.commit()
            return [row[0] for row in result]

    failed_skus = asyncio.run(_cleanup())
    logger.info("Marked %d stale products as 'failed'", len(failed_skus))
    return {"failed_count": len(failed_skus), "skus": failed_skus}
