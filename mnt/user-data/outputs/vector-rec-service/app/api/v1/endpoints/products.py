"""
/api/v1/products — ingestion pipeline endpoints.

POST /products/batch  → validates payload, persists to PostgreSQL,
                        enqueues Celery embedding task, returns task ID.
GET  /products/{sku}  → fetch a single product with embedding status.
"""
from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.core.metrics import CELERY_TASKS_ENQUEUED
from app.db import Product, get_db
from app.schemas import (
    BatchIngestResponse,
    BatchProductIngestRequest,
    ProductRead,
)
from app.tasks.embedding_tasks import generate_and_upsert_embeddings

router = APIRouter(prefix="/products", tags=["Products"])
logger = get_logger(__name__)


@router.post(
    "/batch",
    response_model=BatchIngestResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Batch-ingest products and trigger async embedding pipeline",
)
async def batch_ingest_products(
    payload: BatchProductIngestRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> BatchIngestResponse:
    """
    1. Validate all product payloads (Pydantic v2).
    2. Upsert product rows into PostgreSQL (pending embedding status).
    3. Enqueue a Celery task to generate embeddings asynchronously.
    4. Return the Celery task ID for status polling.
    """
    products_data = [p.model_dump() for p in payload.products]

    # ── Upsert into PostgreSQL ─────────────────────────────────────────────────
    skus = [p["sku"] for p in products_data]
    existing_result = await db.execute(select(Product).where(Product.sku.in_(skus)))
    existing_map: dict[str, Product] = {
        p.sku: p for p in existing_result.scalars().all()
    }

    to_insert: list[Product] = []
    skipped = 0

    for p in products_data:
        sku = p["sku"]
        if sku in existing_map:
            if not payload.overwrite_existing:
                skipped += 1
                continue
            # Update existing row
            db_product = existing_map[sku]
            db_product.name = p["name"]
            db_product.description = p["description"]
            db_product.category = p["category"]
            db_product.price = p["price"]
            db_product.profit_margin = p.get("profit_margin", 0.0)
            db_product.in_stock = p.get("in_stock", True)
            db_product.metadata_ = p.get("metadata", {})
            db_product.embedding_status = "pending"
        else:
            to_insert.append(
                Product(
                    id=uuid.uuid4(),
                    sku=sku,
                    name=p["name"],
                    description=p["description"],
                    category=p["category"],
                    price=p["price"],
                    profit_margin=p.get("profit_margin", 0.0),
                    in_stock=p.get("in_stock", True),
                    metadata_=p.get("metadata", {}),
                    embedding_status="pending",
                )
            )

    if to_insert:
        db.add_all(to_insert)
    await db.flush()

    queued_products = [
        p for p in products_data if p["sku"] not in existing_map or payload.overwrite_existing
    ]

    if not queued_products:
        return BatchIngestResponse(
            task_id="skipped",
            queued_count=0,
            message=f"All {skipped} products skipped (overwrite_existing=False).",
        )

    # ── Enqueue Celery task ────────────────────────────────────────────────────
    task = generate_and_upsert_embeddings.apply_async(
        args=[queued_products],
        kwargs={"overwrite_existing": payload.overwrite_existing},
        priority=payload.priority,
    )

    CELERY_TASKS_ENQUEUED.labels(task_name="generate_and_upsert_embeddings").inc()
    logger.info(
        "Enqueued embedding task %s for %d products (%d skipped)",
        task.id, len(queued_products), skipped,
    )

    return BatchIngestResponse(
        task_id=task.id,
        queued_count=len(queued_products),
        message=(
            f"Embedding pipeline started for {len(queued_products)} products. "
            f"Poll GET /api/v1/tasks/{task.id} for status."
        ),
    )


@router.get(
    "/{sku}",
    response_model=ProductRead,
    summary="Fetch a single product by SKU",
)
async def get_product(
    sku: str,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> ProductRead:
    sku = sku.upper()
    result = await db.execute(select(Product).where(Product.sku == sku))
    product = result.scalar_one_or_none()

    if product is None:
        raise HTTPException(status_code=404, detail=f"Product '{sku}' not found.")

    return ProductRead(
        id=product.id,
        sku=product.sku,
        name=product.name,
        description=product.description,
        category=product.category,
        price=product.price,
        profit_margin=product.profit_margin,
        in_stock=product.in_stock,
        metadata=product.metadata_,
        embedding_status=product.embedding_status,
        created_at=product.created_at,
        updated_at=product.updated_at,
    )
