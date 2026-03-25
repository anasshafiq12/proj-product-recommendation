"""
Qdrant vector store client — wraps qdrant-client with:
  • Dependency-injection-ready async factory
  • Collection bootstrap (idempotent)
  • Upsert, search, and fetch helpers
  • Prometheus metric hooks
"""
from __future__ import annotations

import time
from typing import Any, AsyncGenerator

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qmodels
from qdrant_client.http.exceptions import UnexpectedResponse

from app.core.config import get_settings
from app.core.logging import get_logger
from app.core.metrics import (
    VECTOR_DB_UP,
    VECTOR_SEARCH_LATENCY,
    VECTORS_INGESTED_TOTAL,
)

settings = get_settings()
logger = get_logger(__name__)

# Singleton client — re-used across requests
_client: AsyncQdrantClient | None = None


async def get_qdrant_client() -> AsyncQdrantClient:
    """Return (or lazily create) the singleton Qdrant async client."""
    global _client
    if _client is None:
        kwargs: dict[str, Any] = {
            "host": settings.qdrant_host,
            "port": settings.qdrant_port,
            "timeout": 10,
        }
        if settings.qdrant_api_key:
            kwargs["api_key"] = settings.qdrant_api_key
        _client = AsyncQdrantClient(**kwargs)
        logger.info("Qdrant client initialised at %s:%d", settings.qdrant_host, settings.qdrant_port)
    return _client


async def close_qdrant_client() -> None:
    global _client
    if _client is not None:
        await _client.close()
        _client = None


# ── FastAPI dependency ────────────────────────────────────────────────────────
async def get_vector_client() -> AsyncGenerator[AsyncQdrantClient, None]:
    """
    FastAPI dependency that yields the shared Qdrant client.
    Does NOT close the client on each request — it's a singleton.
    """
    client = await get_qdrant_client()
    yield client


# ── Collection management ─────────────────────────────────────────────────────
async def ensure_collections(client: AsyncQdrantClient) -> None:
    """
    Idempotently create Qdrant collections with cosine distance.
    Called once at application startup.
    """
    collections_cfg = [
        (settings.qdrant_collection_products, settings.embedding_dimension),
        (settings.qdrant_collection_users, settings.embedding_dimension),
    ]

    existing = {c.name for c in (await client.get_collections()).collections}

    for name, dim in collections_cfg:
        if name in existing:
            logger.info("Collection '%s' already exists — skipping creation.", name)
            continue

        await client.create_collection(
            collection_name=name,
            vectors_config=qmodels.VectorParams(
                size=dim,
                distance=qmodels.Distance.COSINE,
                on_disk=False,
            ),
            optimizers_config=qmodels.OptimizersConfigDiff(
                indexing_threshold=20_000,
                memmap_threshold=50_000,
            ),
            hnsw_config=qmodels.HnswConfigDiff(
                m=16,
                ef_construct=100,
            ),
        )
        logger.info("Created Qdrant collection '%s' (dim=%d)", name, dim)


# ── Upsert ────────────────────────────────────────────────────────────────────
async def upsert_product_vectors(
    client: AsyncQdrantClient,
    records: list[dict[str, Any]],
) -> int:
    """
    Upsert a batch of product embedding records into Qdrant.

    Each record must have:
        id       – str UUID
        vector   – list[float]
        payload  – dict (sku, name, category, price, profit_margin, in_stock, …)
    """
    points = [
        qmodels.PointStruct(
            id=r["id"],
            vector=r["vector"],
            payload=r["payload"],
        )
        for r in records
    ]

    await client.upsert(
        collection_name=settings.qdrant_collection_products,
        points=points,
        wait=True,
    )

    VECTORS_INGESTED_TOTAL.labels(
        collection=settings.qdrant_collection_products
    ).inc(len(points))

    return len(points)


# ── Search ─────────────────────────────────────────────────────────────────────
async def search_similar(
    client: AsyncQdrantClient,
    query_vector: list[float],
    collection: str,
    top_k: int,
    score_threshold: float = 0.0,
    payload_filter: qmodels.Filter | None = None,
) -> list[qmodels.ScoredPoint]:
    """
    Run a cosine similarity search and return top_k scored points.
    Records latency in the Prometheus histogram.
    """
    t0 = time.perf_counter()

    results = await client.search(
        collection_name=collection,
        query_vector=query_vector,
        limit=top_k,
        score_threshold=score_threshold if score_threshold > 0 else None,
        query_filter=payload_filter,
        with_payload=True,
        with_vectors=False,
    )

    latency = (time.perf_counter() - t0) * 1000
    VECTOR_SEARCH_LATENCY.labels(
        collection=collection, search_type="cosine"
    ).observe(latency / 1000)
    logger.debug("Vector search in '%s' returned %d hits in %.1f ms", collection, len(results), latency)

    return results


# ── Fetch single point ─────────────────────────────────────────────────────────
async def get_vector_by_id(
    client: AsyncQdrantClient,
    point_id: str,
    collection: str,
) -> qmodels.Record | None:
    """Retrieve a single point (with its vector) by ID."""
    results = await client.retrieve(
        collection_name=collection,
        ids=[point_id],
        with_vectors=True,
        with_payload=True,
    )
    return results[0] if results else None


# ── Health probe ──────────────────────────────────────────────────────────────
async def probe_qdrant(client: AsyncQdrantClient) -> tuple[bool, float]:
    """
    Check Qdrant connectivity.
    Returns (is_healthy: bool, latency_ms: float).
    Updates the VECTOR_DB_UP gauge.
    """
    t0 = time.perf_counter()
    try:
        await client.get_collections()
        latency_ms = (time.perf_counter() - t0) * 1000
        VECTOR_DB_UP.set(1)
        return True, latency_ms
    except Exception as exc:
        latency_ms = (time.perf_counter() - t0) * 1000
        VECTOR_DB_UP.set(0)
        logger.warning("Qdrant health probe failed: %s", exc)
        return False, latency_ms


# ── Payload filter builder ─────────────────────────────────────────────────────
def build_payload_filter(
    filters: dict[str, Any],
    in_stock_only: bool = False,
) -> qmodels.Filter | None:
    """
    Convert a simple key→value dict + in_stock flag into a Qdrant Filter.
    Supports equality matching for categorical fields.
    """
    conditions: list[qmodels.FieldCondition] = []

    if in_stock_only:
        conditions.append(
            qmodels.FieldCondition(
                key="in_stock",
                match=qmodels.MatchValue(value=True),
            )
        )

    for key, value in filters.items():
        conditions.append(
            qmodels.FieldCondition(
                key=key,
                match=qmodels.MatchValue(value=value),
            )
        )

    if not conditions:
        return None

    return qmodels.Filter(must=conditions)
