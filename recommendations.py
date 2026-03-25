"""
/api/v1/recommend — semantic search & personalised recommendation endpoints.

POST /recommend/similar        → top-N products similar to a given product ID
POST /recommend/personalized   → user-profile-vector driven recommendations
"""
from __future__ import annotations

import time
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from qdrant_client import AsyncQdrantClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db import Product, UserInteraction, get_db
from app.schemas import (
    PersonalizedRecommendationRequest,
    RecommendationResponse,
    ScoredProduct,
    SimilarProductsRequest,
)
from app.services.embeddings import aggregate_vectors, embed_single
from app.services.reranker import RerankConfig, enrich_from_payload, rerank
from app.services.vector_store import (
    build_payload_filter,
    get_vector_by_id,
    get_vector_client,
    search_similar,
)

router = APIRouter(prefix="/recommend", tags=["Recommendations"])
logger = get_logger(__name__)
settings = get_settings()


# ── Helper: Qdrant hits → ScoredProduct list ──────────────────────────────────
def _hits_to_scored(hits, source: str = "product_embedding") -> list[ScoredProduct]:
    results = []
    for rank, hit in enumerate(hits, start=1):
        payload = hit.payload or {}
        sp = ScoredProduct(
            product_id=str(hit.id),
            sku=payload.get("sku", ""),
            name=payload.get("name", ""),
            category=payload.get("category", ""),
            price=float(payload.get("price", 0.0)),
            in_stock=bool(payload.get("in_stock", True)),
            score=round(float(hit.score), 6),
            rank=rank,
        )
        # Inject profit_margin for reranker (private attr trick)
        enrich_from_payload(sp, payload)
        results.append(sp)
    return results


# ── POST /recommend/similar ───────────────────────────────────────────────────
@router.post(
    "/similar",
    response_model=RecommendationResponse,
    summary="Find products textually/semantically similar to a given product",
)
async def recommend_similar(
    body: SimilarProductsRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    vc: Annotated[AsyncQdrantClient, Depends(get_vector_client)],
) -> RecommendationResponse:
    """
    1. Look up the source product's embedding vector in Qdrant.
    2. Run a cosine similarity search for top `rerank_pool_size` candidates.
    3. Apply the business-logic reranker.
    4. Return top_k results.
    """
    t0 = time.perf_counter()

    # ── Resolve product → point ID ────────────────────────────────────────────
    # SKU-based point IDs are uuid5(NAMESPACE_DNS, sku)
    try:
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, body.product_id.upper()))
    except Exception:
        point_id = body.product_id  # allow raw UUID passthrough

    # ── Fetch source vector from Qdrant ───────────────────────────────────────
    source_point = await get_vector_by_id(
        vc, point_id, settings.qdrant_collection_products
    )

    if source_point is None or source_point.vector is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No embedding found for product '{body.product_id}'. "
                "Ensure the product has been ingested and its embedding task completed."
            ),
        )

    query_vector: list[float] = (
        source_point.vector
        if isinstance(source_point.vector, list)
        else list(source_point.vector.values())
    )

    # ── Build Qdrant filter ───────────────────────────────────────────────────
    payload_filter = build_payload_filter(
        filters=body.filters,
        in_stock_only=(not body.include_out_of_stock),
    )

    # Fetch a larger pool for reranking
    pool_size = min(settings.rerank_pool_size, 100)
    hits = await search_similar(
        vc,
        query_vector=query_vector,
        collection=settings.qdrant_collection_products,
        top_k=pool_size,
        score_threshold=body.score_threshold,
        payload_filter=payload_filter,
    )

    # Exclude the source product itself from results
    hits = [h for h in hits if str(h.id) != point_id]

    candidates = _hits_to_scored(hits, source="product_embedding")
    total_candidates = len(candidates)

    # ── Rerank ────────────────────────────────────────────────────────────────
    rerank_cfg = RerankConfig(
        remove_out_of_stock=not body.include_out_of_stock,
    )
    reranked = rerank(candidates, config=rerank_cfg, top_k=body.top_k)

    latency_ms = (time.perf_counter() - t0) * 1000
    logger.info(
        "similar(%s): %d candidates → %d reranked in %.1f ms",
        body.product_id, total_candidates, len(reranked), latency_ms,
    )

    return RecommendationResponse(
        results=reranked,
        query_vector_source="product_embedding",
        reranked=True,
        total_candidates=total_candidates,
        returned=len(reranked),
        latency_ms=round(latency_ms, 2),
    )


# ── POST /recommend/personalized ──────────────────────────────────────────────
@router.post(
    "/personalized",
    response_model=RecommendationResponse,
    summary="Personalised recommendations from aggregated user interaction history",
)
async def recommend_personalized(
    body: PersonalizedRecommendationRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    vc: Annotated[AsyncQdrantClient, Depends(get_vector_client)],
) -> RecommendationResponse:
    """
    1. Collect interaction vectors from Qdrant for the provided product IDs
       (or fall back to the user's last 10 DB interactions).
    2. Aggregate them into a single "User Profile Vector" (weighted mean).
    3. Search Qdrant with that vector.
    4. Rerank and return.
    """
    t0 = time.perf_counter()

    # ── Resolve interaction product IDs → vectors ─────────────────────────────
    interaction_ids = body.interaction_ids

    if not interaction_ids:
        # Fall back to DB-stored interactions
        result = await db.execute(
            select(UserInteraction.product_sku, UserInteraction.weight)
            .where(UserInteraction.user_id == body.user_id)
            .order_by(UserInteraction.interacted_at.desc())
            .limit(settings.max_user_interactions)
        )
        rows = result.all()
        if not rows:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"No interaction history found for user '{body.user_id}'. "
                    "Provide interaction_ids or record interactions first."
                ),
            )
        interaction_ids = [r.product_sku for r in rows]
        weights = [r.weight for r in rows]
    else:
        weights = None  # equal weighting when caller supplies IDs

    # ── Fetch embedding vectors for each interaction ───────────────────────────
    vectors: list[list[float]] = []
    fetch_weights: list[float] = []

    for idx, sku in enumerate(interaction_ids):
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, sku.upper()))
        record = await get_vector_by_id(
            vc, point_id, settings.qdrant_collection_products
        )
        if record and record.vector is not None:
            v = (
                record.vector
                if isinstance(record.vector, list)
                else list(record.vector.values())
            )
            vectors.append(v)
            fetch_weights.append(weights[idx] if weights else 1.0)

    if not vectors:
        raise HTTPException(
            status_code=422,
            detail="None of the provided interaction products have embeddings yet.",
        )

    # ── Build User Profile Vector ─────────────────────────────────────────────
    profile_vector = aggregate_vectors(vectors, weights=fetch_weights)

    # ── Vector search ─────────────────────────────────────────────────────────
    payload_filter = build_payload_filter(
        filters={},
        in_stock_only=(not body.include_out_of_stock),
    )

    pool_size = min(settings.rerank_pool_size, 100)
    hits = await search_similar(
        vc,
        query_vector=profile_vector,
        collection=settings.qdrant_collection_products,
        top_k=pool_size,
        score_threshold=body.score_threshold,
        payload_filter=payload_filter,
    )

    # Exclude already-interacted products from results
    interacted_point_ids = {
        str(uuid.uuid5(uuid.NAMESPACE_DNS, s.upper())) for s in interaction_ids
    }
    hits = [h for h in hits if str(h.id) not in interacted_point_ids]

    candidates = _hits_to_scored(hits, source="user_profile")
    total_candidates = len(candidates)

    # ── Rerank ────────────────────────────────────────────────────────────────
    rerank_cfg = RerankConfig(
        remove_out_of_stock=not body.include_out_of_stock,
        margin_boost_max=1.4,
    )
    reranked = rerank(candidates, config=rerank_cfg, top_k=body.top_k)

    latency_ms = (time.perf_counter() - t0) * 1000
    logger.info(
        "personalized(user=%s): profile from %d vectors, %d candidates → %d results in %.1f ms",
        body.user_id, len(vectors), total_candidates, len(reranked), latency_ms,
    )

    return RecommendationResponse(
        results=reranked,
        query_vector_source="user_profile",
        reranked=True,
        total_candidates=total_candidates,
        returned=len(reranked),
        latency_ms=round(latency_ms, 2),
    )
