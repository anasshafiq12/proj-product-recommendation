"""
Product-related Pydantic v2 schemas.
All public API request/response bodies are typed here.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# ── Shared Base ───────────────────────────────────────────────────────────────
class _Base(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        populate_by_name=True,
        use_enum_values=True,
    )


# ── Inbound: Creating / Ingesting Products ────────────────────────────────────
class ProductCreate(_Base):
    """Single product payload for ingestion."""

    sku: str = Field(..., min_length=1, max_length=64, examples=["SKU-001"])
    name: str = Field(..., min_length=1, max_length=256)
    description: str = Field(..., min_length=10, max_length=4096)
    category: str = Field(..., max_length=128)
    price: float = Field(..., gt=0)
    profit_margin: float = Field(default=0.0, ge=0.0, le=1.0)
    in_stock: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("sku")
    @classmethod
    def sku_uppercase(cls, v: str) -> str:
        return v.upper()


class BatchProductIngestRequest(_Base):
    """Batch ingestion request — triggers async Celery embedding pipeline."""

    products: list[ProductCreate] = Field(..., min_length=1, max_length=1000)
    overwrite_existing: bool = Field(
        default=True,
        description="If False, products with existing vectors are skipped.",
    )
    priority: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Celery task priority (1 = highest, 10 = lowest).",
    )


# ── Outbound: Product Read ─────────────────────────────────────────────────────
class ProductRead(_Base):
    id: uuid.UUID
    sku: str
    name: str
    description: str
    category: str
    price: float
    profit_margin: float
    in_stock: bool
    metadata: dict[str, Any]
    embedding_status: str  # "pending" | "done" | "failed"
    created_at: datetime
    updated_at: datetime


# ── Ingestion Response ────────────────────────────────────────────────────────
class BatchIngestResponse(_Base):
    task_id: str = Field(..., description="Celery task ID — poll /tasks/{task_id}")
    queued_count: int
    message: str


# ── Recommendation Requests ───────────────────────────────────────────────────
class SimilarProductsRequest(_Base):
    """Find products similar to a given product ID."""

    product_id: str = Field(..., description="Source product SKU or UUID")
    top_k: int = Field(default=10, ge=1, le=100)
    score_threshold: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Minimum cosine similarity (0 = no filter).",
    )
    filters: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional Qdrant payload filters, e.g. {'category': 'electronics'}",
    )
    include_out_of_stock: bool = True


class PersonalizedRecommendationRequest(_Base):
    """Personalized recs driven by a user's aggregated interaction vector."""

    user_id: str = Field(..., min_length=1)
    top_k: int = Field(default=10, ge=1, le=100)
    interaction_ids: list[str] = Field(
        default_factory=list,
        max_length=10,
        description="Up to 10 recent product SKUs/UUIDs to build profile vector.",
    )
    score_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    include_out_of_stock: bool = False

    @model_validator(mode="after")
    def validate_interactions(self) -> "PersonalizedRecommendationRequest":
        if len(self.interaction_ids) > 10:
            self.interaction_ids = self.interaction_ids[:10]
        return self


# ── Recommendation Response ───────────────────────────────────────────────────
class ScoredProduct(_Base):
    """A single recommendation result with its relevance score."""

    product_id: str
    sku: str
    name: str
    category: str
    price: float
    in_stock: bool
    score: float = Field(..., description="Cosine similarity (higher = more similar)")
    rank: int = Field(..., ge=1)
    rerank_score: float | None = Field(
        None, description="Final score after business-logic reranking."
    )


class RecommendationResponse(_Base):
    results: list[ScoredProduct]
    query_vector_source: str  # "product_embedding" | "user_profile"
    reranked: bool
    total_candidates: int
    returned: int
    latency_ms: float
