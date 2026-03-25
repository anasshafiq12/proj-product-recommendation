"""
Real-time Reranker
==================
Takes the raw top-N vector search results and reorders them using
configurable business rules *without* a second DB round-trip:

Rules (applied in order, each adjusts a "business score"):
  1. Out-of-stock penalty  → multiplier × 0.0  (remove) or × 0.3  (demote)
  2. Profit-margin boost   → multiplier up to   × 1.5
  3. Price-band bonus      → slight boost if product fits preferred price band
  4. Freshness / metadata  → extensible hook for custom rules

The final rerank score is:  vector_score × Π(business_multipliers)
"""
from __future__ import annotations

import dataclasses
import logging
from typing import Any

from app.core.config import get_settings
from app.core.metrics import RERANK_ITEMS_FILTERED
from app.schemas.products import ScoredProduct

settings = get_settings()
logger = logging.getLogger(__name__)


@dataclasses.dataclass
class RerankConfig:
    """Tune reranking behaviour without changing code."""

    remove_out_of_stock: bool = False   # True → discard OOS, False → demote
    oos_penalty: float = 0.3            # Multiplier for out-of-stock items
    margin_boost_max: float = 1.5       # Max multiplier for 100% margin
    min_score: float = 0.0              # Drop results below this final score
    preferred_price_min: float | None = None
    preferred_price_max: float | None = None
    price_band_boost: float = 1.1


# ── Core reranker ──────────────────────────────────────────────────────────────
def rerank(
    candidates: list[ScoredProduct],
    config: RerankConfig | None = None,
    top_k: int | None = None,
) -> list[ScoredProduct]:
    """
    Apply business-logic reranking to a list of vector-search candidates.

    Args:
        candidates: Raw results from Qdrant (already scored by cosine sim).
        config:     Reranking rules. Defaults to a sensible baseline.
        top_k:      Return at most top_k results. None → return all.

    Returns:
        Re-sorted list with `rerank_score` and updated `rank` set.
    """
    if not candidates:
        return []

    cfg = config or RerankConfig()
    scored: list[tuple[float, ScoredProduct]] = []

    for item in candidates:
        multiplier = 1.0

        # ── Rule 1: Stock status ─────────────────────────────────────────────
        if not item.in_stock:
            if cfg.remove_out_of_stock:
                RERANK_ITEMS_FILTERED.labels(reason="out_of_stock").inc()
                continue
            multiplier *= cfg.oos_penalty
            RERANK_ITEMS_FILTERED.labels(reason="oos_demoted").inc()

        # ── Rule 2: Profit margin boost ──────────────────────────────────────
        # margin is in [0, 1]; we linearly scale to [1.0, margin_boost_max]
        margin = getattr(item, "_profit_margin", 0.0)  # injected by caller
        margin_multiplier = 1.0 + (cfg.margin_boost_max - 1.0) * margin
        multiplier *= margin_multiplier

        # ── Rule 3: Price-band bonus ─────────────────────────────────────────
        if cfg.preferred_price_min is not None and cfg.preferred_price_max is not None:
            if cfg.preferred_price_min <= item.price <= cfg.preferred_price_max:
                multiplier *= cfg.price_band_boost

        final_score = item.score * multiplier

        # ── Rule 4: Minimum score gate ───────────────────────────────────────
        if final_score < cfg.min_score:
            RERANK_ITEMS_FILTERED.labels(reason="below_min_score").inc()
            continue

        item_copy = item.model_copy(update={"rerank_score": round(final_score, 6)})
        scored.append((final_score, item_copy))

    # Sort descending by final score
    scored.sort(key=lambda t: t[0], reverse=True)

    # Re-assign ranks and optionally slice
    result = []
    for rank, (_, product) in enumerate(scored, start=1):
        result.append(product.model_copy(update={"rank": rank}))

    if top_k is not None:
        result = result[:top_k]

    logger.debug(
        "Reranker: %d candidates → %d results (removed %d)",
        len(candidates), len(result), len(candidates) - len(result),
    )
    return result


# ── Helper: inject payload data into ScoredProduct for reranker ───────────────
def enrich_from_payload(
    product: ScoredProduct,
    payload: dict[str, Any],
) -> ScoredProduct:
    """
    Qdrant payloads carry business fields (profit_margin, etc.).
    This merges them back onto the ScoredProduct as private attrs
    so the reranker can access them.
    """
    # Python dataclass/pydantic doesn't allow arbitrary attrs,
    # so we abuse object.__setattr__ for internal enrichment.
    object.__setattr__(product, "_profit_margin", float(payload.get("profit_margin", 0.0)))
    return product
