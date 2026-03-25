"""
Prometheus-compatible metrics for the recommendation service.
Exposes: request latency histograms, vector DB status, task queue depth.
"""
from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

# ── Registry ──────────────────────────────────────────────────────────────────
REGISTRY = CollectorRegistry(auto_describe=True)

# ── HTTP Request Metrics ──────────────────────────────────────────────────────
HTTP_REQUEST_LATENCY = Histogram(
    name="http_request_duration_seconds",
    documentation="End-to-end HTTP request latency in seconds",
    labelnames=["method", "endpoint", "status_code"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
    registry=REGISTRY,
)

HTTP_REQUESTS_TOTAL = Counter(
    name="http_requests_total",
    documentation="Total HTTP requests handled",
    labelnames=["method", "endpoint", "status_code"],
    registry=REGISTRY,
)

# ── Vector Store Metrics ──────────────────────────────────────────────────────
VECTOR_SEARCH_LATENCY = Histogram(
    name="vector_search_duration_seconds",
    documentation="Qdrant similarity search latency",
    labelnames=["collection", "search_type"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
    registry=REGISTRY,
)

VECTOR_DB_UP = Gauge(
    name="vector_db_up",
    documentation="1 if Qdrant is reachable, 0 otherwise",
    registry=REGISTRY,
)

VECTORS_INGESTED_TOTAL = Counter(
    name="vectors_ingested_total",
    documentation="Total product vectors upserted into the vector store",
    labelnames=["collection"],
    registry=REGISTRY,
)

# ── Celery / Task Metrics ─────────────────────────────────────────────────────
CELERY_TASKS_ENQUEUED = Counter(
    name="celery_tasks_enqueued_total",
    documentation="Total Celery tasks enqueued",
    labelnames=["task_name"],
    registry=REGISTRY,
)

CELERY_TASK_DURATION = Histogram(
    name="celery_task_duration_seconds",
    documentation="Celery task execution time",
    labelnames=["task_name", "status"],
    buckets=(0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
    registry=REGISTRY,
)

# ── Reranker Metrics ──────────────────────────────────────────────────────────
RERANK_ITEMS_FILTERED = Counter(
    name="rerank_items_filtered_total",
    documentation="Items removed by the reranking layer (out of stock, margin filter)",
    labelnames=["reason"],
    registry=REGISTRY,
)


def metrics_output() -> tuple[bytes, str]:
    """Return (body, content_type) ready to serve from /metrics."""
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
