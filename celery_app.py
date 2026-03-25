"""
Celery application — broker: Redis, backend: Redis.
Workers run in separate Docker containers; they share this module.
"""
from celery import Celery

from app.core.config import get_settings

settings = get_settings()

celery_app = Celery(
    "rec_service",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["app.tasks.embedding_tasks"],
)

celery_app.conf.update(
    # Serialisation
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    # Timezones
    enable_utc=True,
    timezone="UTC",
    # Task behaviour
    task_acks_late=True,           # Acknowledge after completion, not receipt
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,  # One task at a time per worker process
    # Result expiry
    result_expires=3600,           # 1 hour
    # Retry defaults
    task_default_retry_delay=10,   # seconds
    task_max_retries=3,
    # Rate limits per task name can be set in individual task decorators
    # Monitoring
    worker_send_task_events=True,
    task_send_sent_event=True,
)
