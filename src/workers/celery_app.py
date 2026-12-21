"""Celery application: one GPU worker, one task at a time."""

from __future__ import annotations

from celery import Celery

from config.settings import get_settings
from src.utils.logging import configure_logging

_settings = get_settings()
configure_logging(_settings.log_level, _settings.log_json)

celery_app = Celery(
    "audio_intelligence",
    broker=_settings.celery.broker_url,
    backend=_settings.celery.result_backend,
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_default_queue=_settings.celery.queue,
    imports=("src.workers.tasks",),
    # A meeting is minutes long: never lose a task to a worker restart, and
    # recycle the process after each job so no CUDA context leaks between runs.
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    worker_max_tasks_per_child=1,
    worker_concurrency=1,
    task_track_started=True,
    result_expires=30 * 24 * 3600,
    broker_connection_retry_on_startup=True,
    broker_transport_options={"visibility_timeout": _settings.celery.visibility_timeout_s},
    timezone="UTC",
    enable_utc=True,
)
