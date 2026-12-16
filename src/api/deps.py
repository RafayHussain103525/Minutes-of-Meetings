"""FastAPI dependencies and the Celery dispatch seam."""

from __future__ import annotations

from collections.abc import Callable, Iterator

from config.settings import Settings, get_settings
from src.db import JobRepository, session_scope
from src.utils.logging import get_logger

log = get_logger(__name__)

DispatchFn = Callable[[str, str], str]


def settings_dep() -> Settings:
    return get_settings()


def repo_dep() -> Iterator[JobRepository]:
    with session_scope() as session:
        yield JobRepository(session)


def dispatch_pipeline(job_id: str, source_path: str, settings: Settings | None = None) -> str:
    """Queue the GPU job.

    Celery is imported lazily: the API must stay importable (and testable) on a
    machine with no broker installed.
    """
    settings = settings or get_settings()
    from src.workers.celery_app import celery_app

    result = celery_app.send_task(
        "src.workers.tasks.run_pipeline_job",
        args=[job_id, source_path],
        queue=settings.celery.queue,
        task_id=job_id,
    )
    log.info("job.dispatched", job_id=job_id, task_id=result.id, queue=settings.celery.queue)
    return job_id


def dispatch_dep() -> DispatchFn:
    return dispatch_pipeline
