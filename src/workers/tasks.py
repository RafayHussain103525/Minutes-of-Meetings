"""Celery tasks: run the pipeline, mirror progress and artifacts into Postgres."""

from __future__ import annotations

from celery.utils.log import get_task_logger

from config.settings import get_settings
from src.db import JobRepository, session_scope
from src.pipeline.dag import PipelineError
from src.pipeline.runner import run_job
from src.schemas.common import StageName, StageStatus
from src.schemas.jobs import JobStatus
from src.workers.celery_app import celery_app

log = get_task_logger(__name__)


def _progress_callback(job_id: str):
    def callback(stage: StageName, stage_status: StageStatus, progress: float) -> None:
        with session_scope() as session:
            JobRepository(session).update(
                job_id,
                status=JobStatus.RUNNING if stage_status is StageStatus.RUNNING else None,
                current_stage=stage,
                progress=progress,
            )

    return callback


def _fail(job_id: str, error: str) -> None:
    with session_scope() as session:
        JobRepository(session).update(job_id, status=JobStatus.FAILED, error=error)


@celery_app.task(
    bind=True,
    name="src.workers.tasks.run_pipeline_job",
    acks_late=True,
    track_started=True,
)
def run_pipeline_job(self, job_id: str, source_path: str) -> dict[str, object]:
    settings = get_settings()
    max_retries = settings.celery.task_max_retries

    with session_scope() as session:
        repo = JobRepository(session)
        if repo.get(job_id) is None:
            log.error("job.unknown job_id=%s", job_id)
            return {"job_id": job_id, "status": "missing"}
        repo.update(
            job_id,
            status=JobStatus.RUNNING,
            current_stage=StageName.INGEST,
            progress=0.0,
            clear_error=True,
        )

    try:
        result = run_job(
            job_id,
            source_path,
            settings=settings,
            progress_cb=_progress_callback(job_id),
        )
    except PipelineError as exc:
        # A stage failed with a recorded cause: retrying the whole GPU job
        # would just fail again, so mark it and stop.
        _fail(job_id, str(exc))
        log.error("job.failed job_id=%s error=%s", job_id, exc)
        return {"job_id": job_id, "status": JobStatus.FAILED.value, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001 - transient infrastructure failures
        _fail(job_id, f"{type(exc).__name__}: {exc}")
        log.exception("job.crashed job_id=%s", job_id)
        if self.request.retries < max_retries:
            raise self.retry(exc=exc, countdown=60 * (self.request.retries + 1)) from exc
        raise

    with session_scope() as session:
        JobRepository(session).update(
            job_id,
            status=JobStatus.SUCCEEDED,
            current_stage=StageName.LLM_POSTPROCESS,
            progress=1.0,
            artifacts=result.artifacts,
            stages=[report.model_dump(mode="json") for report in result.stages],
            clear_error=True,
        )
    log.info("job.succeeded job_id=%s artifacts=%s", job_id, sorted(result.artifacts))
    return {
        "job_id": job_id,
        "status": JobStatus.SUCCEEDED.value,
        "artifacts": result.artifacts,
    }
