"""Run one job end to end: ``python -m src.pipeline.runner --audio file.m4a``.

Used by the Celery worker and usable stand-alone on a GPU host without Redis.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections.abc import Sequence
from pathlib import Path

from config.settings import Settings, get_settings
from src.pipeline.context import PipelineContext, ProgressCallback
from src.pipeline.dag import PipelineError, default_stages, run_pipeline
from src.schemas.common import StageName
from src.schemas.jobs import PipelineResult
from src.utils.logging import configure_logging, get_logger

log = get_logger(__name__)


def run_job(
    job_id: str,
    source_path: str | Path,
    *,
    settings: Settings | None = None,
    work_dir: str | Path | None = None,
    resume: bool | None = None,
    progress_cb: ProgressCallback | None = None,
    only_stages: Sequence[StageName] | None = None,
) -> PipelineResult:
    settings = settings or get_settings()
    settings.ensure_directories()
    configure_logging(settings.log_level, settings.log_json)
    ctx = PipelineContext(
        settings=settings,
        job_id=job_id,
        source_path=Path(source_path),
        work_dir=Path(work_dir) if work_dir else settings.job_dir(job_id),
        resume=settings.resume_jobs if resume is None else resume,
        progress_cb=progress_cb,
    )
    stage_classes = None
    if only_stages:
        selected = set(only_stages)
        stage_classes = tuple(cls for cls in default_stages() if cls.name in selected)
        if not stage_classes:
            raise ValueError(f"no known stages in {sorted(stage.value for stage in selected)}")
    return run_pipeline(ctx, stage_classes)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-pipeline",
        description="Run the local multilingual meeting pipeline on one recording.",
    )
    parser.add_argument("--audio", required=True, help="input audio/video file")
    parser.add_argument("--job-id", default=None, help="job id (default: random)")
    parser.add_argument("--work-dir", default=None, help="artifact directory")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="re-run every stage even if its artifact already exists",
    )
    parser.add_argument(
        "--only-stage",
        action="append",
        choices=[stage.value for stage in StageName],
        help="run just these stages (repeatable); useful to regenerate minutes only",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    job_id = args.job_id or uuid.uuid4().hex
    try:
        only_stages = [StageName(value) for value in args.only_stage] if args.only_stage else None
        result = run_job(
            job_id,
            args.audio,
            work_dir=args.work_dir,
            resume=not args.no_resume,
            only_stages=only_stages,
        )
    except PipelineError as exc:
        report = exc.report
        log.error(
            "job.failed",
            job_id=job_id,
            stage=report.stage.value if report else None,
            error=str(exc),
        )
        print(json.dumps({"job_id": job_id, "status": "failed", "error": str(exc)}))
        return 1

    print(
        json.dumps(
            {
                "job_id": result.job_id,
                "status": "succeeded",
                "work_dir": result.work_dir,
                "duration_s": result.duration_s,
                "speakers": result.speakers,
                "artifacts": result.artifacts,
                "mom": result.mom.model_dump(mode="json"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
