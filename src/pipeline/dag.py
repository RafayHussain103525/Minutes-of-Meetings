"""The seven-stage DAG orchestrator.

Stages run strictly in order on one GPU. Each stage writes its own JSON
artifact, which makes the run resumable: a crashed job restarts at the first
stage whose artifact is missing instead of re-running demucs on a two hour
recording.
"""

from __future__ import annotations

from collections.abc import Sequence

from src.pipeline.context import PipelineContext
from src.schemas.common import StageReport, StageStatus, utcnow
from src.schemas.jobs import PipelineResult
from src.schemas.media import IngestResult
from src.schemas.mom import MinutesOfMeeting
from src.schemas.transcript import MergedDialogue
from src.stages.base import BaseStage
from src.utils.io import write_json
from src.utils.logging import get_logger, log_context

log = get_logger(__name__)


class PipelineError(RuntimeError):
    """A stage failed; ``report`` carries the structured cause."""

    def __init__(self, message: str, report: StageReport | None = None) -> None:
        super().__init__(message)
        self.report = report


def default_stages() -> tuple[type[BaseStage], ...]:
    # Imported here (not at module import) so the API process can import the
    # orchestrator without pulling in every stage module.
    from src.stages.assemble import AssembleStage
    from src.stages.denoise import DenoiseStage
    from src.stages.diarize import DiarizeStage
    from src.stages.ingest import IngestStage
    from src.stages.llm_postprocess import LLMPostprocessStage
    from src.stages.separate import SeparateStage
    from src.stages.transcribe import TranscribeStage

    return (
        IngestStage,
        DenoiseStage,
        DiarizeStage,
        SeparateStage,
        AssembleStage,
        TranscribeStage,
        LLMPostprocessStage,
    )


def _skipped_report(ctx: PipelineContext, stage: BaseStage) -> StageReport:
    return StageReport(
        stage=stage.name,
        status=StageStatus.SKIPPED,
        started_at=utcnow(),
        finished_at=utcnow(),
        duration_s=0.0,
        artifact=ctx.artifact_relpath(stage.artifact_name) if stage.artifact_name else None,
    )


def run_pipeline(
    ctx: PipelineContext,
    stage_classes: Sequence[type[BaseStage]] | None = None,
) -> PipelineResult:
    classes = tuple(stage_classes) if stage_classes is not None else default_stages()
    reports: list[StageReport] = []

    with log_context(job_id=ctx.job_id):
        log.info("pipeline.start", stages=[cls.name.value for cls in classes])
        for stage_class in classes:
            stage = stage_class(ctx)
            if ctx.resume and stage.is_complete():
                report = _skipped_report(ctx, stage)
                ctx.record_stage_report(report)
                reports.append(report)
                log.info("stage.resume_skipped", stage=stage.name.value)
                continue

            report = stage.run()
            reports.append(report)
            if not report.ok:
                raise PipelineError(
                    f"stage {stage.name.value} failed: {report.error or 'unknown error'}",
                    report,
                )

        ingest = ctx.load_artifact("ingest.json", IngestResult)
        dialogue = ctx.load_artifact("dialogue.json", MergedDialogue)
        mom = ctx.load_artifact("mom.json", MinutesOfMeeting)
        result = PipelineResult(
            job_id=ctx.job_id,
            work_dir=str(ctx.work_dir),
            duration_s=ingest.asset.duration_s,
            speakers=dialogue.speakers,
            stages=reports,
            artifacts=dict(ctx.artifacts),
            dialogue=dialogue,
            mom=mom,
        )
        write_json(ctx.path("result.json"), result)
        log.info(
            "pipeline.complete",
            stages=len(reports),
            duration_s=ingest.asset.duration_s,
            speakers=len(dialogue.speakers),
            turns=len(dialogue.turns),
        )
    return result
