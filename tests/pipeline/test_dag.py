from __future__ import annotations

import pytest

from src.pipeline.context import PipelineContext
from src.pipeline.dag import PipelineError, run_pipeline
from src.schemas.common import StageName, StageStatus
from src.schemas.media import AudioAsset, IngestResult
from src.schemas.mom import MinutesOfMeeting
from src.schemas.transcript import MergedDialogue
from src.stages.base import BaseStage, StageError

CALLS: list[str] = []


class IngestFake(BaseStage):
    name = StageName.INGEST
    artifact_name = "ingest.json"

    def execute(self) -> IngestResult:
        CALLS.append("ingest")
        return IngestResult(
            asset=AudioAsset(
                path=str(self.ctx.path("work", "normalized.wav")),
                sample_rate=16_000,
                channels=1,
                duration_s=5.0,
                codec="pcm_s16le",
            ),
            source_path=str(self.ctx.source_path),
        )


class DialogueFake(BaseStage):
    name = StageName.TRANSCRIBE
    artifact_name = "dialogue.json"

    def execute(self) -> MergedDialogue:
        CALLS.append("dialogue")
        return MergedDialogue(audio_path="x.wav", duration_s=5.0, speakers=["SPK_01"])


class MomFake(BaseStage):
    name = StageName.LLM_POSTPROCESS
    artifact_name = "mom.json"

    def execute(self) -> MinutesOfMeeting:
        CALLS.append("mom")
        return MinutesOfMeeting(title="sync", executive_summary="nothing decided")


class BoomFake(BaseStage):
    name = StageName.DIARIZE
    artifact_name = "diarization.json"

    def execute(self):
        CALLS.append("boom")
        raise StageError("diarizer exploded")


def test_stages_run_in_order(ctx: PipelineContext):
    CALLS.clear()
    result = run_pipeline(ctx, [IngestFake, DialogueFake, MomFake])
    assert CALLS == ["ingest", "dialogue", "mom"]
    assert result.job_id == ctx.job_id
    assert result.duration_s == 5.0
    assert [report.status for report in result.stages] == [StageStatus.SUCCEEDED] * 3
    assert set(result.artifacts) == {"ingest.json", "dialogue.json", "mom.json"}


def test_resume_skips_completed_stages(ctx: PipelineContext):
    run_pipeline(ctx, [IngestFake, DialogueFake, MomFake])
    CALLS.clear()
    second = run_pipeline(ctx, [IngestFake, DialogueFake, MomFake])
    assert CALLS == []
    assert [report.status for report in second.stages] == [StageStatus.SKIPPED] * 3


def test_no_resume_forces_rerun(ctx: PipelineContext):
    # A completed ingest artifact exists, but resume is off: it must re-run.
    IngestFake(ctx).run()
    ctx.resume = False
    CALLS.clear()
    run_pipeline(ctx, [IngestFake, DialogueFake, MomFake])
    assert CALLS == ["ingest", "dialogue", "mom"]


def test_failure_stops_the_dag_with_a_report(ctx: PipelineContext):
    CALLS.clear()
    with pytest.raises(PipelineError) as excinfo:
        run_pipeline(ctx, [IngestFake, BoomFake, MomFake])
    assert CALLS == ["ingest", "boom"]
    report = excinfo.value.report
    assert report is not None
    assert report.stage is StageName.DIARIZE
    assert report.status is StageStatus.FAILED
    assert "diarizer exploded" in (report.error or "")
    assert (ctx.path("stages", "diarize.json")).is_file()
