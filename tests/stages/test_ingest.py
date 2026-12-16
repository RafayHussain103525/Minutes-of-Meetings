from __future__ import annotations

from pathlib import Path

import pytest

from src.pipeline.context import PipelineContext
from src.schemas.common import StageStatus
from src.schemas.media import AudioAsset, IngestResult, LoudnessMeasurement
from src.stages.ingest import IngestStage
from src.utils import audio


def _probe(duration: float = 12.5) -> audio.ProbeInfo:
    return audio.ProbeInfo(
        duration_s=duration,
        sample_rate=44_100,
        channels=2,
        codec="aac",
        bit_depth=None,
        has_audio=True,
        container="mov,mp4,m4a",
        size_bytes=2048,
    )


def test_standardises_and_records_loudnorm(monkeypatch, ctx: PipelineContext):
    measured = LoudnessMeasurement(
        input_i=-27.5, input_tp=-3.2, input_lra=7.4, input_thresh=-37.1, target_offset=0.2
    )
    captured: dict[str, object] = {}
    monkeypatch.setattr("src.stages.ingest.audio.probe_media", lambda *a, **k: _probe())
    monkeypatch.setattr("src.stages.ingest.audio.measure_loudness", lambda *a, **k: measured)

    def fake_standardise(source, destination, settings, measured=None, **kwargs):
        captured["measured"] = measured
        captured["destination"] = Path(destination)
        captured["leveling"] = kwargs.get("leveling")
        captured["target_rate"] = kwargs.get("target_rate")
        return Path(destination)

    monkeypatch.setattr("src.stages.ingest.audio.standardise_audio", fake_standardise)
    asset = AudioAsset(
        path=str(ctx.path("work", "normalized.wav")),
        sample_rate=16_000,
        channels=1,
        duration_s=12.4,
        codec="pcm_s16le",
        size_bytes=1000,
    )
    monkeypatch.setattr("src.stages.ingest.audio.probe_asset", lambda *a, **k: asset)

    report = IngestStage(ctx).run()

    assert report.status is StageStatus.SUCCEEDED
    assert captured["measured"] is measured
    assert captured["destination"].name == "normalized.wav"
    # Far-field leveling first, and a 48 kHz asset for MossFormer2_SE_48K.
    assert captured["leveling"] is True
    assert captured["target_rate"] == 48_000
    result = ctx.load_artifact("ingest.json", IngestResult)
    assert result.asset.sample_rate == 16_000
    assert result.source_asset is not None and result.source_asset.channels == 2
    assert report.metrics["source_duration_s"] == pytest.approx(12.5)
    assert (ctx.path("stages", "ingest.json")).is_file()


def test_rejects_unsupported_container(settings, tmp_path: Path):
    source = tmp_path / "notes.txt"
    source.write_text("not audio", encoding="utf-8")
    ctx = PipelineContext(
        settings=settings, job_id="bad", source_path=source, work_dir=tmp_path / "work"
    )
    report = IngestStage(ctx).run()
    assert report.status is StageStatus.FAILED
    assert "unsupported container" in (report.error or "")


def test_rejects_video_without_audio(monkeypatch, ctx: PipelineContext):
    silent = _probe()
    monkeypatch.setattr(
        "src.stages.ingest.audio.probe_media",
        lambda *a, **k: audio.ProbeInfo(
            duration_s=silent.duration_s,
            sample_rate=0,
            channels=0,
            codec=None,
            bit_depth=None,
            has_audio=False,
            container="mp4",
            size_bytes=10,
        ),
    )
    report = IngestStage(ctx).run()
    assert report.status is StageStatus.FAILED
    assert "no audio stream" in (report.error or "")


def test_loudnorm_filter_uses_measurements(settings):
    measured = LoudnessMeasurement(
        input_i=-24.0, input_tp=-2.0, input_lra=6.0, input_thresh=-34.0, target_offset=0.0
    )
    spec = audio.build_loudnorm_filter(settings.audio, measured)
    assert "measured_I=-24.0" in spec
    assert "linear=true" in spec
    assert spec.endswith("aresample=16000")


def test_loudnorm_filter_single_pass_without_measurement(settings):
    spec = audio.build_loudnorm_filter(settings.audio, None)
    assert "measured_I" not in spec
    assert "loudnorm=I=-16.0" in spec


def test_leveling_runs_before_loudnorm_and_can_target_48k(settings):
    spec = audio.build_loudnorm_filter(
        settings.audio, None, leveling=True, target_rate=48_000
    )
    assert spec.startswith("dynaudnorm=f=150:g=15:p=0.9:m=10,")
    assert spec.index("dynaudnorm") < spec.index("loudnorm")
    assert spec.endswith("aresample=48000")
