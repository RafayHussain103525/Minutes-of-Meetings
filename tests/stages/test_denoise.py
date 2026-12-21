from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from src.pipeline.context import PipelineContext
from src.schemas.common import StageStatus
from src.schemas.media import AudioAsset, DenoiseResult, IngestResult
from src.stages.base import StageDependencyError
from src.stages.denoise import DenoiseStage, window_starts
from src.utils import audio
from tests.conftest import write_silence

RATE_48K = 48_000


class IdentityMaskSession:
    """Fake MossFormer2: a mask of ones leaves the window untouched."""

    def __init__(self) -> None:
        self.calls = 0

    def get_inputs(self):
        return [types.SimpleNamespace(name="fbanks")]

    def run(self, _outputs, feeds):
        features = feeds["fbanks"]
        self.calls += 1
        return [np.ones((1, features.shape[1], 961), dtype=np.float32)]


@pytest.fixture
def ingest_ctx(ctx: PipelineContext) -> PipelineContext:
    source = ctx.path("work", "normalized.wav")
    samples = (0.2 * np.sin(2 * np.pi * 220 * np.arange(RATE_48K * 3) / RATE_48K)).astype(
        np.float32
    )
    audio.write_wav(source, samples, RATE_48K)
    asset = AudioAsset(
        path=str(source),
        sample_rate=RATE_48K,
        channels=1,
        duration_s=3.0,
        codec="pcm_s16le",
        size_bytes=source.stat().st_size,
    )
    ctx.save_artifact("ingest.json", IngestResult(asset=asset, source_path=str(source)))
    return ctx


def _use_identity_model(monkeypatch, ctx: PipelineContext) -> IdentityMaskSession:
    session = IdentityMaskSession()
    artifact = ctx.path("work", "mossformer2_se_48k.int8.onnx")
    artifact.write_bytes(b"stub")
    ctx.settings.denoise.mossformer_onnx_path = artifact
    monkeypatch.setattr(
        "src.stages.denoise.create_cpu_session", lambda *_a, **_k: session
    )
    return session


def test_window_starts_cover_the_signal_with_overlap():
    starts = window_starts(length=10 * RATE_48K, window=4 * RATE_48K, hop=3 * RATE_48K)
    assert starts[0] == 0
    assert starts[-1] + 4 * RATE_48K >= 10 * RATE_48K
    # 3 s hop with a 4 s window is 1 s of overlap between neighbours.
    assert starts == [0, 144_000, 288_000]


def test_mossformer_writes_16k_mono_and_keeps_the_speech(monkeypatch, ingest_ctx):
    session = _use_identity_model(monkeypatch, ingest_ctx)

    report = DenoiseStage(ingest_ctx).run()

    assert report.status is StageStatus.SUCCEEDED
    result = ingest_ctx.load_artifact("denoise.json", DenoiseResult)
    assert result.asset.sample_rate == 16_000
    assert result.asset.channels == 1
    assert result.mossformer_applied is True
    assert result.denoise_backend == "mossformer2_se_48k"
    assert Path(result.asset.path).name == "denoised.wav"
    # One identity-mask pass per 4 s window; the 3 s file needs one.
    assert session.calls == 1
    assert report.metrics["mossformer_windows"] == 1.0
    samples, rate = audio.read_wav(result.asset.path)
    assert rate == 16_000
    assert abs(samples.size / rate - 3.0) < 0.05
    assert audio.rms_dbfs(samples) > -30.0


def test_mossformer_streams_multiple_windows(monkeypatch, ingest_ctx):
    source = ingest_ctx.path("work", "normalized.wav")
    samples = (0.2 * np.sin(2 * np.pi * 220 * np.arange(RATE_48K * 10) / RATE_48K)).astype(
        np.float32
    )
    audio.write_wav(source, samples, RATE_48K)
    asset = AudioAsset(
        path=str(source),
        sample_rate=RATE_48K,
        channels=1,
        duration_s=10.0,
        codec="pcm_s16le",
        size_bytes=source.stat().st_size,
    )
    ingest_ctx.save_artifact("ingest.json", IngestResult(asset=asset, source_path=str(source)))
    session = _use_identity_model(monkeypatch, ingest_ctx)

    report = DenoiseStage(ingest_ctx).run()

    assert report.status is StageStatus.SUCCEEDED
    # 10 s with a 4 s window and 3.75 s hop: windows at 0, 3.75 and 6.0 s.
    assert session.calls == 3
    assert report.metrics["mossformer_windows"] == 3.0
    out, rate = audio.read_wav(ingest_ctx.load_artifact("denoise.json", DenoiseResult).asset.path)
    assert rate == 16_000
    assert abs(out.size / rate - 10.0) < 0.05
    assert audio.rms_dbfs(out) > -30.0


def test_missing_onnx_artifact_degrades_to_a_16k_asset(monkeypatch, ingest_ctx):
    ingest_ctx.settings.allow_degraded_stages = True
    monkeypatch.setattr(
        "src.stages.denoise.audio.resample_wav",
        lambda *_a, **_k: (_ for _ in ()).throw(audio.AudioError("no ffmpeg")),
    )

    report = DenoiseStage(ingest_ctx).run()

    assert report.status is StageStatus.DEGRADED
    assert any("export_models_onnx.py" in warning for warning in report.warnings)
    result = ingest_ctx.load_artifact("denoise.json", DenoiseResult)
    # The degraded path still hands Stage 3 a canonical 16 kHz asset, not 48 kHz.
    assert result.asset.sample_rate == 16_000
    assert result.mossformer_applied is False
    assert result.denoise_backend == "disabled"


def test_missing_onnx_artifact_fails_loudly_by_default(monkeypatch, ingest_ctx):
    report = DenoiseStage(ingest_ctx).run()
    assert report.status is StageStatus.FAILED
    # INT8 is tried first, then the FP32 graph; the error names the last path.
    assert "mossformer2_se_48k" in (report.error or "")
    assert "Export it first" in (report.error or "")


def test_a_bad_window_warns_but_never_loses_the_audio(monkeypatch, ingest_ctx):
    class Broken(IdentityMaskSession):
        def run(self, _outputs, feeds):
            raise RuntimeError("ORT session closed")

    artifact = ingest_ctx.path("work", "mossformer2_se_48k.int8.onnx")
    artifact.write_bytes(b"stub")
    ingest_ctx.settings.denoise.mossformer_onnx_path = artifact
    monkeypatch.setattr("src.stages.denoise.create_cpu_session", lambda *_a, **_k: Broken())
    monkeypatch.setattr(
        "src.stages.denoise.audio.resample_wav",
        lambda *_a, **_k: (_ for _ in ()).throw(audio.AudioError("no ffmpeg")),
    )

    report = DenoiseStage(ingest_ctx).run()

    assert report.status is StageStatus.DEGRADED
    assert any("MossFormer2 failed on window" in warning for warning in report.warnings)
    samples, rate = audio.read_wav(ingest_ctx.load_artifact("denoise.json", DenoiseResult).asset.path)
    assert samples.size > 0 and rate == 16_000


def test_demucs_is_opt_in_and_reports_when_it_removed_nothing(monkeypatch, ingest_ctx):
    class FakeSeparator:
        samplerate = 44_100

        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        def separate_audio_file(self, path: str):
            voice = np.full((2, 44_100), 0.2, dtype=np.float32)
            return voice, {"vocals": voice}

    module = types.ModuleType("demucs.api")
    module.Separator = FakeSeparator
    package = types.ModuleType("demucs")
    package.api = module
    monkeypatch.setitem(sys.modules, "demucs", package)
    monkeypatch.setitem(sys.modules, "demucs.api", module)

    ingest_ctx.settings.denoise.enable_demucs = True
    _use_identity_model(monkeypatch, ingest_ctx)
    monkeypatch.setattr("src.stages.denoise.audio.energy_ratio", lambda *_a, **_k: 0.91)

    report = DenoiseStage(ingest_ctx).run()

    result = ingest_ctx.load_artifact("denoise.json", DenoiseResult)
    assert result.demucs_effective is False
    assert result.vocals_energy_ratio == pytest.approx(0.91)
    assert any("background not removed" in warning for warning in report.warnings)


def test_denoise_disabled_still_resamples_to_16k(monkeypatch, ingest_ctx):
    ingest_ctx.settings.denoise.enabled = False
    monkeypatch.setattr(
        "src.stages.denoise.audio.resample_wav",
        lambda *_a, **_k: (_ for _ in ()).throw(audio.AudioError("no ffmpeg")),
    )
    report = DenoiseStage(ingest_ctx).run()
    assert report.status is StageStatus.DEGRADED
    assert ingest_ctx.load_artifact("denoise.json", DenoiseResult).asset.sample_rate == 16_000


def test_silence_asset_fixture_helper_is_unused_but_valid(tmp_path: Path):
    # Keeps the shared conftest helper exercised after the 48 kHz fixture change.
    write_silence(tmp_path / "quiet.wav", seconds=1.0)
    assert (tmp_path / "quiet.wav").is_file()
