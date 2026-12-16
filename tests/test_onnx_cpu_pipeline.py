"""CPU ONNX smoke tests: 12 threads, one model at a time, 16 GB ceiling.

These tests do not need the real weights. They build a tiny ONNX graph for the
session factory, and use an identity-mask stand-in for MossFormer2 so the
windowed denoise path, the RAM lease and the ASR rescue ordering are exercised
end to end on synthetic audio.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from config.settings import Settings
from src.pipeline.context import PipelineContext
from src.pipeline.vram import VRAMManager, resident_memory_mb
from src.runtime.ort_session import (
    ORTModelMissingError,
    create_cpu_session,
    session_metrics,
)
from src.schemas.common import StageStatus
from src.schemas.diarization import DiarizationResult, DiarizationTurn
from src.schemas.media import AudioAsset, AudioTrack, DenoiseResult, IngestResult, TrackManifest
from src.schemas.transcript import RawTranscript, TranscriptSegment
from src.stages.denoise import DenoiseStage
from src.stages.diarize import mark_overlaps
from src.stages.separate import plan_clean_segments, separation_windows
from src.stages.transcribe import TranscribeStage, choose_language
from src.utils import audio
from tests.conftest import write_silence

RATE_48K = 48_000
SIXTEEN_GB_MB = 16 * 1024.0


def _tiny_identity_onnx(path: Path) -> Path:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "identity",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, 4])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    # ORT 1.20 reads IR <= 10; onnx 1.23 defaults to a newer one.
    model.ir_version = 9
    onnx.save(model, str(path))
    return path


def test_cpu_session_forces_cpu_provider_and_12_threads(tmp_path: Path):
    path = _tiny_identity_onnx(tmp_path / "identity.onnx")

    session = create_cpu_session(path, threads=12)

    assert session.get_providers() == ["CPUExecutionProvider"]
    metrics = session_metrics(session)
    assert metrics["intra_op_threads"] == 12.0
    assert metrics["inter_op_threads"] == 1.0
    output = session.run(None, {"x": np.ones((2, 4), dtype=np.float32)})[0]
    assert output.shape == (2, 4)


def test_missing_artifact_names_the_export_command(tmp_path: Path):
    with pytest.raises(ORTModelMissingError) as error:
        create_cpu_session(tmp_path / "nope.onnx")
    assert "export_models_onnx.py" in str(error.value)


def test_cpu_threads_env_is_the_master_switch(monkeypatch, tmp_path: Path):
    path = _tiny_identity_onnx(tmp_path / "identity.onnx")
    monkeypatch.setenv("AI_CPU_THREADS", "6")
    session = create_cpu_session(path)
    assert session_metrics(session)["intra_op_threads"] == 6.0


class _IdentityMask:
    def get_inputs(self):
        return [SimpleNamespace(name="fbanks")]

    def run(self, _outputs, feeds):
        frames = feeds["fbanks"].shape[1]
        return [np.ones((1, frames, 961), dtype=np.float32)]


def _denoise_ctx(tmp_path: Path, seconds: float = 10.0) -> PipelineContext:
    settings = Settings(
        data_dir=tmp_path / "data",
        model_cache_dir=tmp_path / "models",
        device="cpu",
        log_json=False,
        allow_degraded_stages=False,
    )
    settings.denoise.mossformer_onnx_path = tmp_path / "stub.onnx"
    settings.denoise.mossformer_onnx_path.write_bytes(b"stub")
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    source = work / "normalized.wav"
    t = np.arange(int(seconds * RATE_48K)) / RATE_48K
    # Two voices plus room tone: the kind of 10 s clip Stage 2 must survive.
    signal = 0.25 * np.sin(2 * np.pi * 180 * t) + 0.2 * np.sin(2 * np.pi * 320 * t)
    audio.write_wav(source, signal.astype(np.float32), RATE_48K)
    ctx = PipelineContext(
        settings=settings,
        job_id="job-onnx",
        source_path=source,
        work_dir=work,
    )
    asset = AudioAsset(
        path=str(source),
        sample_rate=RATE_48K,
        channels=1,
        duration_s=seconds,
        codec="pcm_s16le",
        size_bytes=source.stat().st_size,
    )
    ctx.save_artifact("ingest.json", IngestResult(asset=asset, source_path=str(source)))
    return ctx


def test_ten_second_clip_denoises_under_16gb_and_releases_the_session(monkeypatch, tmp_path: Path):
    ctx = _denoise_ctx(tmp_path)
    monkeypatch.setattr("src.stages.denoise.create_cpu_session", lambda *_a, **_k: _IdentityMask())
    before = resident_memory_mb() or 0.0

    report = DenoiseStage(ctx).run()

    after = resident_memory_mb() or 0.0
    assert report.status is StageStatus.SUCCEEDED
    assert after - before < SIXTEEN_GB_MB
    assert report.metrics["rss_mb"] > 0
    # The lease must be empty: no session survives into Stage 3.
    assert ctx.vram.resident == ()
    assert ctx.vram.owner is None
    result = ctx.load_artifact("denoise.json", DenoiseResult)
    samples, rate = audio.read_wav(result.asset.path)
    assert rate == 16_000
    assert abs(samples.size / rate - 10.0) < 0.1


def test_lease_reports_a_leaked_session_instead_of_hiding_it():
    manager = VRAMManager(device="cpu", strict=True)
    with pytest.raises(Exception):
        with manager.lease("denoise", ("mossformer2_se_48k",)):
            manager.register("mossformer2_se_48k", object())
    assert manager.resident == ()


def test_synthetic_overlap_is_detected():
    turns = [
        DiarizationTurn(start=0.0, end=4.0, speaker_id="SPK_01"),
        DiarizationTurn(start=2.0, end=6.0, speaker_id="SPK_02"),
        DiarizationTurn(start=7.0, end=8.0, speaker_id="SPK_01"),
    ]
    _marked, windows = mark_overlaps(turns, Settings().diarization)
    assert len(windows) == 1
    assert (windows[0].start, windows[0].end) == (2.0, 4.0)


def test_separation_only_touches_overlap_windows():
    turns = [
        DiarizationTurn(start=0.0, end=4.0, speaker_id="SPK_01"),
        DiarizationTurn(start=2.0, end=6.0, speaker_id="SPK_02"),
    ]
    _marked, windows = mark_overlaps(turns, Settings().diarization)
    cfg = Settings().separation
    crops = separation_windows(windows, duration=10.0, cfg=cfg)[0][1]
    # 0.15 s of context on each side, never the clean 0-2 s or 4-6 s speech.
    assert crops == [(1.85, 4.15)]
    clean = plan_clean_segments(turns, windows, cfg.min_clip_s, cfg.merge_same_speaker_gap_s)
    # The overlap is cut out of both turns; each speaker keeps their clean edge.
    assert clean == [("SPK_01", 0.0, 2.0), ("SPK_02", 4.0, 6.0)]


def test_language_choice_stays_inside_the_product_scope():
    assert choose_language({"pa": 0.9, "ur": 0.05, "en": 0.04}, ("ur", "en")) == "ur"
    assert choose_language({"en": 0.7, "ur": 0.2}, ("ur", "en")) == "en"
    assert choose_language({"pa": 0.9}, ("ur", "en")) is None


class _FakeWhisper:
    def __init__(self, kind: str) -> None:
        self.kind = kind


def test_transcribe_rescue_runs_after_the_primary_model_unloads(monkeypatch, tmp_path: Path):
    ctx = _denoise_ctx(tmp_path, seconds=4.0)
    track_path = write_silence(ctx.path("tracks", "SPK_01.wav"), seconds=4.0)
    ctx.save_artifact(
        "tracks.json",
        TrackManifest(
            tracks=[
                AudioTrack(
                    speaker_id="SPK_01",
                    path=str(track_path),
                    duration_s=4.0,
                    sample_rate=16_000,
                )
            ],
            duration_s=4.0,
            sample_rate=16_000,
            total_speakers=1,
        ),
    )
    ctx.save_artifact(
        "diarization.json",
        DiarizationResult(
            audio_path=str(ctx.path("work", "denoised.wav")),
            duration_s=4.0,
            sample_rate=16_000,
            turns=[DiarizationTurn(start=0.5, end=1.5, speaker_id="SPK_01")],
        ),
    )

    seen: list[tuple[str, ...]] = []

    def fake_transcribe(model, path, **_kwargs):
        seen.append(ctx.vram.resident)
        if model.kind == "rescue":
            return (
                [
                    TranscriptSegment(
                        segment_id="r", start=0.0, end=1.0, text="rescued text", avg_logprob=-0.1
                    )
                ],
                "en",
            )
        return (
            [
                TranscriptSegment(
                    segment_id="p",
                    start=0.5,
                    end=1.5,
                    text="garbled",
                    avg_logprob=-1.2,
                    low_confidence=True,
                    confidence_reason="logprob",
                )
            ],
            "ur",
        )

    stage = TranscribeStage(ctx)
    monkeypatch.setattr("src.stages.transcribe.transcribe_track", fake_transcribe)
    monkeypatch.setattr(stage, "_build_model", lambda: _FakeWhisper("primary"))
    monkeypatch.setattr(stage, "_build_rescue_model", lambda: _FakeWhisper("rescue"))

    report = stage.run()

    assert report.status is StageStatus.SUCCEEDED
    assert ("whisper",) in seen
    assert ("whisper_rescue",) in seen
    # The whole point: the two Whisper models are never resident together.
    assert all("whisper" not in resident or "whisper_rescue" not in resident for resident in seen)
    raw = ctx.load_artifact("raw_transcript.json", RawTranscript)
    assert raw.tracks[0].segments[0].text == "rescued text"
    assert report.metrics["rescued_segments"] == 1.0
    assert ctx.vram.resident == ()
