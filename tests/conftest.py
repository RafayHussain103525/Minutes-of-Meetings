from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from config.settings import Settings
from src.pipeline.context import PipelineContext


def write_silence(path: Path, seconds: float = 1.0, sample_rate: int = 16_000) -> Path:
    """Write a valid PCM16 mono WAV without needing soundfile/ffmpeg."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = int(seconds * sample_rate)
    pcm = np.zeros(frames, dtype="<i2").tobytes()
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm)
    return path


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        model_cache_dir=tmp_path / "models",
        device="cpu",
        strict_vram=True,
        log_json=False,
        allow_degraded_stages=False,
    )


@pytest.fixture
def source_audio(tmp_path: Path) -> Path:
    return write_silence(tmp_path / "uploads" / "meeting.wav", seconds=8.0)


@pytest.fixture
def ctx(settings: Settings, source_audio: Path, tmp_path: Path) -> PipelineContext:
    return PipelineContext(
        settings=settings,
        job_id="job-test",
        source_path=source_audio,
        work_dir=tmp_path / "work",
    )
