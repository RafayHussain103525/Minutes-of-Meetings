"""End-to-end integration test on a real GPU host with real weights.

Skipped by default: it needs CUDA, downloaded model weights, a local LLM server
and a real (private) meeting recording.

    AI_RUN_GPU_TESTS=1 AI_TEST_AUDIO=/path/to/meeting.m4a pytest -m gpu

Asserts the artifact chain rather than exact numbers, so it is stable across
model patch releases.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from config.settings import Settings
from src.pipeline.runner import run_job
from src.schemas.diarization import DiarizationResult
from src.schemas.media import IngestResult, TrackManifest
from src.schemas.mom import MinutesOfMeeting
from src.schemas.separation import SeparationResult
from src.schemas.transcript import MergedDialogue, RawTranscript

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

CASES = ("ingest.json", "denoise.json", "diarization.json", "separation.json",
         "tracks.json", "raw_transcript.json", "dialogue.json", "mom.json")


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        model_cache_dir=Path(os.environ.get("AI_MODEL_CACHE_DIR", "models")),
        device="cuda",
        log_json=False,
    )


@pytest.mark.skipif(
    os.environ.get("AI_RUN_GPU_TESTS") != "1", reason="set AI_RUN_GPU_TESTS=1 to run"
)
def test_full_pipeline_on_real_meeting(tmp_path: Path):
    audio = os.environ.get("AI_TEST_AUDIO")
    if not audio or not Path(audio).is_file():
        pytest.skip("AI_TEST_AUDIO must point at a real recording")

    settings = _settings(tmp_path)
    result = run_job(
        "gpu-integration", audio, settings=settings, work_dir=tmp_path / "job", resume=False
    )

    for artifact in CASES:
        assert Path(result.work_dir, artifact).is_file(), f"missing {artifact}"

    ingest = IngestResult.model_validate_json(
        Path(result.work_dir, "ingest.json").read_text(encoding="utf-8")
    )
    assert ingest.asset.is_canonical

    diarization = DiarizationResult.model_validate_json(
        Path(result.work_dir, "diarization.json").read_text(encoding="utf-8")
    )
    assert diarization.speakers, "no speakers found"
    assert diarization.voiceprints, "no voiceprints extracted"

    separation = SeparationResult.model_validate_json(
        Path(result.work_dir, "separation.json").read_text(encoding="utf-8")
    )
    # The selective-separation contract: only overlaps go through the model.
    assert separation.stats.separated_audio_ratio < 0.5
    assert separation.clips

    manifest = TrackManifest.model_validate_json(
        Path(result.work_dir, "tracks.json").read_text(encoding="utf-8")
    )
    assert all(Path(track.path).is_file() for track in manifest.tracks)

    raw = RawTranscript.model_validate_json(
        Path(result.work_dir, "raw_transcript.json").read_text(encoding="utf-8")
    )
    assert raw.segment_count > 0

    dialogue = MergedDialogue.model_validate_json(
        Path(result.work_dir, "dialogue.json").read_text(encoding="utf-8")
    )
    assert [turn.start for turn in dialogue.turns] == sorted(
        turn.start for turn in dialogue.turns
    )
    assert any(turn.text_roman for turn in dialogue.turns)

    mom = MinutesOfMeeting.model_validate_json(
        Path(result.work_dir, "mom.json").read_text(encoding="utf-8")
    )
    assert mom.executive_summary
