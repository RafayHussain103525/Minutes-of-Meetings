from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from src.schemas.diarization import DiarizationResult, DiarizationTurn, OverlapWindow, Voiceprint
from src.schemas.media import AudioAsset, TrackManifest
from src.schemas.transcript import DialogueTurn, MergedDialogue


def test_turn_round_trip_and_derived_duration():
    turn = DiarizationTurn(start=1.0, end=2.5, speaker_id="SPK_01", overlap=True)
    restored = DiarizationTurn.model_validate_json(turn.model_dump_json())
    assert restored == turn
    assert restored.duration_s == pytest.approx(1.5)


def test_turn_rejects_inverted_span():
    with pytest.raises(ValidationError):
        DiarizationTurn(start=5.0, end=4.0, speaker_id="SPK_01")


def test_overlap_window_needs_two_speakers():
    with pytest.raises(ValidationError):
        OverlapWindow(start=0.0, end=1.0, speaker_ids=["SPK_01"])


def test_contracts_forbid_unknown_fields():
    with pytest.raises(ValidationError):
        AudioAsset(
            path="x.wav",
            sample_rate=16_000,
            channels=1,
            duration_s=1.0,
            smuggled_field=True,
        )


def test_voiceprint_dimension_tracks_embedding():
    print_ = Voiceprint(
        speaker_id="SPK_01",
        embedding=[0.1, 0.2, 0.3],
        backend="ecapa",
        model_id="speechrec",
    )
    assert print_.dimension == 3


def test_diarization_result_helpers():
    result = DiarizationResult(
        audio_path="clean.wav",
        duration_s=10.0,
        sample_rate=16_000,
        speakers=[{"speaker_id": "SPK_01", "turn_count": 1, "speech_s": 2.0}],
        turns=[
            {"start": 0.0, "end": 2.0, "speaker_id": "SPK_01"},
            {"start": 3.0, "end": 4.0, "speaker_id": "SPK_02"},
        ],
        voiceprints=[
            {
                "speaker_id": "SPK_01",
                "embedding": [1.0, 0.0],
                "backend": "ecapa",
                "model_id": "m",
            }
        ],
    )
    assert result.speaker_ids == ["SPK_01"]
    assert len(result.turns_for("SPK_01")) == 1
    assert result.voiceprint_for("SPK_01") is not None


def test_dialogue_tracks_romanisation_state():
    dialogue = MergedDialogue(
        audio_path="a.wav",
        duration_s=4.0,
        speakers=["SPK_01"],
        turns=[
            DialogueTurn(
                turn_id="T0001",
                start=0.0,
                end=2.0,
                speaker_id="SPK_01",
                text_native="دفتر",
                text_roman="daftar",
            )
        ],
    )
    assert dialogue.romanised is True
    assert json.loads(dialogue.model_dump_json())["turns"][0]["text_roman"] == "daftar"


def test_track_manifest_paths():
    asset = AudioAsset(
        path="tracks/SPK_01.wav",
        sample_rate=16_000,
        channels=1,
        duration_s=5.0,
        codec="pcm_s16le",
    )
    assert asset.is_canonical is True
    manifest = TrackManifest(
        tracks=[
            {
                "speaker_id": "SPK_01",
                "path": asset.path,
                "duration_s": 5.0,
                "sample_rate": 16_000,
            }
        ],
        duration_s=5.0,
        sample_rate=16_000,
        total_speakers=1,
    )
    assert manifest.track_paths == {"SPK_01": "tracks/SPK_01.wav"}
