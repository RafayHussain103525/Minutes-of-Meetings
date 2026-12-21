from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.llm.client import LLMUnavailableError, extract_json
from src.pipeline.context import PipelineContext
from src.schemas.common import StageStatus
from src.schemas.llm import DialogueDigest, RomanisedBlock, RomanisedTurn
from src.schemas.mom import MinutesOfMeeting
from src.schemas.transcript import (
    DialogueTurn,
    MergedDialogue,
    RawTranscript,
    SpeakerTranscript,
    TranscriptSegment,
)
from src.stages.llm_postprocess import (
    LLMPostprocessStage,
    chunk_turns,
    confidence_note,
    format_dialogue,
    merge_timeline,
)


def _segment(segment_id: str, start: float, end: float, text: str, low: bool = False):
    return TranscriptSegment(
        segment_id=segment_id,
        start=start,
        end=end,
        text=text,
        avg_logprob=-1.4 if low else -0.3,
        low_confidence=low,
    )


@pytest.fixture
def transcript(ctx: PipelineContext) -> RawTranscript:
    raw = RawTranscript(
        audio_path="clean.wav",
        duration_s=12.0,
        asr_model="large-v3",
        compute_type="float16",
        language="ur",
        hotwords=["costing", "quoted amount"],
        tracks=[
            SpeakerTranscript(
                speaker_id="SPK_01",
                audio_path="tracks/SPK_01.wav",
                segments=[
                    _segment("SPK_01-0000", 0.0, 4.0, "costing ka version bhej diya hai"),
                    _segment("SPK_01-0001", 6.0, 8.0, "quoted amount do million"),
                ],
            ),
            SpeakerTranscript(
                speaker_id="SPK_02",
                audio_path="tracks/SPK_02.wav",
                segments=[_segment("SPK_02-0000", 3.5, 5.0, "theek hai", low=True)],
            ),
        ],
    )
    ctx.save_artifact("raw_transcript.json", raw)
    return raw


def test_merge_is_chronological_with_stable_ids(transcript: RawTranscript):
    turns, simultaneous = merge_timeline(transcript)
    assert [turn.start for turn in turns] == [0.0, 3.5, 6.0]
    assert [turn.turn_id for turn in turns] == ["T0001", "T0002", "T0003"]
    assert simultaneous == 2
    assert turns[0].simultaneous is True
    assert turns[1].low_confidence is True


def test_chunking_preserves_order_and_respects_budget(transcript: RawTranscript):
    turns, _ = merge_timeline(transcript)
    chunks = chunk_turns(turns, max_chars=80)
    flattened = [turn.turn_id for chunk in chunks for turn in chunk]
    assert flattened == [turn.turn_id for turn in turns]
    assert len(chunks) >= 2


def test_format_dialogue_prefers_romanised_text():
    turn = DialogueTurn(
        turn_id="T0001",
        start=65.0,
        end=66.0,
        speaker_id="SPK_01",
        text_native="دفتر",
        text_roman="daftar",
        simultaneous=True,
    )
    assert format_dialogue([turn]) == "00:01:05 SPK_01: [overlap] daftar"


class FakeLLMClient:
    """Structured-output stand-in: echoes turn ids, returns valid minutes."""

    def __init__(self, settings) -> None:
        self.settings = settings

    def __enter__(self) -> FakeLLMClient:
        return self

    def __exit__(self, *exc_info) -> None:
        return None

    def chat_json(self, system: str, user: str, schema, **_kwargs):
        if schema is RomanisedBlock:
            ids = re.findall(r"\[(T\d{4}) \|", user)
            return RomanisedBlock(
                turns=[
                    RomanisedTurn(
                        turn_id=turn_id,
                        text_roman=f"roman {turn_id}",
                        repaired_terms=["costing"],
                    )
                    for turn_id in ids
                ]
            )
        if schema is MinutesOfMeeting:
            return MinutesOfMeeting(
                title="Weekly sync",
                executive_summary="Quotation discussed.",
                participants=["SPK_01", "SPK_02"],
            )
        if schema is DialogueDigest:
            return DialogueDigest(summary="chunk digest")
        raise AssertionError(f"unexpected schema {schema}")


def test_stage_writes_romanised_dialogue_and_mom(monkeypatch, ctx, transcript):
    monkeypatch.setattr("src.stages.llm_postprocess.LLMClient", FakeLLMClient)

    report = LLMPostprocessStage(ctx).run()

    assert report.status is StageStatus.SUCCEEDED
    dialogue = ctx.load_artifact("dialogue.json", MergedDialogue)
    assert all(turn.text_roman.startswith("roman T") for turn in dialogue.turns)
    mom = ctx.load_artifact("mom.json", MinutesOfMeeting)
    assert mom.title == "Weekly sync"
    assert mom.generated_by and "vllm" in mom.generated_by


def test_failing_romanisation_batch_splits_and_completes(monkeypatch, ctx, transcript):
    from src.llm.client import LLMError

    calls: list[int] = []

    class SplittingClient(FakeLLMClient):
        def chat_json(self, system: str, user: str, schema, **_kwargs):
            if schema is RomanisedBlock:
                ids = re.findall(r"\[(T\d{4}) \|", user)
                calls.append(len(ids))
                if len(ids) > 1:
                    raise LLMError("answer truncated")
            return super().chat_json(system, user, schema, **_kwargs)

    monkeypatch.setattr("src.stages.llm_postprocess.LLMClient", SplittingClient)
    report = LLMPostprocessStage(ctx).run()

    assert report.status is StageStatus.SUCCEEDED
    assert calls[0] == 3
    assert calls.count(1) == 3
    dialogue = ctx.load_artifact("dialogue.json", MergedDialogue)
    assert all(turn.text_roman.startswith("roman T") for turn in dialogue.turns)


def test_llm_outage_degrades_but_keeps_transcript(monkeypatch, ctx, transcript):
    class DownClient(FakeLLMClient):
        def chat_json(self, system: str, user: str, schema, **_kwargs):
            raise LLMUnavailableError("connection refused")

    ctx.settings.llm.skip_on_unavailable = True
    monkeypatch.setattr("src.stages.llm_postprocess.LLMClient", DownClient)

    report = LLMPostprocessStage(ctx).run()

    assert report.status is StageStatus.DEGRADED
    dialogue_path = ctx.path("dialogue.json")
    assert dialogue_path.is_file()
    assert "ka version" in dialogue_path.read_text(encoding="utf-8")
    mom = ctx.load_artifact("mom.json", MinutesOfMeeting)
    assert "unavailable" in mom.executive_summary.lower()
    # No model server: the transcript must still be Roman script, not Urdu.
    dialogue = ctx.load_artifact("dialogue.json", MergedDialogue)
    assert dialogue.romanised is True
    assert dialogue.turns[0].text_roman_source == "rule"
    assert "ka version" in (dialogue.turns[0].text_roman or "")
    assert "tum kaise ho" not in dialogue.turns[0].text_roman


def test_urdu_turn_is_romanised_without_any_model(monkeypatch, ctx):
    raw = RawTranscript(
        audio_path="clean.wav",
        duration_s=2.0,
        asr_model="large-v3",
        compute_type="int8",
        language="ur",
        tracks=[
            SpeakerTranscript(
                speaker_id="SPK_01",
                audio_path="tracks/SPK_01.wav",
                segments=[_segment("SPK_01-0000", 0.0, 2.0, "تم کیسے ہو")],
            )
        ],
    )
    ctx.save_artifact("raw_transcript.json", raw)
    ctx.settings.llm.skip_on_unavailable = True

    class DownClient(FakeLLMClient):
        def chat_json(self, system: str, user: str, schema, **_kwargs):
            raise LLMUnavailableError("connection refused")

    monkeypatch.setattr("src.stages.llm_postprocess.LLMClient", DownClient)
    LLMPostprocessStage(ctx).run()

    dialogue = ctx.load_artifact("dialogue.json", MergedDialogue)
    assert dialogue.turns[0].text_roman == "tum kaise ho"
    assert dialogue.turns[0].text_native == "تم کیسے ہو"



def test_llm_outage_fails_when_degradation_is_disabled(monkeypatch, ctx, transcript):
    class DownClient(FakeLLMClient):
        def chat_json(self, system: str, user: str, schema, **_kwargs):
            raise LLMUnavailableError("connection refused")

    monkeypatch.setattr("src.stages.llm_postprocess.LLMClient", DownClient)
    report = LLMPostprocessStage(ctx).run()
    assert report.status is StageStatus.FAILED
    assert "connection refused" in (report.error or "")


def test_confidence_note_stays_silent_below_half():
    assert confidence_note(1, 4) == ""
    assert confidence_note(0, 4) == ""
    assert confidence_note(3, 4).startswith("Warning: 3 of 4")


def test_mostly_low_confidence_transcript_is_marked_at_the_top(monkeypatch, ctx):
    """The music bed flags most turns; the summary must say so, not read clean."""
    raw = RawTranscript(
        audio_path="clean.wav",
        duration_s=4.0,
        asr_model="large-v3",
        compute_type="int8",
        language="ur",
        tracks=[
            SpeakerTranscript(
                speaker_id="SPK_01",
                audio_path="tracks/SPK_01.wav",
                segments=[
                    _segment("SPK_01-0000", 0.0, 2.0, "x", low=True),
                    _segment("SPK_01-0001", 2.0, 4.0, "y", low=True),
                ],
            )
        ],
    )
    ctx.save_artifact("raw_transcript.json", raw)
    monkeypatch.setattr("src.stages.llm_postprocess.LLMClient", FakeLLMClient)
    LLMPostprocessStage(ctx).run()
    mom = ctx.load_artifact("mom.json", MinutesOfMeeting)
    assert mom.executive_summary.startswith("Warning: 2 of 2")
    assert "Quotation discussed." in mom.executive_summary


def test_extract_json_handles_fences_and_preamble():
    payload = 'Sure, here you go:\n```json\n{"title": "x"}\n```'
    assert extract_json(payload) == {"title": "x"}
    with pytest.raises(Exception):
        extract_json("no json here")
