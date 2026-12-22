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
    is_latin_text,
    merge_timeline,
    sanitize_minutes,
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


def _stage_with_client(monkeypatch, ctx, raw, client_cls):
    ctx.save_artifact("raw_transcript.json", raw)
    monkeypatch.setattr("src.stages.llm_postprocess.LLMClient", client_cls)
    return LLMPostprocessStage(ctx).run()


def test_llm_echo_of_urdu_keeps_rule_romanisation(monkeypatch, ctx):
    """WP3(a): native-script echo must not overwrite the rule romanisation."""
    raw = RawTranscript(
        audio_path="clean.wav",
        duration_s=3.0,
        asr_model="audio_llm:Qwen3-Omni-30B-A3B-Instruct-Q4_K_M",
        compute_type="remote",
        language="ur",
        tracks=[
            SpeakerTranscript(
                speaker_id="SPK_01",
                audio_path="tracks/SPK_01.wav",
                segments=[_segment("SPK_01-llm0000", 0.0, 3.0, "تم کیسے ہو")],
            )
        ],
    )

    class EchoClient(FakeLLMClient):
        def chat_json(self, system: str, user: str, schema, **kwargs):
            if schema is RomanisedBlock:
                return RomanisedBlock(
                    turns=[RomanisedTurn(turn_id="T0001", text_roman="تم کیسے ہو")]
                )
            return super().chat_json(system, user, schema, **kwargs)

    report = _stage_with_client(monkeypatch, ctx, raw, EchoClient)
    assert report.status in (StageStatus.SUCCEEDED, StageStatus.DEGRADED)
    dialogue = ctx.load_artifact("dialogue.json", MergedDialogue)
    turn = dialogue.turns[0]
    assert turn.text_roman == "tum kaise ho"
    assert turn.text_roman_source == "rule"
    assert is_latin_text(turn.text_roman)
    assert "romanisation_llm_rejected" in report.metrics
    assert report.metrics["romanisation_llm_rejected"] == 1.0


def test_llm_roman_output_is_kept(monkeypatch, ctx):
    """WP3(b): a real Roman answer is kept with source=llm."""
    raw = RawTranscript(
        audio_path="clean.wav",
        duration_s=3.0,
        asr_model="large-v3",
        compute_type="int8",
        tracks=[
            SpeakerTranscript(
                speaker_id="SPK_01",
                audio_path="tracks/SPK_01.wav",
                segments=[_segment("SPK_01-0000", 0.0, 3.0, "تم کیسے ہو")],
            )
        ],
    )

    class RomanClient(FakeLLMClient):
        def chat_json(self, system: str, user: str, schema, **kwargs):
            if schema is RomanisedBlock:
                return RomanisedBlock(
                    turns=[RomanisedTurn(turn_id="T0001", text_roman="tum kaise ho bhai")]
                )
            return super().chat_json(system, user, schema, **kwargs)

    _stage_with_client(monkeypatch, ctx, raw, RomanClient)
    dialogue = ctx.load_artifact("dialogue.json", MergedDialogue)
    assert dialogue.turns[0].text_roman == "tum kaise ho bhai"
    assert dialogue.turns[0].text_roman_source == "llm"


def test_replayed_native_script_turns_from_baseline_job_end_up_latin(monkeypatch, ctx):
    """WP3(c): the baseline job's native-script turns replay to Latin text."""
    native_texts = [
        "اچھا، دانیال آپ سہی کہہ رہے ہیں کہ اہ سکرینز مختلف ہیں تو نا پرپوز تھوڑا سا وو جو ہے نا وو رانگ ہو جاتا ہے کیونکہ سکرین کا نام بھی فیلڈ الائیکشن ہے نا تو وہاں سے آپ اسائن اہ مینوئلی کر پائیں گے، آٹومیشن کے لیے آپ اسائن بول میں ویٹنگ ایریا میں بھیجنا ہی پڑے گا سٹوڈنٹ کو۔",
        "جی جی، اس طرح جیسے آپ کو یہ notification button دکھ رہا ہے نا، یہاں پر اسی طرح parents کے portal پر ان کو notification بھی دکھتا ہے۔",
        "تو यहां से स्टूडेंट क्लिक करेगा रिक्वेस्ट आउट पास पे तो हमने तीन ऑप्शंस दिए हैं जैसे हम डे आउट का करते हैं",
    ]
    turns = [
        DialogueTurn(
            turn_id=f"T{index:04d}",
            start=float(index * 3),
            end=float(index * 3 + 2),
            speaker_id="SPK_01",
            text_native=text,
        )
        for index, text in enumerate(native_texts, start=1)
    ]
    raw = RawTranscript(
        audio_path="clean.wav",
        duration_s=12.0,
        asr_model="audio_llm:Qwen3-Omni-30B-A3B-Instruct-Q4_K_M",
        compute_type="remote",
        tracks=[
            SpeakerTranscript(
                speaker_id="SPK_01",
                audio_path="tracks/SPK_01.wav",
                segments=[
                    _segment(f"SPK_01-llm{index:04d}", turn.start, turn.end, turn.text_native)
                    for index, turn in enumerate(turns)
                ],
            )
        ],
    )

    class EchoClient(FakeLLMClient):
        def chat_json(self, system: str, user: str, schema, **kwargs):
            if schema is RomanisedBlock:
                ids = re.findall(r"\[(T\d{4}) \|", user)
                return RomanisedBlock(
                    turns=[
                        RomanisedTurn(turn_id=turn_id, text_roman="تم کیسے ہو")
                        for turn_id in ids
                    ]
                )
            return super().chat_json(system, user, schema, **kwargs)

    _stage_with_client(monkeypatch, ctx, raw, EchoClient)
    dialogue = ctx.load_artifact("dialogue.json", MergedDialogue)
    assert all(is_latin_text(turn.text_roman or "") for turn in dialogue.turns)
    assert all(turn.text_roman_source == "rule" for turn in dialogue.turns)


def test_rule_romanisation_is_never_replaced_by_worse_llm_script(monkeypatch, ctx):
    """WP3(d): rule baseline stays for every rejected turn."""
    raw = RawTranscript(
        audio_path="clean.wav",
        duration_s=2.0,
        asr_model="large-v3",
        compute_type="int8",
        tracks=[
            SpeakerTranscript(
                speaker_id="SPK_01",
                audio_path="tracks/SPK_01.wav",
                segments=[_segment("SPK_01-0000", 0.0, 2.0, "تم کیسے ہو")],
            )
        ],
    )

    class ForeignClient(FakeLLMClient):
        def chat_json(self, system: str, user: str, schema, **kwargs):
            if schema is RomanisedBlock:
                return RomanisedBlock(
                    turns=[RomanisedTurn(turn_id="T0001", text_roman="你好")]
                )
            return super().chat_json(system, user, schema, **kwargs)

    _stage_with_client(monkeypatch, ctx, raw, ForeignClient)
    dialogue = ctx.load_artifact("dialogue.json", MergedDialogue)
    assert dialogue.turns[0].text_roman == "tum kaise ho"
    assert dialogue.turns[0].text_roman_source == "rule"


def test_audio_llm_transcript_gets_unverified_caution_below_half(monkeypatch, ctx):
    """WP4: audio_llm has no real confidence, so caution shows even at 0 flagged."""
    raw = RawTranscript(
        audio_path="clean.wav",
        duration_s=4.0,
        asr_model="audio_llm:Qwen3-Omni-30B-A3B-Instruct-Q4_K_M",
        compute_type="remote",
        tracks=[
            SpeakerTranscript(
                speaker_id="SPK_01",
                audio_path="tracks/SPK_01.wav",
                segments=[_segment("SPK_01-llm0000", 0.0, 4.0, "theek hai")],
            )
        ],
    )
    _stage_with_client(monkeypatch, ctx, raw, FakeLLMClient)
    mom = ctx.load_artifact("mom.json", MinutesOfMeeting)
    assert mom.executive_summary.startswith("Caution: the transcript was produced by an audio LLM")
    assert confidence_note(0, 4) == ""
    assert confidence_note(0, 4, unverified=True).startswith("Caution:")


def test_flagged_hostinger_turn_cannot_become_a_decision(monkeypatch, ctx):
    """WP4: decisions/actions citing flagged turns are dropped from mom.json."""
    from src.schemas.mom import ActionItem, Decision

    raw = RawTranscript(
        audio_path="clean.wav",
        duration_s=4.0,
        asr_model="audio_llm:Qwen3-Omni-30B-A3B-Instruct-Q4_K_M",
        compute_type="remote",
        tracks=[
            SpeakerTranscript(
                speaker_id="SPK_01",
                audio_path="tracks/SPK_01.wav",
                segments=[
                    TranscriptSegment(
                        segment_id="SPK_01-llm0000",
                        start=0.0,
                        end=2.0,
                        text="Hostinger is a cost effective solution for domain and VMA.",
                        low_confidence=True,
                        confidence_reason="glossary_echo",
                    )
                ],
            )
        ],
    )

    class HallucinatingClient(FakeLLMClient):
        def chat_json(self, system: str, user: str, schema, **kwargs):
            if schema is RomanisedBlock:
                return RomanisedBlock(
                    turns=[RomanisedTurn(turn_id="T0001", text_roman="Hostinger is a cost effective solution")]
                )
            if schema is MinutesOfMeeting:
                return MinutesOfMeeting(
                    title="Bad minutes",
                    executive_summary="Team chose Hostinger.",
                    decisions=[
                        Decision(decision="Use Hostinger for domain hosting", turn_ids=["T0001"]),
                        Decision(decision="Uncited decision", turn_ids=[]),
                    ],
                    action_items=[
                        ActionItem(task="Buy Hostinger", turn_ids=["T0001"]),
                        ActionItem(task="Valid task", turn_ids=["T0001"]),
                    ],
                )
            return super().chat_json(system, user, schema, **kwargs)

    report = _stage_with_client(monkeypatch, ctx, raw, HallucinatingClient)
    assert report.status in (StageStatus.SUCCEEDED, StageStatus.DEGRADED)
    mom = ctx.load_artifact("mom.json", MinutesOfMeeting)
    assert mom.decisions == []
    assert mom.action_items == []
    assert "hostinger" not in mom.model_dump_json().lower()
    assert report.metrics["minutes_decisions_dropped"] == 2.0
    assert report.metrics["minutes_actions_dropped"] == 2.0


def test_sanitize_minutes_keeps_cited_unflagged_items():
    from src.schemas.mom import Decision

    turns = [
        DialogueTurn(
            turn_id="T0001", start=0.0, end=1.0, speaker_id="SPK_01", text_native="ok"
        ),
        DialogueTurn(
            turn_id="T0002",
            start=1.0,
            end=2.0,
            speaker_id="SPK_01",
            text_native="bad",
            low_confidence=True,
        ),
    ]
    mom = MinutesOfMeeting(
        title="t",
        executive_summary="s",
        decisions=[
            Decision(decision="valid", turn_ids=["T0001"]),
            Decision(decision="flagged", turn_ids=["T0002"]),
            Decision(decision="missing", turn_ids=["T9999"]),
        ],
    )
    cleaned, metrics = sanitize_minutes(mom, turns)
    assert [decision.decision for decision in cleaned.decisions] == ["valid"]
    assert metrics == {"minutes_decisions_dropped": 2.0}


def test_extract_json_handles_fences_and_preamble():
    payload = 'Sure, here you go:\n```json\n{"title": "x"}\n```'
    assert extract_json(payload) == {"title": "x"}
    with pytest.raises(Exception):
        extract_json("no json here")
