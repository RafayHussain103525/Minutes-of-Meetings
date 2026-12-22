"""Tests for the unified Qwen3-Omni stack (Stage 6 audio_llm + Stage 7 OpenAI API)."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from config.settings import ASRSettings, LLMSettings, Settings
from src.llm.client import LLMClient, LLMUnavailableError
from src.llm.prompts import (
    AUDIO_LLM_TRANSCRIBE_SYSTEM,
    build_minutes_prompt,
    build_romanisation_prompt,
    build_transcribe_system,
    merge_glossary,
    parse_glossary,
)
from src.runtime.audio_llm import (
    AudioLLMError,
    AudioLLMTranscriber,
    assess_output,
    plan_pause_aware_clips,
    sanitise_output,
    transcribe_ranges,
)
from src.schemas.transcript import DialogueTurn
from src.stages.llm_postprocess import chunk_turns, estimate_tokens
from src.utils import audio as audio_utils

RATE = 16_000


def _speech_with_pauses(
    total_s: float, pauses: list[tuple[float, float]], *, silence_amp: float = 0.0
) -> np.ndarray:
    """Loud noise speech with quiet gaps at the given absolute pause windows."""
    rng = np.random.default_rng(7)
    signal = (rng.standard_normal(int(total_s * RATE)) * 0.25).astype(np.float32)
    for start, end in pauses:
        signal[int(start * RATE) : int(end * RATE)] *= silence_amp
    return signal


# --- pause-aware chunking ---------------------------------------------------


def test_65s_turn_splits_on_pauses_not_fixed_30s_boundaries():
    pauses = [(20.0, 20.6), (41.0, 41.9)]
    signal = _speech_with_pauses(65.0, pauses)
    clips = plan_pause_aware_clips(signal, RATE, [(0.0, 65.0)])

    assert len(clips) >= 3
    # Nothing is cut at fixed :30/:60 boundaries.
    for _start, end in clips[:-1]:
        assert end not in (30.0, 60.0)
    # Every clip stays strictly under the 30 s ceiling.
    assert all(end - start < 29.5 for start, end in clips)
    # The split near 20 s lands inside the first pause, not at 30 s.
    first_cut = clips[0][1]
    assert 20.0 <= first_cut <= 20.75
    # The split near 41 s lands inside the second pause.
    assert 41.0 <= clips[1][1] <= 42.05
    # Target lengths are respected (18-26 s target, 28 s soft ceiling).
    assert all(17.5 <= end - start <= 28.5 for start, end in clips[:-1])
    # Timeline is contiguous and the trailing audio is not dropped.
    assert clips[0][0] == 0.0
    assert clips[-1][1] == pytest.approx(65.0)
    for previous, current in zip(clips, clips[1:]):
        assert current[0] == pytest.approx(previous[1])


def test_continuous_speech_splits_at_lowest_energy_and_keeps_tail():
    signal = np.full(int(65.0 * RATE), 0.2, dtype=np.float32)
    # One quieter patch in the target window; no true silence.
    signal[int(22.0 * RATE) : int(22.2 * RATE)] = 0.001
    clips = plan_pause_aware_clips(signal, RATE, [(0.0, 65.0)])
    assert len(clips) >= 2
    assert all(end - start < 29.5 for start, end in clips)
    assert clips[-1][1] == pytest.approx(65.0)


def test_short_trailing_clip_is_not_dropped():
    signal = _speech_with_pauses(30.0, [(20.0, 20.4)])
    clips = plan_pause_aware_clips(signal, RATE, [(0.0, 30.0)])
    assert len(clips) == 2
    assert clips[-1][1] == pytest.approx(30.0)
    # remainder is ~10 s: short, but kept
    assert clips[-1][1] - clips[-1][0] == pytest.approx(30.0 - clips[0][1])


def test_ranges_at_or_below_soft_ceiling_are_kept_whole():
    signal = _speech_with_pauses(28.0, [])
    assert plan_pause_aware_clips(signal, RATE, [(1.0, 26.0)]) == [(1.0, 26.0)]
    assert plan_pause_aware_clips(signal, RATE, [(0.0, 28.0)]) == [(0.0, 28.0)]


def test_speech_intervals_gap_gets_edge_padding_into_silence():
    signal = _speech_with_pauses(60.0, [(20.0, 21.0)])
    clips = plan_pause_aware_clips(
        signal,
        RATE,
        [(0.0, 60.0)],
        speech_intervals=[(0.0, 20.0), (21.0, 60.0)],
        edge_pad_s=0.15,
    )
    # Split point is at/after the pause midpoint (20.5) and inside the pause.
    assert 20.5 <= clips[0][1] <= 21.0
    assert clips[-1][1] == pytest.approx(60.0)


def test_chunking_never_exceeds_hard_ceiling_even_on_long_turns():
    signal = _speech_with_pauses(180.0, [(30.0 + i * 40.0, 30.5 + i * 40.0) for i in range(4)])
    clips = plan_pause_aware_clips(signal, RATE, [(0.0, 180.0)])
    assert len(clips) >= 6
    assert all(end - start < 29.5 for start, end in clips)
    assert clips[0][0] == 0.0 and clips[-1][1] == pytest.approx(180.0)


def test_transcribe_ranges_uses_pause_aligned_clips(tmp_path: Path):
    signal = _speech_with_pauses(65.0, [(20.0, 20.6), (41.0, 41.9)])
    track = audio_utils.write_wav(tmp_path / "SPK_01.wav", signal, RATE)

    class FakeTranscriber:
        def __init__(self) -> None:
            self.calls: list[tuple[float, float]] = []
            self.stats = {"clips": 0.0, "audio_s": 0.0, "wall_s": 0.0}

        def transcribe(self, clip_path: Path) -> str:
            samples, _rate = audio_utils.read_wav(clip_path)
            self.calls.append((clip_path.name, samples.size / float(RATE)))
            return "theek hai"

    transcriber = FakeTranscriber()
    segments, sent = transcribe_ranges(
        track,
        [(0.0, 65.0)],
        transcriber,  # type: ignore[arg-type]
        segment_prefix="SPK_01-llm",
        work_dir=tmp_path / "clips",
    )
    assert sent == len(segments) == len(transcriber.calls)
    assert all(clip_len < 29.5 for _name, clip_len in transcriber.calls)
    assert segments[0].start == 0.0
    assert segments[-1].end == pytest.approx(65.0)


# --- Stage 6 payload and health --------------------------------------------


def test_chat_payload_has_system_prompt_and_input_audio():
    transcriber = AudioLLMTranscriber(
        "http://localhost:11435",
        "Qwen3-Omni-30B-A3B-Instruct-Q4_K_M",
        glossary=["Hostinger", "Virtual Scribe"],
        temperature=0.1,
    )
    encoded = base64.b64encode(b"RIFFfake-wav").decode()
    payload = transcriber.build_chat_payload(encoded)
    assert payload["model"] == "Qwen3-Omni-30B-A3B-Instruct-Q4_K_M"
    assert payload["temperature"] == 0.1
    assert payload["max_tokens"] == 512
    assert payload["stream"] is False
    assert "reasoning_effort" not in payload
    system = payload["messages"][0]["content"]
    assert "VERBATIM FIDELITY" in system
    assert "Hostinger, Virtual Scribe" in system
    content = payload["messages"][1]["content"]
    audio_block = next(block for block in content if block["type"] == "input_audio")
    assert audio_block["input_audio"] == {"data": encoded, "format": "wav"}


def test_default_transcriber_is_greedy_and_capped():
    transcriber = AudioLLMTranscriber("http://localhost:11435", "qwen3-omni")
    payload = transcriber.build_chat_payload("AAAA")
    assert payload["temperature"] == 0.0
    assert payload["max_tokens"] == 512
    assert ASRSettings().audio_llm_temperature == 0.0
    assert ASRSettings().audio_llm_max_tokens == 512


# --- WP2 output guards -------------------------------------------------------

KNOWN_BAD_SEGMENTS = [
    ("SPK_01-llm0002", 4.237, "Justin", True),
    (
        "SPK_03-llm0000",
        2.1,
        "Hostinger is a cost effective solution for domain and VMA.",
        False,
    ),
    (
        "SPK_04-llm0003",
        1.007,
        "Yes, I can help with that. Please provide the audio clip you'd like me to transcribe.",
        True,
    ),
    (
        "SPK_04-llm0008",
        0.747,
        "The audio clip contains only a single non-verbal sound: a human sigh or groan. "
        "There is no speech, music, or other discernible sound. Therefore, the verbatim "
        "transcription is:\n\nHmm.",
        True,
    ),
    (
        "SPK_04-llm0009",
        0.755,
        "Hostinger is a cost effective solution for domain and VMA.",
        True,
    ),
    (
        "SPK_06-llm0000",
        6.722,
        " ".join(["I'm sorry,"] * 130),
        False,
    ),
    (
        "SPK_06-llm0011",
        0.739,
        "okay so I think we have a good understanding of what we need to do next so I think "
        "we should go ahead and start working on the domain name and the hosting so I think "
        "we should go ahead and get a domain name and hosting from Hostinger because it's "
        "cost effective and it's reliable and it's easy to use and it's a good platform for "
        "us to build our website on so I think we should go ahead and get a domain name and "
        "hosting from Hostinger so I think we should go ahead and get a domain name and "
        "hosting from Hostinger so I think we should go ahead and get a domain name and "
        "hosting from Hostinger",
        True,
    ),
    (
        "SPK_08-llm0009",
        2.679,
        "mujhe lagta hai ke humne ek virtual scribe ke taur pe ek stream diya hai.",
        False,
    ),
]


def test_payload_has_anti_repeat_sampling_and_scaled_max_tokens():
    transcriber = AudioLLMTranscriber("http://localhost:11435", "qwen3-omni")
    payload = transcriber.build_chat_payload("AAAA", duration_s=0.7)
    assert payload["frequency_penalty"] == 0.3
    assert payload["presence_penalty"] == 0.2
    assert payload["repeat_penalty"] == 1.15
    assert payload["repeat_last_n"] == 128
    assert payload["top_p"] == 0.9
    assert payload["max_tokens"] == 20
    assert transcriber.build_chat_payload("AAAA", duration_s=10.0)["max_tokens"] == 76
    assert transcriber.build_chat_payload("AAAA", duration_s=600.0)["max_tokens"] == 512


def test_known_bad_segments_are_flagged_or_gated():
    for segment_id, duration, text, _would_gate in KNOWN_BAD_SEGMENTS:
        reasons = assess_output(text, duration)
        assert reasons or duration < ASRSettings().audio_llm_min_clip_s, segment_id
        if duration < ASRSettings().audio_llm_min_clip_s:
            continue
        cleaned, reason = sanitise_output(text, duration)
        assert cleaned
        assert reason, segment_id


def test_clean_control_is_not_flagged():
    text = "theek hai sab log hazir hain aur meeting start karte hain"
    assert assess_output(text, 4.0) == []
    cleaned, reason = sanitise_output(text, 4.0)
    assert cleaned == text
    assert reason is None


def test_native_script_output_is_romanised_by_sanitiser():
    cleaned, reason = sanitise_output("تم کیسے ہو", 2.0)
    assert cleaned == "tum kaise ho"
    assert reason is None


def _fake_audio_transcriber(answer: str, seen: list[dict]):
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(
            200, json={"choices": [{"message": {"content": answer}}]}
        )

    client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="http://localhost:11435"
    )
    return AudioLLMTranscriber(
        "http://localhost:11435", "qwen3-omni", http_client=client
    )


def test_fake_server_meta_text_is_flagged_not_deleted(tmp_path: Path):
    signal = _speech_with_pauses(2.0, [])
    track = audio_utils.write_wav(tmp_path / "SPK_01.wav", signal, RATE)
    seen: list[dict] = []
    transcriber = _fake_audio_transcriber(
        "Yes, I can help with that. Please provide the audio clip you'd like me to transcribe.",
        seen,
    )
    segments, sent = transcribe_ranges(
        track,
        [(0.0, 2.0)],
        transcriber,
        segment_prefix="SPK_01-llm",
        work_dir=tmp_path / "clips",
    )
    assert sent == len(seen) == 1
    assert len(segments) == 1
    assert segments[0].low_confidence is True
    assert "meta_text" in (segments[0].confidence_reason or "")
    assert "Please provide the audio" in segments[0].text
    assert seen[0]["max_tokens"] == 28


def test_fake_server_clean_control_is_not_flagged(tmp_path: Path):
    signal = _speech_with_pauses(2.0, [])
    track = audio_utils.write_wav(tmp_path / "SPK_01.wav", signal, RATE)
    seen: list[dict] = []
    transcriber = _fake_audio_transcriber(
        "theek hai sab log hazir hain aur meeting start karte hain", seen
    )
    segments, sent = transcribe_ranges(
        track,
        [(0.0, 2.0)],
        transcriber,
        segment_prefix="SPK_01-llm",
        work_dir=tmp_path / "clips",
    )
    assert sent == 1
    assert segments[0].low_confidence is False
    assert segments[0].confidence_reason is None


def test_short_sliver_is_gated_before_send(tmp_path: Path):
    signal = _speech_with_pauses(0.7, [])
    track = audio_utils.write_wav(tmp_path / "SPK_01.wav", signal, RATE)
    seen: list[dict] = []
    transcriber = _fake_audio_transcriber("never called", seen)
    segments, sent = transcribe_ranges(
        track,
        [(0.0, 0.7)],
        transcriber,
        segment_prefix="SPK_01-llm",
        work_dir=tmp_path / "clips",
    )
    assert seen == []
    assert sent == 0
    assert segments == []
    assert transcriber.stats["clips_gated"] == 1.0
    assert transcriber.stats["gated_too_short"] == 1.0


def test_silent_clip_is_gated_before_send(tmp_path: Path):
    silence = _speech_with_pauses(3.0, [(0.0, 3.0)], silence_amp=0.0)
    track = audio_utils.write_wav(tmp_path / "SPK_01.wav", silence, RATE)
    seen: list[dict] = []
    transcriber = _fake_audio_transcriber("never called", seen)
    segments, sent = transcribe_ranges(
        track,
        [(0.0, 3.0)],
        transcriber,
        segment_prefix="SPK_01-llm",
        work_dir=tmp_path / "clips",
    )
    assert seen == []
    assert sent == 0
    assert segments == []
    assert transcriber.stats["gated_energy"] == 1.0


def test_system_prompt_template_matches_master_prompt():
    assert "OUTPUT ONLY THE TRANSCRIPT TEXT" in AUDIO_LLM_TRANSCRIBE_SYSTEM
    no_glossary = build_transcribe_system([])
    assert "{glossary_block}" not in no_glossary
    assert "Expected domain terms" not in no_glossary
    with_glossary = build_transcribe_system(["Hostinger"])
    assert "Expected domain terms" in with_glossary
    assert "Hostinger" in with_glossary


@pytest.mark.parametrize(
    "term", ["Hostinger", "VMA", "Virtual Scribe", "cost effective", "domain"]
)
def test_default_prompts_contain_no_brand_or_example_terms(term: str):
    """WP1: the default prompts must not prime the model with demo terms."""
    from src.llm.prompts import MINUTES_SYSTEM, ROMANISATION_SYSTEM

    for prompt in (AUDIO_LLM_TRANSCRIBE_SYSTEM, ROMANISATION_SYSTEM, MINUTES_SYSTEM):
        assert term.lower() not in prompt.lower()


def test_domain_glossary_is_injected_only_when_configured():
    with_glossary = build_transcribe_system(["Hostinger", "VMA"])
    assert "Hostinger, VMA" in with_glossary
    assert "use only if actually spoken" in with_glossary
    romanisation = build_romanisation_prompt(_turns(2), ["Hostinger"])
    assert "Hostinger" in romanisation
    minutes = build_minutes_prompt("text", glossary=["Hostinger"])
    assert "Hostinger" in minutes


def test_health_check_reports_unreachable_and_not_ready():
    def transport(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client = httpx.Client(transport=httpx.MockTransport(transport))
    transcriber = AudioLLMTranscriber(
        "http://localhost:11435", "qwen3-omni", http_client=client
    )
    with pytest.raises(AudioLLMError) as excinfo:
        transcriber.health_check()
    assert "unreachable" in str(excinfo.value)

    def loading(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"status": "loading model"})

    transcriber2 = AudioLLMTranscriber(
        "http://localhost:11435",
        "qwen3-omni",
        http_client=httpx.Client(transport=httpx.MockTransport(loading)),
    )
    with pytest.raises(AudioLLMError) as excinfo2:
        transcriber2.health_check()
    assert "not ready" in str(excinfo2.value)

    def healthy(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/health"
        return httpx.Response(200, json={"status": "ok"})

    transcriber3 = AudioLLMTranscriber(
        "http://localhost:11435/v1",
        "qwen3-omni",
        http_client=httpx.Client(transport=httpx.MockTransport(healthy)),
    )
    assert transcriber3.health_check() == {"status": "ok"}


# --- Stage 7 OpenAI-compatible client --------------------------------------


def _openai_client(handler) -> LLMClient:
    settings = LLMSettings(
        backend="openai_compat",
        provider="openai_compatible",
        base_url="http://localhost:11435/v1",
        model="Qwen3-Omni-30B-A3B-Instruct-Q4_K_M",
        num_ctx=65536,
        timeout_seconds=1800,
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return LLMClient(settings, http_client=client)


def test_openai_compatible_payload_and_endpoint():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = {
            "choices": [{"message": {"content": '{"title": "t", "executive_summary": "s"}'}}],
            "usage": {"completion_tokens": 12},
        }
        return httpx.Response(200, json=body)

    client = _openai_client(handler)
    from src.schemas.mom import MinutesOfMeeting

    mom = client.chat_json("system", "user", MinutesOfMeeting)
    assert mom.title == "t"
    request = seen[0]
    assert request.url.path == "/v1/chat/completions"
    payload = json.loads(request.content)
    assert payload["model"] == "Qwen3-Omni-30B-A3B-Instruct-Q4_K_M"
    assert payload["messages"][1]["content"] == "user"
    assert payload["response_format"]["type"] == "json_schema"
    assert "strict" not in payload["response_format"]["json_schema"]
    assert payload["max_tokens"] == LLMSettings().max_tokens


def test_openai_compatible_streams_sse_completion():
    from src.schemas.mom import MinutesOfMeeting

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["stream"] is True
        chunks = [
            {"choices": [{"delta": {"content": '{"title": "t", '}}]},
            {
                "choices": [{"delta": {"content": '"executive_summary": "s"}'}}],
                "timings": {"predicted_n": 20, "predicted_ms": 4_000},
            },
        ]
        body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
        body += "data: [DONE]\n\n"
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=body.encode("utf-8"),
        )

    client = _openai_client(handler)
    mom = client.chat_json("system", "user", MinutesOfMeeting)
    assert mom.title == "t"
    assert mom.executive_summary == "s"
    assert client.stats["tokens"] == 20.0
    assert client.stats["generation_s"] == 4.0


def test_openai_compatible_probe_reads_models_list():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        # llama-server reports the full GGUF path (Windows backslashes too).
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {
                        "id": "D:\\models\\qwen3-omni\\Qwen3-Omni-30B-A3B-Instruct-Q4_K_M.gguf",
                        "object": "model",
                    }
                ],
            },
        )

    client = _openai_client(handler)
    info = client.probe()
    assert info["status"] == "ok"
    assert info["requested"] == "Qwen3-Omni-30B-A3B-Instruct-Q4_K_M"


def test_openai_compatible_transport_error_is_unavailable():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client = _openai_client(handler)
    from src.schemas.mom import MinutesOfMeeting

    client.settings.max_retries = 1
    with pytest.raises(Exception) as excinfo:
        client.chat_json("system", "user", MinutesOfMeeting)
    assert "cannot reach local LLM" in str(excinfo.value) or isinstance(
        excinfo.value, LLMUnavailableError
    )


# --- Stage 7 batching, glossary, single pass --------------------------------


def _turns(count: int) -> list[DialogueTurn]:
    return [
        DialogueTurn(
            turn_id=f"T{index:04d}",
            start=float(index * 2),
            end=float(index * 2 + 1),
            speaker_id="SPK_01",
            text_native="theek hai",
        )
        for index in range(1, count + 1)
    ]


def test_romanisation_batches_by_turn_count():
    chunks = chunk_turns(_turns(75), max_chars=12_000, max_turns=30)
    assert [len(chunk) for chunk in chunks] == [30, 30, 15]
    flattened = [turn.turn_id for chunk in chunks for turn in chunk]
    assert flattened == [turn.turn_id for turn in _turns(75)]


def test_glossary_parsing_and_prompt_injection():
    assert parse_glossary("Hostinger, Virtual Scribe, hostinger,, AI") == [
        "Hostinger",
        "Virtual Scribe",
        "AI",
    ]
    glossary = merge_glossary(["costing"], "Hostinger, costing, domain")
    assert glossary == ["costing", "Hostinger", "domain"]
    romanisation = build_romanisation_prompt(_turns(2), glossary)
    assert "Hostinger" in romanisation
    minutes = build_minutes_prompt("00:00:00 SPK_01: theek", "duration=5s", "English", glossary)
    assert "Hostinger" in minutes


def test_minutes_single_pass_threshold_setting_exists():
    settings = LLMSettings()
    assert settings.minutes_single_pass_max_tokens == 0
    assert LLMSettings(minutes_single_pass_max_tokens=52000).minutes_single_pass_max_tokens == 52000
    assert LLMSettings(backend="openai_compat").backend == "openai_compat"
    assert ASRSettings().domain_glossary == ""
    assert estimate_tokens("abcd" * 100) == 100


def test_no_default_meeting_length_or_upload_cap():
    settings = Settings()
    assert settings.audio.max_input_duration_s == 0.0
    assert settings.api.max_upload_mb == 0
    assert settings.celery.visibility_timeout_s >= 7 * 24 * 3600
    assert settings.llm.romanisation_max_chars > 0
    assert settings.llm.romanisation_turns_per_batch > 0


# --- dashboard banner -------------------------------------------------------


def test_audio_llm_settings_expose_guards():
    settings = ASRSettings()
    assert settings.audio_llm_min_clip_s == 1.5
    assert settings.audio_llm_min_voiced_fraction == 0.15
    assert settings.audio_llm_min_median_dbfs == -45.0
    assert settings.audio_llm_repeat_penalty == 1.15


def test_dashboard_banner_is_injected_only_when_configured(tmp_path: Path):
    from fastapi.testclient import TestClient

    from src.api.main import create_app

    def make(banner: str) -> TestClient:
        settings = Settings(
            data_dir=tmp_path / "data",
            model_cache_dir=tmp_path / "models",
            device="cpu",
            log_json=False,
            ui_banner=banner,
        )
        return TestClient(create_app(settings))

    with make("TEST STACK — Qwen3-Omni-30B-A3B") as client:
        response = client.get("/")
        assert response.status_code == 200
        assert "[TEST] TEST STACK — Qwen3-Omni-30B-A3B" in response.text
        assert "test-banner" in response.text

    with make("") as client:
        response = client.get("/")
        assert response.status_code == 200
        assert "[TEST]" not in response.text
