"""Environment driven configuration for every pipeline stage.

Environment variables use the ``AI_`` prefix, with ``__`` for nesting::

    AI_ASR__MODEL_SIZE=large-v3
    AI_LLM__BASE_URL=http://vllm:8000/v1
    AI_DIARIZATION__HF_TOKEN=...      # only for the one-off weight download

The stack is meant to run air-gapped: point ``AI_MODEL_CACHE_DIR`` at a
pre-populated cache and export ``HF_HUB_OFFLINE=1`` / ``TRANSFORMERS_OFFLINE=1``
on the GPU host. Nothing in this module reaches the network.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class _Section(BaseModel):
    """Nested settings block: unknown keys are errors (typo protection)."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class AudioSettings(_Section):
    """Stage 1 – standardisation targets.

    Ingest now writes 48 kHz mono (``denoise_sample_rate``) because
    MossFormer2_SE_48K needs full-band input; Stage 2 resamples its output back
    to ``target_sample_rate`` for every later model.
    """

    target_sample_rate: int = 16_000
    denoise_sample_rate: int = 48_000
    target_channels: int = 1
    # Gentle leveling before EBU R128: far-field speakers across a meeting table
    # are 10-15 dB quieter than the laptop that joins the Meet call. dynaudnorm
    # lifts them before loudnorm sets one programme level for the whole file.
    leveling_filter: str = "dynaudnorm=f=150:g=15:p=0.9:m=10"
    loudness_target_lufs: float = -16.0
    loudness_true_peak_db: float = -1.5
    loudness_range_lu: float = 11.0
    ffmpeg_binary: str = "ffmpeg"
    ffprobe_binary: str = "ffprobe"
    # 0 = no input duration limit (meetings of any length are accepted).
    max_input_duration_s: float = 0.0
    allowed_suffixes: tuple[str, ...] = (
        ".wav",
        ".mp3",
        ".m4a",
        ".mp4",
        ".mkv",
        ".webm",
        ".flac",
        ".ogg",
    )


class DenoiseSettings(_Section):
    """Stage 2 – MossFormer2_SE_48K on ONNX Runtime (Demucs is opt-in only)."""

    enabled: bool = True
    # "mossformer2_onnx" is the meeting path. "demucs" exists only for the
    # music-bed case and must be asked for explicitly.
    backend: Literal["mossformer2_onnx", "demucs"] = "mossformer2_onnx"
    enable_demucs: bool = False
    # None resolves to <models_root>/onnx/mossformer2_se_48k.int8.onnx
    mossformer_onnx_path: Path | None = None
    mossformer_sample_rate: int = 48_000
    mossformer_window_s: float = 4.0
    mossformer_overlap_s: float = 0.25
    mossformer_win_len: int = 1920
    mossformer_win_inc: int = 384
    mossformer_fft_len: int = 1920
    mossformer_num_mels: int = 60
    demucs_model: str = "htdemucs"
    # None = run on AI_DEVICE. CPU hosts set this to "cpu" explicitly.
    demucs_device: str | None = None
    demucs_shifts: int = 1
    demucs_overlap: float = 0.25
    # None keeps the model's own chunk length (htdemucs is trained on 7.8 s).
    # Forcing another value breaks htdemucs' internal reshape.
    demucs_segment_s: float | None = None
    vocal_stem: str = "vocals"
    # If Demucs returns a near-silent "vocals" stem, the mix was probably pure
    # speech: keep the original instead of destroying the meeting audio.
    demucs_min_vocals_energy_ratio: float = 0.05
    # Above this the vocals stem kept almost the whole mix, which means Demucs
    # found no music bed to strip: it removes music, not speech coming out of a
    # background video. Reporting it as a success hid that failure (a 0.91 ratio
    # was recorded as a clean pass).
    demucs_ineffective_ratio: float = 0.8
    deepfilter_enabled: bool = True
    deepfilter_model_dir: Path | None = None


class DiarizationSettings(_Section):
    """Stage 3 – VAD + pyannote 3.1 + ECAPA voiceprints."""

    # "pyannote_community1"  local pyannote/speaker-diarization-community-1
    #                        (pyannote.audio 4.x, loaded from disk, offline)
    # "pyannote"             legacy 3.1 pipeline id (downloads from the hub)
    # "vad_ecapa"            offline clustering fallback, no overlap support
    backend: Literal["pyannote_community1", "pyannote", "vad_ecapa"] = (
        "pyannote_community1"
    )
    pyannote_pipeline: str = "pyannote/speaker-diarization-3.1"
    # None resolves to <models_root>/diarize/pyannote-community-1
    community_model_dir: Path | None = None
    # pyannote 4.x segmentation on CPU: 12 threads, batch 32.
    torch_threads: int = 12
    segmentation_batch_size: int = 32
    # Voiceprints: WeSpeaker ResNet34-LM on ONNX Runtime replaces ECAPA-TDNN.
    embedding_backend: Literal["wespeaker_onnx", "ecapa"] = "wespeaker_onnx"
    wespeaker_onnx_path: Path | None = None
    wespeaker_model_id: str = "pyannote/wespeaker-voxceleb-resnet34-LM"
    # Only needed the first time weights are fetched; offline hosts use a cache.
    hf_token: SecretStr | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None
    min_turn_duration_s: float = 0.4
    merge_gap_s: float = 0.35
    min_overlap_duration_s: float = 0.25
    overlap_gap_tolerance_s: float = 0.05
    vad_threshold: float = 0.5
    vad_min_silence_ms: int = 300
    vad_min_speech_ms: int = 200
    # ECAPA-TDNN (speechbrain) is the voiceprint encoder; it is small, robust
    # to office noise and runs comfortably on the same GPU as the rest.
    embedding_model: str = "speechbrain/spkrec-ecapa-voxceleb"
    reference_min_segment_s: float = 0.6
    reference_max_segments: int = 12
    reference_max_total_s: float = 45.0
    # --- vad_ecapa fallback ---
    fallback_window_s: float = 1.6
    fallback_hop_s: float = 0.8
    fallback_min_window_s: float = 0.8
    # Cosine *distance* cut for average-linkage clustering. 0.35 (~0.65 cosine)
    # split one voice into several clusters because background-video voices and
    # noise land between the real centroids: 6 speakers were found where 4
    # people speak. 0.50 (~0.50 cosine) is the middle of the usable band: ECAPA
    # separates different voices at roughly 0.25-0.35 cosine similarity, so it
    # still splits real speakers while stopping the noise-driven over-split.
    fallback_cluster_threshold: float = 0.50
    fallback_max_speakers: int = 20
    # Any cluster with less total speech than this is background noise, not a
    # participant: it is absorbed into the nearest cluster by centroid cosine.
    fallback_merge_min_speech_s: float = 3.5
    # Pyannote path merge guard (WP5): tiny or incoherent clusters are absorbed
    # into the nearest voice and reported in ``suppressed_speakers``. A
    # low-cohesion cluster is only merged when the nearest voice is at least
    # ``pyannote_merge_min_similarity`` similar; otherwise it is kept and warned.
    pyannote_merge_enabled: bool = True
    pyannote_merge_min_speech_s: float = 3.5
    pyannote_merge_min_cohesion: float = 0.55
    pyannote_merge_min_similarity: float = 0.30

    @model_validator(mode="after")
    def _check_speaker_bounds(self) -> DiarizationSettings:
        if (
            self.min_speakers is not None
            and self.max_speakers is not None
            and self.min_speakers > self.max_speakers
        ):
            raise ValueError("min_speakers must be <= max_speakers")
        return self


class SeparationSettings(_Section):
    """Stage 4 – neural separation, restricted to overlap windows."""

    enabled: bool = True
    # TIGER-speech (<1M params) separates only the overlap crops.
    backend: Literal["tiger", "mossformer2", "sepformer"] = "tiger"
    # None resolves to <models_root>/onnx/tiger_speech.onnx
    tiger_onnx_path: Path | None = None
    tiger_sample_rate: int = 16_000
    # TIGER config.json: win=640, stride=160 (40 ms / 10 ms at 16 kHz).
    tiger_win: int = 640
    tiger_hop: int = 160
    # The ONNX graph has a constant time axis (adaptive pooling), so the stage
    # feeds 4 s blocks and crossfades their frequency-domain estimates.
    tiger_frames: int = 400
    tiger_overlap: int = 20
    # If the preferred backend is not installed, silently (well: loudly, with a
    # warning) use the other one instead of failing the whole meeting.
    allow_backend_fallback: bool = True
    mossformer_model: str = "MossFormer2_SS_16K"
    sepformer_model: str = "speechbrain/sepformer-wsj02mix"
    sepformer_sample_rate: int = 8_000
    min_window_s: float = 0.4
    max_window_s: float = 12.0
    # Audio kept around an overlap window so the separator sees attack/decay.
    context_pad_s: float = 0.15
    # Cosine similarity below which a separated stream is not trusted to be a
    # known speaker.
    min_match_similarity: float = 0.55
    max_streams: int = 3
    merge_same_speaker_gap_s: float = 0.4
    min_clip_s: float = 0.25


class ASRSettings(_Section):
    """Stage 6 – faster-whisper, native script output."""

    model_size: str = "large-v3"
    # "whisper"    faster-whisper / ONNX Whisper, word times and confidence
    # "audio_llm"  a local audio model through /v1/audio/transcriptions
    provider: Literal["whisper", "audio_llm"] = "whisper"
    # "ct2"  faster-whisper (CTranslate2 INT8) — the measured CPU path
    # "onnx" optimum.onnxruntime, experimental, no word timestamps/logprobs
    runtime: Literal["ct2", "onnx"] = "ct2"
    # --- audio_llm provider --------------------------------------------
    # Ollama answers this route for models that carry the audio capability
    # (lfm3-audio:2b, gemma4:e2b/e4b). Base URL is the Stage 7 host URL: the
    # container reaches the host Ollama, not its own loopback.
    audio_llm_base_url: str = "http://host.docker.internal:11434"
    audio_llm_model: str = "lfm3-audio:2b"
    # Language hint sent with every clip; None lets the model decide. Urdu is
    # the product language, so "ur" is the honest default.
    audio_llm_language: str | None = "ur"
    # "chat"            /v1/chat/completions with the clip as input_audio and a
    #                   written prompt; measured readable Roman Urdu
    # "transcriptions"   /v1/audio/transcriptions; native script back
    audio_llm_mode: Literal["chat", "transcriptions"] = "chat"
    # Empty means the built-in prompt (Roman Urdu, no translation).
    audio_llm_prompt: str = ""
    audio_llm_timeout_s: float = 600.0
    # One request per window: a 157 s speaker track in one call is one long
    # decode and the model starts summarizing instead of transcribing.
    audio_llm_max_clip_s: float = 30.0
    # Deterministic verbatim transcription (greedy decoding).
    audio_llm_temperature: float = 0.0
    # Hard cap on one clip's answer: a looping decode must never run forever.
    # The payload scales it down per clip (~dur*6+16) so a short sliver cannot
    # emit hundreds of tokens.
    audio_llm_max_tokens: int = 512
    audio_llm_tokens_per_second: float = 6.0
    audio_llm_max_tokens_floor: int = 16
    # Anti-repeat sampling (WP2). Greedy temp 0 with no penalty looped.
    audio_llm_frequency_penalty: float = 0.3
    audio_llm_presence_penalty: float = 0.2
    audio_llm_repeat_penalty: float = 1.15
    audio_llm_repeat_last_n: int = 128
    audio_llm_top_p: float = 0.9
    # Clip gate before sending (WP2): effective minimum duration, voiced-frame
    # share and median level in dBFS. Gated clips are counted, never hidden.
    audio_llm_min_clip_s: float = 1.5
    audio_llm_min_voiced_fraction: float = 0.15
    audio_llm_min_median_dbfs: float = -45.0
    # Gemma 4 thinks by default; empty omits the field (Qwen3-Omni has no
    # reasoning mode and does not need it).
    audio_llm_reasoning_effort: str = ""
    # Comma-separated domain terms injected into Stage 6 and Stage 7 prompts.
    domain_glossary: str = ""
    # Pause-aware chunking (Silero VAD gaps or RMS energy minimum). The hard
    # ceiling stays under 30 s: llama.cpp clips the incomplete tail past 30 s.
    audio_llm_chunk_target_min_s: float = 18.0
    audio_llm_chunk_target_max_s: float = 26.0
    audio_llm_chunk_soft_max_s: float = 28.0
    audio_llm_chunk_hard_max_s: float = 29.5
    audio_llm_chunk_edge_pad_s: float = 0.15
    # Diarized turns on a meeting table are often under a second long, and a
    # 0.7 s clip carries no context: the measured 2B model answered a 0.7 s
    # Urdu turn with one invented word. Bridging pauses up to this gap gives
    # the model real sentences, which is what Whisper's own VAD windows do.
    audio_llm_merge_gap_s: float = 6.0
    # None resolves to <models_root>/asr/whisper-large-v3-urdu
    model_dir: Path | None = None
    # English rescue model for flagged segments; None = the stock large-v3 dir.
    rescue_model_dir: Path | None = None
    rescue_enabled: bool = True
    # Per-block language detection is constrained to the product's scope:
    # Urdu, English and Hinglish. Hinglish is Hindi/Punjabi speech with English
    # words, so Whisper's "hi" belongs here - Devanagari is an allowed script
    # and src/utils/romanise.py romanises it. "pa" does not: Gurmukhi is outside
    # the product scope. The measured clip is mostly Punjabi/Hindi, and with
    # only ("ur", "en") allowed the detector had to answer Urdu.
    language_candidates: tuple[str, ...] = ("ur", "hi", "en")
    device: str = "cuda"
    compute_type: str = "float16"
    beam_size: int = 5
    # faster-whisper's default is the ladder [0.0, 0.2, ... 1.0]: when a decode
    # fails the compression-ratio check it retries at every higher temperature,
    # each with a full beam search. On hallucination-prone audio that turned a
    # 9 s clip into 10+ minutes of decode. 0.0 = one attempt, no ladder.
    temperature: float = 0.0
    # Over the background video this clip put Whisper into a literal repetition
    # loop (one phrase, a 45 s "segment", repeated hundreds of tokens). Every
    # extra token is 5 beam steps, so a loop cost minutes of CPU and produced no
    # usable text. Blocking repeated 3-grams cuts the loop at its source.
    no_repeat_ngram_size: int = 3
    repetition_penalty: float = 1.05
    # Product scope is Urdu, English and Hinglish only. "ur" is the measured
    # default on the test clip: it keeps English loanwords in Latin and writes
    # the rest in Urdu script, which Stage 7 romanises. "pa" was the old pin and
    # it left the scope completely (pseudo-Gurmukhi with Bengali and Tamil
    # characters). None = let Whisper detect.
    language: str | None = None
    task: Literal["transcribe", "translate"] = "transcribe"
    vad_filter: bool = True
    word_timestamps: bool = True
    condition_on_previous_text: bool = False
    multilingual: bool = True
    num_workers: int = 1
    cpu_threads: int = 12
    download_root: Path | None = None
    local_files_only: bool = True
    # Anything below this average log-probability is flagged, never "fixed".
    # -1.0 was the decoder's *drop* threshold reused as a flag threshold, and
    # it never fired on this clip: the measured means ran -0.50 to -0.76 while
    # the text was visibly wrong (pseudo-Gurmukhi over the music bed). 0 of 23
    # segments were flagged. -0.60 is the level where this model's real speech
    # (typically -0.25 to -0.50) and its garbage (all of the above) separate.
    low_confidence_logprob: float = -0.60
    # no_speech_prob says "this window is probably not speech". It is a separate
    # threshold from no_speech_threshold below, which is passed to the decoder
    # (None here, so Whisper keeps the windows) and therefore could not flag
    # anything. Over a loud music bed every bad segment sat at 0.41-0.95.
    low_confidence_no_speech_prob: float | None = 0.60
    # Word-level evidence: a decode that shatters into unlikely tokens can keep
    # a healthy segment log-probability. Flag when the mean word probability is
    # below this, or when at least low_confidence_word_share of the words fall
    # below low_confidence_word_prob. 0.0 disables that half of the check.
    low_confidence_mean_word_prob: float = 0.50
    low_confidence_word_prob: float = 0.50
    low_confidence_word_share: float = 0.50
    # None = keep every window. At 0.6 the loud music bed pushed no_speech_prob
    # over the threshold and Whisper silently discarded the first 100 s of a
    # 158 s file, wiping real conversation.
    no_speech_threshold: float | None = None
    # Segments below this are dropped by Whisper itself. Keeping them (None)
    # made the decoder invent vocabulary over background music.
    log_prob_threshold: float | None = -1.0
    # A decode that compresses better than this is a loop, not speech.
    compression_ratio_threshold: float | None = 2.4
    hotwords_file: Path = PROJECT_ROOT / "config" / "domain_hotwords.txt"
    initial_prompt_max_chars: int = 800
    # Speaker tracks are silence-padded canvases: on this clip a track is ~91%
    # silence. Decoding the whole canvas wastes CPU and lets Whisper invent
    # speech over the padding, so only the speaker's own turns are decoded.
    use_turn_ranges: bool = True
    range_pad_s: float = 0.15
    min_range_s: float = 0.2
    # Whisper encodes a fresh 30 s window for every decode start, so two turns
    # 1.5 s apart cost two windows instead of one. Bridging short pauses packs
    # them back into one window. Kept small on purpose: with clip_timestamps
    # faster-whisper skips its own VAD, so a wide gap would decode raw silence
    # and invite the hallucinations this clip already suffers from.
    range_merge_gap_s: float = 2.0


class LLMSettings(_Section):
    """Stage 7 – Qwen3-32B, on the host (Ollama) or in-process (ORT GenAI)."""

    # "ollama"     host Ollama, qwen3:32b Q4_K_M GGUF, 12 threads
    # "ort_genai"  onnxruntime-genai INT4 CPU folder (no server, no GGUF)
    backend: Literal["ollama", "ort_genai", "openai_compatible", "openai_compat"] = "ollama"
    provider: Literal["vllm", "ollama", "openai_compatible"] = "vllm"
    # vLLM: http://127.0.0.1:8000/v1 ; Ollama: http://127.0.0.1:11434
    base_url: str = "http://127.0.0.1:8000/v1"
    model: str = "Qwen/Qwen2.5-32B-Instruct-AWQ"
    api_key: SecretStr | None = None
    temperature: float = 0.1
    top_p: float = 0.9
    max_tokens: int = 2048
    # Qwen3 thinks by default. Pass 1 (strict JSON romanisation) must not.
    think: bool = False
    minutes_think: bool = False
    num_thread: int = 12
    num_ctx: int = 8_192
    # Measured on this host (2026-12-14, qwen2.5-coder:14b, 12 CPU threads and a
    # concurrent ASR job): 105 generated tokens in 64.9 s = 1.62 tok/s. At that
    # rate max_tokens=4096 needs 2528 s, which no job would wait for. The cap is
    # 2048 and the budget is 1800 s (2048 / 1.62 = 1264 s), so a generation that
    # fits the cap can always finish inside the timeout.
    timeout_seconds: float = 1800.0
    # Retained for older env files; EXPERIMENTAL_REQUEST_TIMEOUT reads this.
    request_timeout_s: float = 1800.0
    genai_model_dir: Path | None = None
    max_retries: int = 3
    retry_backoff_s: float = 2.0
    # Characters of dialogue per LLM chunk (romanisation pass). Measured on job
    # 2695…: 857 chars of dialogue needed 843 output tokens over two calls
    # (~0.8 token per input char, mostly JSON structure). 6000 chars could ask
    # for ~4800 tokens, past the 2048 cap and far past the timeout. 2000 chars
    # asks for ~1600 tokens: inside the cap, and 1600 / 1.68 tok/s = 952 s,
    # inside the 1800 s budget.
    max_chars_per_chunk: int = 2_000
    # Turns per Stage 7 pass-1 call (0 = only the character budget applies).
    # A 2-hour meeting is ~1,000 turns: ~30 turns per call keeps every JSON
    # answer short enough not to truncate.
    romanisation_turns_per_batch: int = 30
    # Characters of dialogue per pass-1 romanisation call. Separate from
    # max_chars_per_chunk (used for minutes digests) because pass 1 echoes the
    # full text back in JSON: a 6-hour meeting would otherwise ask for an
    # answer larger than max_tokens and truncate. 0 falls back to
    # max_chars_per_chunk.
    romanisation_max_chars: int = 5_000
    # Single-pass minutes while the estimated prompt fits this many tokens
    # (0 = old behaviour: single pass up to max_chars_per_chunk * 3 chars).
    # With a 65K context (Qwen3-Omni) a 1-2 hour transcript (~20K-35K tokens)
    # is written in one pass; longer input falls back to map-reduce.
    minutes_single_pass_max_tokens: int = 0
    # Language of the minutes. "auto" detects it from the dialogue text
    # (src/utils/language.py): Urdu script -> Urdu minutes, Latin script with
    # Roman Urdu function words -> Roman Urdu/Hinglish, otherwise English. The
    # product is Urdu/Hinglish first, so English is the last case, not the
    # default that overwrites everything.
    output_language: Literal["auto", "ur", "roman_ur", "en"] = "auto"
    structured_output_mode: Literal["json_schema", "json_object", "guided_json"] = "json_schema"
    skip_on_unavailable: bool = False


class APISettings(_Section):
    host: str = "0.0.0.0"
    port: int = 8000
    # 0 = no upload size limit (a 6-hour video is routinely several GB).
    max_upload_mb: int = 0
    upload_chunk_bytes: int = 4 * 1024 * 1024


class CelerySettings(_Section):
    broker_url: str = "redis://localhost:6379/0"
    result_backend: str = "redis://localhost:6379/1"
    queue: str = "gpu"
    task_max_retries: int = 2
    # Long meetings run for many hours on CPU; keep the Redis lease well above
    # the worst-case pipeline time so a running job is never re-delivered.
    visibility_timeout_s: int = 30 * 24 * 3600


class DatabaseSettings(_Section):
    # SQLite keeps `pytest` and single-host dev runs dependency free; compose
    # overrides this with the Postgres DSN.
    url: str = "sqlite+pysqlite:///./data/jobs.db"
    echo: bool = False


class StorageSettings(_Section):
    """MinIO / S3 mirror for finished artifacts."""

    backend: Literal["local", "s3"] = "local"
    bucket: str = "audio-intelligence"
    endpoint_url: str | None = None
    access_key: SecretStr | None = None
    secret_key: SecretStr | None = None
    region: str = "us-east-1"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AI_",
        env_nested_delimiter="__",
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "audio-intelligence"
    # Optional dashboard banner (test stacks set it; production leaves it empty).
    ui_banner: str = ""
    environment: Literal["dev", "prod"] = "dev"
    log_level: str = "INFO"
    log_json: bool = True
    device: str = "cuda"
    # One model, all 12 cores. Every ONNX session and torch CPU path reads this.
    cpu_threads: int = 12
    # /app/models inside the container; D:/models for a host run.
    models_root: Path = Path("/app/models")
    onnx_dir: Path | None = None
    # A stage may not start while another stage's weights are still resident.
    strict_vram: bool = True
    # Allow noise-stripping / separation to be skipped instead of failing.
    allow_degraded_stages: bool = False
    resume_jobs: bool = True

    data_dir: Path = PROJECT_ROOT / "data"
    model_cache_dir: Path = PROJECT_ROOT / "models"

    audio: AudioSettings = Field(default_factory=AudioSettings)
    denoise: DenoiseSettings = Field(default_factory=DenoiseSettings)
    diarization: DiarizationSettings = Field(default_factory=DiarizationSettings)
    separation: SeparationSettings = Field(default_factory=SeparationSettings)
    asr: ASRSettings = Field(default_factory=ASRSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    api: APISettings = Field(default_factory=APISettings)
    celery: CelerySettings = Field(default_factory=CelerySettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)

    # --- derived paths -----------------------------------------------------
    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def temp_dir(self) -> Path:
        return self.data_dir / "tmp"

    @property
    def hf_token(self) -> str | None:
        return self.diarization.hf_token.get_secret_value() if self.diarization.hf_token else None

    # --- model paths -------------------------------------------------------
    @property
    def onnx_root(self) -> Path:
        return self.onnx_dir or (self.models_root / "onnx")

    def model_path(self, relative: str | Path) -> Path:
        """Path under ``models_root`` (env ``AI_MODELS_ROOT``)."""
        return self.models_root / relative

    def resolve_onnx(self, configured: Path | None, relative: str) -> Path:
        """Explicit path wins, otherwise the export layout under ``onnx_root``."""
        return Path(configured) if configured is not None else self.onnx_root / relative

    @property
    def llm_timeout_s(self) -> float:
        """Whichever timeout the env set last; 900 s for CPU generation."""
        return max(self.llm.timeout_seconds, self.llm.request_timeout_s)

    def ensure_directories(self) -> None:
        for path in (
            self.data_dir,
            self.uploads_dir,
            self.jobs_dir,
            self.temp_dir,
            self.model_cache_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton (tests build their own instances)."""
    return Settings()


def reset_settings_cache() -> None:
    get_settings.cache_clear()
