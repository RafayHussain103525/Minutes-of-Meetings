from __future__ import annotations

from pathlib import Path

from config.settings import Settings


def test_env_nesting_overrides_defaults(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("AI_ASR__MODEL_SIZE", "small")
    monkeypatch.setenv("AI_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("AI_DIARIZATION__MAX_SPEAKERS", "4")
    settings = Settings()
    assert settings.asr.model_size == "small"
    assert settings.diarization.max_speakers == 4
    assert settings.data_dir == tmp_path / "d"


def test_derived_directories_and_job_dir(settings: Settings):
    settings.ensure_directories()
    assert settings.uploads_dir.is_dir()
    assert settings.jobs_dir.is_dir()
    assert settings.temp_dir.is_dir()
    assert settings.job_dir("abc") == settings.jobs_dir / "abc"


def test_speaker_bounds_are_validated(monkeypatch):
    monkeypatch.setenv("AI_DIARIZATION__MIN_SPEAKERS", "5")
    monkeypatch.setenv("AI_DIARIZATION__MAX_SPEAKERS", "2")
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings()


def test_hf_token_is_unwrapped_not_leaked(monkeypatch):
    monkeypatch.setenv("AI_DIARIZATION__HF_TOKEN", "hf_secret")
    settings = Settings()
    assert settings.hf_token == "hf_secret"
    assert "hf_secret" not in repr(settings.diarization)


def test_unknown_nested_key_is_rejected(monkeypatch):
    import pytest
    from pydantic import ValidationError

    monkeypatch.setenv("AI_ASR__NOT_A_KNOB", "1")
    with pytest.raises(ValidationError):
        Settings()
