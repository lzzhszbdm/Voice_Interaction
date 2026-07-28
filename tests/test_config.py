from pathlib import Path

import pytest
from pydantic import ValidationError

from voice_interaction.config import Settings


def test_settings_uses_runtime_defaults(tmp_path: Path) -> None:
    settings = Settings(
        llm_api_key="secret",
        metrics_path=tmp_path / "turns.jsonl",
    )

    assert settings.sample_rate == 16_000
    assert settings.frame_ms == 20
    assert settings.vad_end_silence_ms == 300
    assert settings.asr_device == "cpu"
    assert settings.asr_compute_type == "int8"
    assert settings.asr_download_root == Path("models/faster-whisper")
    assert settings.hf_home == Path("models/huggingface")
    assert settings.frame_samples == 320


@pytest.mark.parametrize("api_key", ["", "   "])
def test_settings_rejects_empty_or_whitespace_llm_api_key(api_key: str) -> None:
    with pytest.raises(ValidationError):
        Settings(llm_api_key=api_key)


def test_settings_normalizes_device_values() -> None:
    settings = Settings(
        llm_api_key="secret",
        input_device="",
        output_device="4",
    )

    assert settings.input_device is None
    assert settings.output_device == 4


def test_settings_rejects_vad_incompatible_environment_audio_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_SAMPLE_RATE", "44100")
    monkeypatch.setenv("VOICE_FRAME_MS", "25")

    with pytest.raises(ValidationError):
        Settings(llm_api_key="secret")


def test_settings_accepts_web_rtc_vad_environment_audio_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_SAMPLE_RATE", "16000")
    monkeypatch.setenv("VOICE_FRAME_MS", "20")

    settings = Settings(llm_api_key="secret")

    assert settings.sample_rate == 16_000
    assert settings.frame_ms == 20
    assert settings.frame_samples == 320
