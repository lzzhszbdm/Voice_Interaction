from pathlib import Path

import pytest
from pydantic import ValidationError

from voice_interaction.config import Settings


def test_settings_uses_runtime_defaults(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        llm_api_key="secret",
        asr_dashscope_api_key=None,
        metrics_path=tmp_path / "turns.jsonl",
    )

    assert settings.sample_rate == 16_000
    assert settings.frame_ms == 20
    assert settings.vad_min_rms_db == -40.0
    assert settings.vad_end_silence_ms == 200
    assert settings.asr_provider == "dashscope"
    assert settings.asr_realtime_enabled is False
    assert settings.llm_disable_thinking is False
    assert settings.llm_history_turns == 8
    assert settings.llm_history_max_chars == 8_000
    assert settings.speaker_enabled is True
    assert settings.speaker_max_speakers == 4
    assert settings.speaker_match_threshold == 0.72
    assert settings.speaker_new_speaker_confirmations == 2
    assert settings.speaker_min_speech_ms == 800
    assert settings.speaker_device == "cpu"
    assert settings.asr_dashscope_api_key is None
    assert settings.asr_dashscope_model == "fun-asr-realtime"
    assert settings.asr_model == "base"
    assert settings.asr_device == "cpu"
    assert settings.asr_compute_type == "int8"
    assert settings.asr_download_root == Path("models/faster-whisper")
    assert settings.hf_home == Path("models/huggingface")
    assert settings.tts_provider == "cosyvoice"
    assert settings.tts_cosyvoice_api_key is None
    assert settings.tts_cosyvoice_model == "cosyvoice-v3-flash"
    assert settings.tts_cosyvoice_voice == "longxiaochun_v3"
    assert settings.tts_cosyvoice_sample_rate == 24_000
    assert settings.tts_cosyvoice_workspace is None
    assert settings.tts_cosyvoice_ws_enabled is True
    assert settings.tts_cosyvoice_prewarm_enabled is True
    assert settings.tts_cosyvoice_prewarm_text == "好的。"
    assert settings.tts_sherpa_model == Path(
        "models/sherpa/vits-icefall-zh-aishell3/model.onnx"
    )
    assert settings.tts_sherpa_tokens == Path(
        "models/sherpa/vits-icefall-zh-aishell3/tokens.txt"
    )
    assert settings.tts_sherpa_lexicon == Path(
        "models/sherpa/vits-icefall-zh-aishell3/lexicon.txt"
    )
    assert settings.tts_sherpa_data_dir is None
    assert settings.tts_sherpa_num_threads == 2
    assert settings.tts_sherpa_speed == 1.0
    assert settings.tts_sherpa_speaker_id == 10
    assert settings.tts_edge_voice == "zh-CN-XiaoxiaoNeural"
    assert settings.tts_edge_speed == 1.0
    assert settings.max_reply_chunk_chars == 16
    assert settings.first_tts_max_wait_ms == 180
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


def test_settings_reads_llm_disable_thinking_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_LLM_DISABLE_THINKING", "true")

    settings = Settings(llm_api_key="secret")

    assert settings.llm_disable_thinking is True


def test_settings_reads_cosyvoice_websocket_switch_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_TTS_COSYVOICE_WS_ENABLED", "false")

    settings = Settings(llm_api_key="secret")

    assert settings.tts_cosyvoice_ws_enabled is False


def test_settings_reads_llm_history_limits_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_LLM_HISTORY_TURNS", "3")
    monkeypatch.setenv("VOICE_LLM_HISTORY_MAX_CHARS", "1200")

    settings = Settings(llm_api_key="secret")

    assert settings.llm_history_turns == 3
    assert settings.llm_history_max_chars == 1200


def test_settings_reads_speaker_options_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_SPEAKER_ENABLED", "false")
    monkeypatch.setenv("VOICE_SPEAKER_MAX_SPEAKERS", "3")
    monkeypatch.setenv("VOICE_SPEAKER_MATCH_THRESHOLD", "0.81")
    monkeypatch.setenv("VOICE_SPEAKER_NEW_SPEAKER_CONFIRMATIONS", "3")
    monkeypatch.setenv("VOICE_SPEAKER_MIN_SPEECH_MS", "900")
    monkeypatch.setenv("VOICE_SPEAKER_DEVICE", "cuda")

    settings = Settings(llm_api_key="secret")

    assert settings.speaker_enabled is False
    assert settings.speaker_max_speakers == 3
    assert settings.speaker_match_threshold == 0.81
    assert settings.speaker_new_speaker_confirmations == 3
    assert settings.speaker_min_speech_ms == 900
    assert settings.speaker_device == "cuda"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("llm_history_turns", 0),
        ("llm_history_turns", -1),
        ("llm_history_max_chars", 0),
        ("llm_history_max_chars", -1),
    ],
)
def test_settings_rejects_nonpositive_llm_history_limits(field: str, value: int) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_api_key="secret", **{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("speaker_max_speakers", 0),
        ("speaker_max_speakers", 5),
        ("speaker_new_speaker_confirmations", 1),
        ("speaker_new_speaker_confirmations", 4),
        ("speaker_min_speech_ms", 0),
        ("speaker_match_threshold", -0.1),
        ("speaker_match_threshold", 1.1),
    ],
)
def test_settings_rejects_invalid_speaker_options(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_api_key="secret", **{field: value})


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


def test_settings_accepts_configured_vad_rms_threshold(monkeypatch) -> None:
    monkeypatch.setenv("VOICE_VAD_MIN_RMS_DB", "-35")

    settings = Settings(llm_api_key="secret")

    assert settings.vad_min_rms_db == -35.0


@pytest.mark.parametrize("threshold", [-81.0, 1.0])
def test_settings_rejects_invalid_vad_rms_threshold(threshold: float) -> None:
    with pytest.raises(ValidationError):
        Settings(llm_api_key="secret", vad_min_rms_db=threshold)
