from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from voice_interaction.events import SpeechSegment


def test_sensevoice_imports_recognition_from_dashscope_asr_module() -> None:
    from dashscope.audio.asr.recognition import Recognition

    from voice_interaction.asr.sensevoice_provider import _import_recognition

    assert _import_recognition() is Recognition


class FakeSegment:
    def __init__(self, text: str) -> None:
        self.text = text


class FakeInfo:
    language = "zh"
    language_probability = 0.98


class FakeModel:
    def __init__(self) -> None:
        self.calls: list[tuple[np.ndarray, dict[str, object]]] = []

    def transcribe(
        self, samples: np.ndarray, **kwargs: object
    ) -> tuple[object, FakeInfo]:
        self.calls.append((samples, kwargs))
        return iter([FakeSegment(" 你"), FakeSegment("好，机器人。 ")]), FakeInfo()


def _speech() -> SpeechSegment:
    return SpeechSegment(
        turn_id="turn-asr",
        samples=np.array([0.25, -0.5], dtype=np.float32),
        sample_rate=16_000,
        speech_started_ns=100,
        last_voice_ns=200,
        endpoint_detected_ns=300,
    )


async def test_constructor_defers_model_loading_until_transcription(
    monkeypatch: object,
    tmp_path: Path,
) -> None:
    from voice_interaction.asr import faster_whisper_provider

    constructed: list[tuple[str, dict[str, object]]] = []
    model = FakeModel()

    def fake_whisper_model(model_name: str, **kwargs: object) -> FakeModel:
        constructed.append((model_name, kwargs))
        return model

    monkeypatch.setattr(
        faster_whisper_provider,
        "_import_whisper_model",
        lambda: fake_whisper_model,
    )
    provider = faster_whisper_provider.FasterWhisperAsr(
        model_name="small",
        device="cuda",
        compute_type="float16",
        download_root=tmp_path / "faster-whisper",
        hf_home=tmp_path / "huggingface",
    )

    assert constructed == []

    await provider.transcribe(_speech())

    assert constructed == [
        (
            "small",
            {
                "device": "cuda",
                "compute_type": "float16",
                "download_root": str(tmp_path / "faster-whisper"),
            },
        )
    ]


async def test_model_loading_uses_configured_workspace_caches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from voice_interaction.asr import faster_whisper_provider

    constructed: list[tuple[str, dict[str, object]]] = []
    import_observations: list[tuple[str | None, bool, bool]] = []
    model = FakeModel()
    download_root = tmp_path / "models" / "faster-whisper"
    hf_home = tmp_path / "models" / "huggingface"
    monkeypatch.delenv("HF_HOME", raising=False)

    def fake_whisper_model(model_name: str, **kwargs: object) -> FakeModel:
        constructed.append((model_name, kwargs))
        return model

    def fake_import_whisper_model() -> object:
        import_observations.append(
            (os.environ.get("HF_HOME"), download_root.is_dir(), hf_home.is_dir())
        )
        return fake_whisper_model

    monkeypatch.setattr(
        faster_whisper_provider,
        "_import_whisper_model",
        fake_import_whisper_model,
    )
    provider = faster_whisper_provider.FasterWhisperAsr(
        download_root=download_root,
        hf_home=hf_home,
    )

    await provider.transcribe(_speech())

    assert download_root.is_dir()
    assert hf_home.is_dir()
    assert os.environ["HF_HOME"] == str(hf_home)
    assert import_observations == [(str(hf_home), True, True)]
    assert constructed == [
        (
            "base",
            {
                "device": "cpu",
                "compute_type": "int8",
                "download_root": str(download_root),
            },
        )
    ]


async def test_model_loading_preserves_an_explicit_hf_home(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from voice_interaction.asr import faster_whisper_provider

    configured_hf_home = tmp_path / "models" / "huggingface"
    monkeypatch.setenv("HF_HOME", r"D:\\existing-huggingface-cache")
    monkeypatch.setattr(
        faster_whisper_provider,
        "_import_whisper_model",
        lambda: lambda *args, **kwargs: FakeModel(),
    )
    provider = faster_whisper_provider.FasterWhisperAsr(hf_home=configured_hf_home)

    await provider.transcribe(_speech())

    assert configured_hf_home.is_dir()
    assert os.environ["HF_HOME"] == r"D:\\existing-huggingface-cache"


async def test_transcribe_rejects_non_16khz_audio_before_model_loading(
    monkeypatch: object,
) -> None:
    from voice_interaction.asr import faster_whisper_provider

    constructed: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        faster_whisper_provider,
        "_import_whisper_model",
        lambda: lambda *args, **kwargs: constructed.append(args),
    )
    speech = SpeechSegment(
        turn_id="turn-asr-48khz",
        samples=np.array([0.25, -0.5], dtype=np.float32),
        sample_rate=48_000,
        speech_started_ns=100,
        last_voice_ns=200,
        endpoint_detected_ns=300,
    )

    provider = faster_whisper_provider.FasterWhisperAsr()

    with pytest.raises(ValueError, match="16 kHz"):
        await provider.transcribe(speech)

    assert constructed == []


async def test_transcribe_forwards_config_and_returns_clean_transcript(
    monkeypatch: object,
) -> None:
    from voice_interaction.asr import faster_whisper_provider

    model = FakeModel()
    monkeypatch.setattr(
        faster_whisper_provider,
        "_import_whisper_model",
        lambda: lambda *args, **kwargs: model,
    )
    speech = _speech()
    provider = faster_whisper_provider.FasterWhisperAsr(
        language="zh",
        clock=lambda: 400,
    )

    transcript = await provider.transcribe(speech)

    assert model.calls == [
        (
            speech.samples,
            {
                "language": "zh",
                "beam_size": 1,
                "best_of": 1,
                "condition_on_previous_text": False,
                "vad_filter": False,
            },
        )
    ]
    assert transcript.turn_id == "turn-asr"
    assert transcript.text == "你好，机器人。"
    assert transcript.language == "zh"
    assert transcript.language_probability == 0.98
    assert transcript.completed_ns == 400


class FakeRecognitionResponse:
    status_code = 200
    code = None
    message = None

    def get_sentence(self) -> list[dict[str, str]]:
        return [{"text": "你好，机器人。"}]


class FakeRecognition:
    def __init__(self, calls: list[tuple[dict[str, object], bytes]], **kwargs: object) -> None:
        self._calls = calls
        self._kwargs = kwargs

    def call(self, file_path: str) -> FakeRecognitionResponse:
        self._calls.append((self._kwargs, Path(file_path).read_bytes()))
        return FakeRecognitionResponse()


async def test_sensevoice_transcribe_sends_wav_to_dashscope_and_returns_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_interaction.asr import sensevoice_provider

    calls: list[tuple[dict[str, object], bytes]] = []

    monkeypatch.setattr(
        sensevoice_provider,
        "_import_recognition",
        lambda: lambda **kwargs: FakeRecognition(calls, **kwargs),
    )
    provider = sensevoice_provider.SenseVoiceAsr(
        model_name="sensevoice-v1",
        api_key="dashscope-key",
        workspace="workspace-1",
        language="zh",
        clock=lambda: 456,
    )

    transcript = await provider.transcribe(_speech())

    assert len(calls) == 1
    recognition_kwargs, wav_bytes = calls[0]
    assert recognition_kwargs == {
        "model": "sensevoice-v1",
        "callback": None,
        "format": "wav",
        "sample_rate": 16_000,
        "workspace": "workspace-1",
        "api_key": "dashscope-key",
        "language_hints": ["zh"],
    }
    assert wav_bytes[:4] == b"RIFF"
    assert transcript.turn_id == "turn-asr"
    assert transcript.text == "你好，机器人。"
    assert transcript.language == "zh"
    assert transcript.language_probability is None
    assert transcript.completed_ns == 456


class FakeLowLatencyRecognitionResponse:
    status_code = 200
    code = None
    message = None

    def get_sentence(self) -> list[dict[str, str]]:
        return [{"text": "<|Speech|>你好。<|/Speech|>"}]


class FakeLowLatencyRecognition:
    def __init__(self, calls: list[tuple[dict[str, object], bytes]], **kwargs: object) -> None:
        self._calls = calls
        self._kwargs = kwargs

    def call(self, file_path: str) -> FakeLowLatencyRecognitionResponse:
        self._calls.append((self._kwargs, Path(file_path).read_bytes()))
        return FakeLowLatencyRecognitionResponse()


async def test_dashscope_asr_uses_recognition_without_batch_polling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_interaction.asr.dashscope_asr_provider import DashScopeAsrProvider

    calls: list[tuple[dict[str, object], bytes]] = []
    provider = DashScopeAsrProvider(
        api_key="dashscope-key",
        model="sensevoice-v1",
        language_hints=["zh"],
        recognition_factory=lambda **kwargs: FakeLowLatencyRecognition(calls, **kwargs),
        clock=lambda: 789,
    )

    transcript = await provider.transcribe(_speech())

    assert len(calls) == 1
    recognition_kwargs, wav_bytes = calls[0]
    assert recognition_kwargs == {
        "model": "sensevoice-v1",
        "callback": None,
        "format": "wav",
        "sample_rate": 16_000,
        "workspace": None,
        "api_key": "dashscope-key",
        "language_hints": ["zh"],
    }
    assert wav_bytes[:4] == b"RIFF"
    assert transcript.text == "你好。"
    assert transcript.completed_ns == 789


async def test_sensevoice_empty_audio_returns_empty_transcript_without_loading_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_interaction.asr import sensevoice_provider

    constructed = False

    def fake_recognition(**_: object) -> object:
        nonlocal constructed
        constructed = True
        return object()

    monkeypatch.setattr(sensevoice_provider, "_import_recognition", lambda: fake_recognition)
    provider = sensevoice_provider.SenseVoiceAsr(clock=lambda: 789)
    speech = SpeechSegment(
        turn_id="turn-empty",
        samples=np.array([], dtype=np.float32),
        sample_rate=16_000,
        speech_started_ns=100,
        last_voice_ns=200,
        endpoint_detected_ns=300,
    )

    transcript = await provider.transcribe(speech)

    assert constructed is False
    assert transcript == transcript.__class__(
        turn_id="turn-empty",
        text="",
        language="zh",
        language_probability=None,
        completed_ns=789,
    )


async def test_sensevoice_rejects_audio_without_16khz_before_loading_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_interaction.asr import sensevoice_provider

    monkeypatch.setattr(
        sensevoice_provider,
        "_import_recognition",
        lambda: pytest.fail("cloud recognizer must not be created"),
    )
    provider = sensevoice_provider.SenseVoiceAsr()
    speech = SpeechSegment(
        turn_id="turn-48khz",
        samples=np.array([0.1], dtype=np.float32),
        sample_rate=48_000,
        speech_started_ns=100,
        last_voice_ns=200,
        endpoint_detected_ns=300,
    )

    with pytest.raises(ValueError, match="16 kHz"):
        await provider.transcribe(speech)
