from __future__ import annotations

import numpy as np
import pytest

from voice_interaction.events import SpeechSegment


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
) -> None:
    from voice_interaction.asr import faster_whisper_provider

    constructed: list[tuple[str, dict[str, object]]] = []
    model = FakeModel()

    def fake_whisper_model(model_name: str, **kwargs: object) -> FakeModel:
        constructed.append((model_name, kwargs))
        return model

    monkeypatch.setattr(faster_whisper_provider, "WhisperModel", fake_whisper_model)
    provider = faster_whisper_provider.FasterWhisperAsr(
        model_name="small",
        device="cuda",
        compute_type="float16",
    )

    assert constructed == []

    await provider.transcribe(_speech())

    assert constructed == [("small", {"device": "cuda", "compute_type": "float16"})]


async def test_transcribe_rejects_non_16khz_audio_before_model_loading(
    monkeypatch: object,
) -> None:
    from voice_interaction.asr import faster_whisper_provider

    constructed: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        faster_whisper_provider,
        "WhisperModel",
        lambda *args, **kwargs: constructed.append(args),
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
        "WhisperModel",
        lambda *args, **kwargs: model,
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
