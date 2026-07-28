from __future__ import annotations

import numpy as np
import pytest

from voice_interaction.events import (
    AudioBuffer,
    AudioFrame,
    SpeechSegment,
    TextDelta,
    Transcript,
    new_turn_id,
)


def _samples() -> np.ndarray:
    return np.zeros(320, dtype=np.float32)


def test_audio_frame_duration_is_derived_from_samples_and_sample_rate() -> None:
    frame = AudioFrame(
        samples=_samples(),
        sample_rate=16_000,
        captured_ns=100,
        sequence=3,
    )

    assert frame.duration_ms == 20.0


def test_new_turn_id_returns_distinct_prefixed_identifiers() -> None:
    first = new_turn_id()
    second = new_turn_id()

    assert first.startswith("turn-")
    assert second.startswith("turn-")
    assert first != second


def test_logical_events_retain_turn_identity_and_monotonic_timestamps() -> None:
    segment = SpeechSegment(
        turn_id="turn-a",
        samples=_samples(),
        sample_rate=16_000,
        speech_started_ns=100,
        last_voice_ns=200,
        endpoint_detected_ns=300,
    )
    transcript = Transcript(
        turn_id="turn-a",
        text="hello",
        language="en",
        language_probability=0.9,
        completed_ns=400,
    )
    delta = TextDelta(turn_id="turn-a", text="hel", received_ns=500)
    buffer = AudioBuffer(
        turn_id="turn-a",
        samples=_samples(),
        sample_rate=22_050,
        generated_ns=600,
    )

    assert segment.turn_id == "turn-a"
    assert segment.endpoint_detected_ns == 300
    assert transcript.turn_id == "turn-a"
    assert transcript.completed_ns == 400
    assert delta.turn_id == "turn-a"
    assert delta.received_ns == 500
    assert buffer.turn_id == "turn-a"
    assert buffer.generated_ns == 600


@pytest.mark.parametrize(
    "samples",
    [
        np.zeros((1, 320), dtype=np.float32),
        np.zeros(320, dtype=np.float64),
        np.array([np.nan], dtype=np.float32),
    ],
)
def test_audio_frame_rejects_invalid_audio_samples(samples: np.ndarray) -> None:
    with pytest.raises(ValueError):
        AudioFrame(samples=samples, sample_rate=16_000, captured_ns=0, sequence=0)


def test_audio_frame_rejects_zero_sample_rate() -> None:
    with pytest.raises(ValueError):
        AudioFrame(samples=_samples(), sample_rate=0, captured_ns=0, sequence=0)


def test_speech_segment_rejects_invalid_timestamp_ordering() -> None:
    with pytest.raises(ValueError):
        SpeechSegment(
            turn_id="turn-a",
            samples=_samples(),
            sample_rate=16_000,
            speech_started_ns=200,
            last_voice_ns=100,
            endpoint_detected_ns=300,
        )


def test_audio_frame_rejects_negative_sequence() -> None:
    with pytest.raises(ValueError):
        AudioFrame(samples=_samples(), sample_rate=16_000, captured_ns=0, sequence=-1)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: SpeechSegment(" ", _samples(), 16_000, 0, 0, 0),
        lambda: Transcript(" ", "hello", "en", 0.9, 0),
        lambda: TextDelta(" ", "hello", 0),
        lambda: AudioBuffer(" ", _samples(), 16_000, 0),
    ],
)
def test_logical_events_reject_blank_turn_ids(factory: object) -> None:
    with pytest.raises(ValueError):
        factory()


@pytest.mark.parametrize(
    "factory",
    [
        lambda: Transcript("turn-a", "hello", "en", 0.9, -1),
        lambda: TextDelta("turn-a", "hello", -1),
        lambda: AudioBuffer("turn-a", _samples(), 16_000, -1),
    ],
)
def test_event_results_reject_negative_timestamps(factory: object) -> None:
    with pytest.raises(ValueError):
        factory()
