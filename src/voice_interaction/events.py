"""Timestamped, transport-neutral events for the voice interaction pipeline.

All timestamp fields are supplied by callers and represent monotonic-clock
nanoseconds. This module deliberately does not read the wall clock. Published
audio arrays must not be mutated by either their producer or consumer.
"""

from dataclasses import dataclass
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray


FloatAudio = NDArray[np.float32]


def _validate_audio(samples: FloatAudio, sample_rate: int) -> None:
    if not isinstance(samples, np.ndarray):
        raise TypeError("samples must be a NumPy array")
    if samples.dtype != np.float32:
        raise ValueError("samples must have dtype float32")
    if samples.ndim != 1:
        raise ValueError("samples must be one-dimensional")
    if not np.isfinite(samples).all():
        raise ValueError("samples must contain only finite values")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")


def _validate_turn_id(turn_id: str) -> None:
    if not isinstance(turn_id, str) or not turn_id.strip():
        raise ValueError("turn_id must be nonblank")


def _validate_timestamp(timestamp_ns: int, name: str) -> None:
    if timestamp_ns < 0:
        raise ValueError(f"{name} must be non-negative")


def new_turn_id() -> str:
    """Return a unique identifier for one interaction turn."""
    return f"turn-{uuid4().hex}"


@dataclass(frozen=True, slots=True)
class AudioFrame:
    """One captured audio frame, timestamped by the monotonic clock."""

    samples: FloatAudio
    sample_rate: int
    captured_ns: int
    sequence: int

    def __post_init__(self) -> None:
        _validate_audio(self.samples, self.sample_rate)
        _validate_timestamp(self.captured_ns, "captured_ns")
        if self.sequence < 0:
            raise ValueError("sequence must be non-negative")

    @property
    def duration_ms(self) -> float:
        """Return this frame's duration in milliseconds."""
        return self.samples.size / self.sample_rate * 1_000


@dataclass(frozen=True, slots=True)
class SpeechSegment:
    """A detected speech segment with monotonic timing boundaries."""

    turn_id: str
    samples: FloatAudio
    sample_rate: int
    speech_started_ns: int
    last_voice_ns: int
    endpoint_detected_ns: int

    def __post_init__(self) -> None:
        _validate_turn_id(self.turn_id)
        _validate_audio(self.samples, self.sample_rate)
        _validate_timestamp(self.speech_started_ns, "speech_started_ns")
        _validate_timestamp(self.last_voice_ns, "last_voice_ns")
        _validate_timestamp(self.endpoint_detected_ns, "endpoint_detected_ns")
        if not (
            self.speech_started_ns
            <= self.last_voice_ns
            <= self.endpoint_detected_ns
        ):
            raise ValueError("speech timestamps must be in chronological order")


@dataclass(frozen=True, slots=True)
class Transcript:
    """Recognized text and optional language metadata."""

    turn_id: str
    text: str
    language: str | None
    language_probability: float | None
    completed_ns: int

    def __post_init__(self) -> None:
        _validate_turn_id(self.turn_id)
        _validate_timestamp(self.completed_ns, "completed_ns")


@dataclass(frozen=True, slots=True)
class TextDelta:
    """An incremental text update associated with an interaction turn."""

    turn_id: str
    text: str
    received_ns: int

    def __post_init__(self) -> None:
        _validate_turn_id(self.turn_id)
        _validate_timestamp(self.received_ns, "received_ns")


@dataclass(frozen=True, slots=True)
class AudioBuffer:
    """Audio samples associated with an interaction turn."""

    turn_id: str
    samples: FloatAudio
    sample_rate: int
    generated_ns: int

    def __post_init__(self) -> None:
        _validate_turn_id(self.turn_id)
        _validate_audio(self.samples, self.sample_rate)
        _validate_timestamp(self.generated_ns, "generated_ns")
