"""Timestamped, transport-neutral events for the voice interaction pipeline.

All timestamp fields are supplied by callers and represent monotonic-clock
nanoseconds. This module deliberately does not read the wall clock. Published
audio arrays must not be mutated by either their producer or consumer.
"""

from dataclasses import dataclass, field
from numbers import Integral
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray


FloatAudio = NDArray[np.float32]


def _validate_integer(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")


def _validate_positive_integer(value: object, name: str) -> None:
    _validate_integer(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _validate_audio(samples: FloatAudio, sample_rate: int) -> None:
    if not isinstance(samples, np.ndarray):
        raise TypeError("samples must be a NumPy array")
    if samples.dtype != np.float32:
        raise ValueError("samples must have dtype float32")
    if samples.ndim != 1:
        raise ValueError("samples must be one-dimensional")
    if not np.isfinite(samples).all():
        raise ValueError("samples must contain only finite values")
    _validate_positive_integer(sample_rate, "sample_rate")


def _validate_turn_id(turn_id: str) -> None:
    if not isinstance(turn_id, str) or not turn_id.strip():
        raise ValueError("turn_id must be nonblank")


def _validate_timestamp(timestamp_ns: object, name: str) -> None:
    _validate_integer(timestamp_ns, name)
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
        _validate_timestamp(self.sequence, "sequence")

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
    timings_ns: dict[str, int] = field(default_factory=dict)
    speaker_id: str | None = None
    speaker_confidence: float | None = None
    speaker_label: str | None = None
    speaker_is_new: bool | None = None

    def __post_init__(self) -> None:
        _validate_turn_id(self.turn_id)
        _validate_timestamp(self.completed_ns, "completed_ns")
        if not isinstance(self.timings_ns, dict):
            raise ValueError("timings_ns must be a dictionary")
        for name, timestamp_ns in self.timings_ns.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("timing names must be nonblank strings")
            _validate_timestamp(timestamp_ns, name)
        if self.speaker_id is not None and (
            not isinstance(self.speaker_id, str) or not self.speaker_id.strip()
        ):
            raise ValueError("speaker_id must be a nonblank string or None")
        if self.speaker_label is not None and (
            not isinstance(self.speaker_label, str) or not self.speaker_label.strip()
        ):
            raise ValueError("speaker_label must be a nonblank string or None")
        if self.speaker_confidence is not None:
            if isinstance(self.speaker_confidence, bool) or not isinstance(
                self.speaker_confidence, (int, float)
            ):
                raise ValueError("speaker_confidence must be between 0 and 1")
            if not 0.0 <= float(self.speaker_confidence) <= 1.0:
                raise ValueError("speaker_confidence must be between 0 and 1")
        if self.speaker_is_new is not None and not isinstance(
            self.speaker_is_new, bool
        ):
            raise ValueError("speaker_is_new must be a boolean or None")


@dataclass(frozen=True, slots=True)
class AsrUpdate:
    """An interim or final update emitted by a realtime ASR session."""

    turn_id: str
    text: str
    is_final: bool
    received_ns: int

    def __post_init__(self) -> None:
        _validate_turn_id(self.turn_id)
        _validate_timestamp(self.received_ns, "received_ns")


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
