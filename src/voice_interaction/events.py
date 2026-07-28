"""Timestamped, transport-neutral events for the voice interaction pipeline.

All timestamp fields are supplied by callers and represent monotonic-clock
nanoseconds. This module deliberately does not read the wall clock.
"""

from dataclasses import dataclass
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray


FloatAudio = NDArray[np.float32]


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

    @property
    def duration_ms(self) -> float:
        """Return this frame's duration in milliseconds."""
        return self.samples.size / self.sample_rate * 1_000


@dataclass(frozen=True, slots=True)
class SpeechSegment:
    """A detected speech segment with monotonic timing boundaries."""

    samples: FloatAudio
    sample_rate: int
    speech_started_ns: int
    last_voice_ns: int
    endpoint_detected_ns: int


@dataclass(frozen=True, slots=True)
class Transcript:
    """Recognized text and optional language metadata."""

    text: str
    language: str | None
    language_probability: float | None


@dataclass(frozen=True, slots=True)
class TextDelta:
    """An incremental text update associated with an interaction turn."""

    turn_id: str
    text: str


@dataclass(frozen=True, slots=True)
class AudioBuffer:
    """Audio samples associated with an interaction turn."""

    turn_id: str
    samples: FloatAudio
    sample_rate: int
