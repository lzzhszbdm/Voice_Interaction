"""WebRTC voice activity detection and simple speech endpointing."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
import math
from typing import Protocol

import numpy as np
import webrtcvad

from voice_interaction.events import AudioFrame, SpeechSegment, new_turn_id


class VoiceActivityDetector(Protocol):
    """The small VAD interface required by :class:`EndpointDetector`."""

    def is_speech(self, frame: AudioFrame) -> bool:
        """Return whether ``frame`` contains speech."""


def float32_to_pcm16(samples: np.ndarray) -> bytes:
    """Convert normalized float audio to little-endian signed 16-bit PCM."""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = np.rint(clipped * 32767.0).astype("<i2", copy=False)
    return pcm.tobytes()


def rms_dbfs(samples: np.ndarray) -> float:
    """Return the RMS level of normalized audio in decibels relative to full scale."""
    samples64 = np.asarray(samples, dtype=np.float64)
    rms = float(np.sqrt(np.mean(np.square(samples64))))
    if rms <= 0.0:
        return -120.0
    return 20.0 * math.log10(rms)


class WebRtcVad:
    """Adapter around :mod:`webrtcvad` for pipeline audio frames."""

    def __init__(self, aggressiveness: int, min_rms_db: float = -40.0) -> None:
        if not math.isfinite(min_rms_db) or not -120.0 <= min_rms_db <= 0.0:
            raise ValueError("min_rms_db must be between -120 and 0 dBFS")
        self._vad = webrtcvad.Vad(aggressiveness)
        self._min_rms_db = min_rms_db

    def is_speech(self, frame: AudioFrame) -> bool:
        """Classify a Config-validated VAD frame as speech or silence."""
        if rms_dbfs(frame.samples) < self._min_rms_db:
            return False
        return bool(
            self._vad.is_speech(
                float32_to_pcm16(frame.samples),
                frame.sample_rate,
            )
        )


class EndpointDetector:
    """Accumulate speech frames until a configured trailing silence endpoint."""

    def __init__(
        self,
        vad: VoiceActivityDetector,
        start_frames: int,
        end_silence_frames: int,
        pre_roll_frames: int,
        turn_id_factory: Callable[[], str] = new_turn_id,
    ) -> None:
        if start_frames < 1:
            raise ValueError("start_frames must be positive")
        if end_silence_frames < 1:
            raise ValueError("end_silence_frames must be positive")
        if pre_roll_frames < 0:
            raise ValueError("pre_roll_frames must not be negative")

        self._vad = vad
        self._start_frames = start_frames
        self._end_silence_frames = end_silence_frames
        self._pre_roll_frames = pre_roll_frames
        self._turn_id_factory = turn_id_factory
        self.reset()

    @property
    def current_turn_id(self) -> str:
        """Return the id reserved for the current capture turn."""
        return self._turn_id

    @property
    def speech_active(self) -> bool:
        """Return whether VAD has confirmed the start of the current segment."""
        return self._active_samples is not None

    def reset(self) -> None:
        """Forget pending and active audio without emitting a segment."""
        self._turn_id = self._turn_id_factory()
        self._pre_roll: deque[AudioFrame] = deque(
            maxlen=self._pre_roll_frames + self._start_frames
        )
        self._consecutive_voice_frames = 0
        self._candidate_speech_started_ns: int | None = None
        self._active_samples: list[np.ndarray] | None = None
        self._sample_rate: int | None = None
        self._speech_started_ns: int | None = None
        self._last_voice_ns: int | None = None
        self._consecutive_silence_frames = 0

    def process(self, frame: AudioFrame) -> SpeechSegment | None:
        """Process one frame and return a segment when its endpoint is found."""
        is_voice = self._vad.is_speech(frame)

        if self._active_samples is None:
            return self._process_idle(frame, is_voice)

        self._active_samples.append(frame.samples)
        if is_voice:
            self._last_voice_ns = frame.captured_ns
            self._consecutive_silence_frames = 0
            return None

        self._consecutive_silence_frames += 1
        if self._consecutive_silence_frames < self._end_silence_frames:
            return None

        segment = SpeechSegment(
            turn_id=self._turn_id,
            samples=np.concatenate(self._active_samples),
            sample_rate=self._sample_rate,
            speech_started_ns=self._speech_started_ns,
            last_voice_ns=self._last_voice_ns,
            endpoint_detected_ns=frame.captured_ns,
        )
        self.reset()
        return segment

    def _process_idle(self, frame: AudioFrame, is_voice: bool) -> SpeechSegment | None:
        self._pre_roll.append(frame)
        if not is_voice:
            self._consecutive_voice_frames = 0
            self._candidate_speech_started_ns = None
            return None

        if self._consecutive_voice_frames == 0:
            self._candidate_speech_started_ns = frame.captured_ns
        self._consecutive_voice_frames += 1
        if self._consecutive_voice_frames < self._start_frames:
            return None

        self._active_samples = [pre_roll_frame.samples for pre_roll_frame in self._pre_roll]
        self._sample_rate = frame.sample_rate
        self._speech_started_ns = self._candidate_speech_started_ns
        self._last_voice_ns = frame.captured_ns
        self._consecutive_silence_frames = 0
        return None
