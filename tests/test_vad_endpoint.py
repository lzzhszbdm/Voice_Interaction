from __future__ import annotations

import numpy as np
import pytest

from voice_interaction.config import Settings
from voice_interaction.events import AudioFrame
import voice_interaction.vad.webrtc_endpoint as endpoint_module
from voice_interaction.vad.webrtc_endpoint import (
    EndpointDetector,
    WebRtcVad,
    float32_to_pcm16,
)


class SequenceVad:
    """Deterministic VAD replacement for endpoint detector tests."""

    def __init__(self, decisions: list[bool]) -> None:
        self._decisions = iter(decisions)

    def is_speech(self, frame: AudioFrame) -> bool:
        del frame
        return next(self._decisions)


def _frame(sequence: int, value: float = 0.0) -> AudioFrame:
    return AudioFrame(
        samples=np.full(4, value, dtype=np.float32),
        sample_rate=16_000,
        captured_ns=sequence * 20_000_000,
        sequence=sequence,
    )


def test_float32_to_pcm16_clips_and_serializes_little_endian_samples() -> None:
    samples = np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0], dtype=np.float32)

    pcm = float32_to_pcm16(samples)

    assert pcm == np.array(
        [-32767, -32767, -16384, 0, 16384, 32767, 32767], dtype="<i2"
    ).tobytes()


def test_rms_dbfs_reports_normalized_audio_level() -> None:
    from voice_interaction.vad.webrtc_endpoint import rms_dbfs

    assert rms_dbfs(np.array([0.1, -0.1], dtype=np.float32)) == pytest.approx(-20.0)
    assert rms_dbfs(np.zeros(4, dtype=np.float32)) == pytest.approx(-120.0)


def test_webrtc_vad_rejects_audio_below_rms_threshold(monkeypatch) -> None:
    class AlwaysSpeechVad:
        def is_speech(self, pcm: bytes, sample_rate: int) -> bool:
            del pcm, sample_rate
            return True

    monkeypatch.setattr(endpoint_module.webrtcvad, "Vad", lambda level: AlwaysSpeechVad())
    vad = WebRtcVad(2, min_rms_db=-30.0)

    quiet = _frame(0, 0.01)
    loud = _frame(1, 0.1)

    assert vad.is_speech(quiet) is False
    assert vad.is_speech(loud) is True


def test_endpoint_detector_emits_segment_with_pre_roll_and_last_voice_time() -> None:
    detector = EndpointDetector(
        vad=SequenceVad([False, True, True, False, False]),
        start_frames=2,
        end_silence_frames=2,
        pre_roll_frames=1,
    )

    emitted = [detector.process(_frame(sequence, float(sequence))) for sequence in range(5)]

    segment = emitted[-1]
    assert segment is not None
    assert segment.turn_id.startswith("turn-")
    assert segment.speech_started_ns == 20_000_000
    assert segment.last_voice_ns == 40_000_000
    assert segment.endpoint_detected_ns == 80_000_000
    assert np.array_equal(
        segment.samples,
        np.concatenate([_frame(sequence, float(sequence)).samples for sequence in range(5)]),
    )


def test_endpoint_detector_resets_after_an_endpoint_for_the_next_turn() -> None:
    detector = EndpointDetector(
        vad=SequenceVad([True, False, True, False]),
        start_frames=1,
        end_silence_frames=1,
        pre_roll_frames=0,
    )

    first = detector.process(_frame(0, 1.0))
    assert first is None
    first = detector.process(_frame(1, 2.0))
    second = detector.process(_frame(2, 3.0))
    assert second is None
    second = detector.process(_frame(3, 4.0))

    assert first is not None
    assert second is not None
    assert first.turn_id != second.turn_id
    assert np.array_equal(first.samples, np.concatenate([_frame(0, 1.0).samples, _frame(1, 2.0).samples]))
    assert np.array_equal(second.samples, np.concatenate([_frame(2, 3.0).samples, _frame(3, 4.0).samples]))
    assert first.last_voice_ns < second.speech_started_ns


def test_webrtc_vad_returns_false_for_a_default_silent_frame() -> None:
    settings = Settings(llm_api_key="test-key")
    vad = WebRtcVad(settings.vad_aggressiveness)
    silence = AudioFrame(
        samples=np.zeros(settings.frame_samples, dtype=np.float32),
        sample_rate=settings.sample_rate,
        captured_ns=0,
        sequence=0,
    )

    assert vad.is_speech(silence) is False
