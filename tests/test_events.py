from __future__ import annotations

import numpy as np

from voice_interaction.events import AudioBuffer, AudioFrame, new_turn_id


def test_audio_frame_duration_is_derived_from_samples_and_sample_rate() -> None:
    frame = AudioFrame(
        samples=np.zeros(320, dtype=np.float32),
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


def test_audio_buffer_retains_its_turn_identity() -> None:
    buffer = AudioBuffer(
        turn_id="turn-a",
        samples=np.zeros(100, dtype=np.float32),
        sample_rate=22_050,
    )

    assert buffer.turn_id == "turn-a"
