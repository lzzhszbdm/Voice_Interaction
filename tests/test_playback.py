from __future__ import annotations

import numpy as np

from voice_interaction.events import AudioBuffer


class FakeBackend:
    def __init__(self) -> None:
        self.play_calls: list[tuple[np.ndarray, dict[str, object]]] = []
        self.stopped = False

    def play(self, samples: np.ndarray, **kwargs: object) -> None:
        self.play_calls.append((samples, kwargs))

    def stop(self) -> None:
        self.stopped = True


async def test_play_passes_audio_buffer_and_requested_output_settings() -> None:
    from voice_interaction.audio.playback import Playback

    backend = FakeBackend()
    audio = AudioBuffer(
        turn_id="turn-1",
        samples=np.array([0.25, -0.5], dtype=np.float32),
        sample_rate=22_050,
        generated_ns=0,
    )

    await Playback(output_device=4, backend=backend).play(audio)

    assert backend.play_calls == [
        (
            audio.samples,
            {"samplerate": 22_050, "blocking": True, "device": 4},
        )
    ]


async def test_stop_delegates_to_backend() -> None:
    from voice_interaction.audio.playback import Playback

    backend = FakeBackend()

    Playback(backend=backend).stop()

    assert backend.stopped is True
