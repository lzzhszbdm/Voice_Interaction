from __future__ import annotations

import threading
import time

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


class FakeOutputStream:
    def __init__(self, callback, **kwargs: object) -> None:
        self.callback = callback
        self.kwargs = kwargs
        self.running = False
        self.closed = False
        self.samples: list[float] = []
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.running = True

        def pump() -> None:
            while self.running:
                output = np.zeros((4, 1), dtype=np.float32)
                self.callback(output, 4, None, None)
                self.samples.extend(output[:, 0].tolist())
                time.sleep(0.001)

        self._thread = threading.Thread(target=pump, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.running = False

    def close(self) -> None:
        self.running = False
        self.closed = True
        if self._thread is not None:
            self._thread.join(timeout=1)


class StreamingFakeBackend(FakeBackend):
    def __init__(self) -> None:
        super().__init__()
        self.output_stream: FakeOutputStream | None = None

    def OutputStream(self, **kwargs: object) -> FakeOutputStream:
        self.output_stream = FakeOutputStream(**kwargs)
        return self.output_stream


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


async def test_play_stream_reuses_output_stream_and_consumes_chunks_in_order() -> None:
    from voice_interaction.audio.playback import Playback

    backend = StreamingFakeBackend()
    playback = Playback(output_device=4, backend=backend, clock=lambda: 123)
    first = AudioBuffer(
        turn_id="turn-1",
        samples=np.array([0.25, -0.5], dtype=np.float32),
        sample_rate=22_050,
        generated_ns=0,
    )
    second = AudioBuffer(
        turn_id="turn-1",
        samples=np.array([0.75, -0.25], dtype=np.float32),
        sample_rate=22_050,
        generated_ns=0,
    )

    async def chunks():
        yield first
        yield second

    await playback.play_stream("turn-1", chunks())
    first_stream = backend.output_stream

    async def second_chunks():
        yield first

    await playback.play_stream("turn-1", second_chunks())
    playback.close()

    assert backend.output_stream is not None
    assert backend.output_stream is first_stream
    assert backend.output_stream.kwargs["samplerate"] == 22_050
    assert backend.output_stream.kwargs["device"] == 4
    assert playback.device_started_ns == 123
    nonzero = [sample for sample in backend.output_stream.samples if sample != 0.0]
    np.testing.assert_allclose(nonzero[:4], [0.25, -0.5, 0.75, -0.25])


async def test_cancel_turn_stops_only_the_active_turn_and_releases_stream() -> None:
    from voice_interaction.audio.playback import Playback

    backend = StreamingFakeBackend()
    playback = Playback(backend=backend, clock=lambda: 123)
    audio = AudioBuffer(
        turn_id="turn-1",
        samples=np.array([0.25], dtype=np.float32),
        sample_rate=22_050,
        generated_ns=0,
    )

    async def chunks():
        yield audio

    await playback.play_stream("turn-1", chunks())
    active_stream = backend.output_stream

    playback.cancel_turn("turn-other")
    assert backend.stopped is False
    playback.cancel_turn("turn-1")

    assert backend.stopped is True
    assert active_stream is not None and active_stream.closed is True
