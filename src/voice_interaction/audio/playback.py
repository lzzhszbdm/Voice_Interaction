"""Speaker playback adapter for the local MVP."""

from __future__ import annotations

import asyncio
import queue
from collections.abc import AsyncIterator, Callable
from time import monotonic_ns
from typing import Any

import numpy as np
import sounddevice as sd

from voice_interaction.events import AudioBuffer


class Playback:
    """Play complete or streaming audio through one selected output device."""

    def __init__(
        self,
        output_device: int | str | None = None,
        backend: Any = sd,
        *,
        queue_size: int = 8,
        clock: Callable[[], int] = monotonic_ns,
    ) -> None:
        if queue_size < 1:
            raise ValueError("queue_size must be positive")
        self.output_device = output_device
        self._backend = backend
        self._queue_size = queue_size
        self._clock = clock
        self._audio_queue: queue.Queue[np.ndarray] | None = None
        self._output_stream: Any | None = None
        self._stream_sample_rate: int | None = None
        self._current_samples: np.ndarray | None = None
        self._current_offset = 0
        self._queue_first_write_ns: int | None = None
        self._device_started_ns: int | None = None
        self._active_turn_id: str | None = None

    async def play(self, audio: AudioBuffer) -> None:
        """Play ``audio`` to completion without blocking the event loop."""
        await asyncio.to_thread(
            self._backend.play,
            audio.samples,
            samplerate=audio.sample_rate,
            blocking=True,
            device=self.output_device,
        )

    async def play_stream(
        self,
        turn_id: str,
        chunks: AsyncIterator[AudioBuffer],
    ) -> None:
        """Queue streamed audio and wait until all queued samples are consumed."""
        iterator = chunks.__aiter__()
        try:
            first = await anext(iterator)
        except StopAsyncIteration:
            return

        self._validate_stream_audio(turn_id, first)
        if self._active_turn_id is not None and self._active_turn_id != turn_id:
            self.cancel_turn(self._active_turn_id)
        await self._ensure_output_stream(first.sample_rate)
        self._active_turn_id = turn_id
        self._queue_first_write_ns = None
        self._device_started_ns = None
        await asyncio.to_thread(self._enqueue, first.samples)

        async for audio in iterator:
            self._validate_stream_audio(turn_id, audio)
            await asyncio.to_thread(self._enqueue, audio.samples)

        await asyncio.to_thread(self._wait_for_queue)

    @property
    def device_started_ns(self) -> int | None:
        """Return the first callback timestamp that copied nonzero audio."""
        return self._device_started_ns

    @property
    def queue_first_write_ns(self) -> int | None:
        """Return the first timestamp that a chunk entered the playback queue."""
        return self._queue_first_write_ns

    async def _ensure_output_stream(self, sample_rate: int) -> None:
        if self._output_stream is not None:
            if self._stream_sample_rate != sample_rate:
                self.close()
            else:
                return

        self._audio_queue = queue.Queue(maxsize=self._queue_size)
        self._stream_sample_rate = sample_rate
        self._output_stream = await asyncio.to_thread(
            self._create_output_stream,
            sample_rate,
        )
        await asyncio.to_thread(self._output_stream.start)

    def _create_output_stream(self, sample_rate: int) -> Any:
        return self._backend.OutputStream(
            samplerate=sample_rate,
            blocksize=0,
            channels=1,
            dtype="float32",
            callback=self._callback,
            device=self.output_device,
        )

    def _enqueue(self, samples: np.ndarray) -> None:
        if self._audio_queue is None:
            raise RuntimeError("streaming playback is not initialized")
        if self._queue_first_write_ns is None:
            self._queue_first_write_ns = self._clock()
        self._audio_queue.put(samples, block=True)

    def _wait_for_queue(self) -> None:
        if self._audio_queue is not None:
            self._audio_queue.join()

    def _callback(
        self,
        output: np.ndarray,
        frames: int,
        _time_info: object,
        _status: object,
    ) -> None:
        output.fill(0.0)
        audio_queue = self._audio_queue
        if audio_queue is None:
            return

        written = 0
        while written < frames:
            if self._current_samples is None:
                try:
                    self._current_samples = audio_queue.get_nowait()
                except queue.Empty:
                    break
                self._current_offset = 0

            samples = self._current_samples
            remaining = samples.size - self._current_offset
            count = min(frames - written, remaining)
            output[written : written + count, 0] = samples[
                self._current_offset : self._current_offset + count
            ]
            written += count
            self._current_offset += count

            if self._current_offset == samples.size:
                self._current_samples = None
                self._current_offset = 0
                audio_queue.task_done()

        if written and self._device_started_ns is None:
            self._device_started_ns = self._clock()

    @staticmethod
    def _validate_stream_audio(turn_id: str, audio: AudioBuffer) -> None:
        if audio.turn_id != turn_id:
            raise ValueError(
                f"stream audio turn_id {audio.turn_id!r} does not match {turn_id!r}"
            )

    def stop(self) -> None:
        """Request immediate playback stop from the active backend."""
        self._active_turn_id = None
        self._drain_queue()
        if self._output_stream is not None:
            stop = getattr(self._output_stream, "abort", None)
            if stop is None:
                stop = getattr(self._output_stream, "stop", None)
            if stop is not None:
                stop()
        self._backend.stop()

    def close(self) -> None:
        """Stop and release a persistent output stream."""
        self.stop()
        if self._output_stream is not None:
            close = getattr(self._output_stream, "close", None)
            if close is not None:
                close()
        self._output_stream = None
        self._stream_sample_rate = None
        self._audio_queue = None
        self._current_samples = None
        self._current_offset = 0
        self._queue_first_write_ns = None

    def cancel_turn(self, turn_id: str) -> None:
        """Cancel and release playback only when ``turn_id`` is active."""
        if self._active_turn_id != turn_id:
            return
        self.close()

    def _drain_queue(self) -> None:
        if self._audio_queue is None:
            return
        while True:
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break
            else:
                self._audio_queue.task_done()
        self._current_samples = None
        self._current_offset = 0
