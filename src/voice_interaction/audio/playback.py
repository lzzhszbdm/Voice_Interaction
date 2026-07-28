"""Speaker playback adapter for the local MVP."""

from __future__ import annotations

import asyncio
from typing import Any

import sounddevice as sd

from voice_interaction.events import AudioBuffer


class Playback:
    """Play complete audio buffers through one selected output device."""

    def __init__(self, output_device: int | str | None = None, backend: Any = sd) -> None:
        self.output_device = output_device
        self._backend = backend

    async def play(self, audio: AudioBuffer) -> None:
        """Play ``audio`` to completion without blocking the event loop."""
        await asyncio.to_thread(
            self._backend.play,
            audio.samples,
            samplerate=audio.sample_rate,
            blocking=True,
            device=self.output_device,
        )

    def stop(self) -> None:
        """Request immediate playback stop from the active backend."""
        self._backend.stop()
