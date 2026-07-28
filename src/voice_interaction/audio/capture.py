"""Fixed-size microphone frame capture for the local MVP."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator

import numpy as np
import sounddevice as sd

from voice_interaction.events import AudioFrame


class MicrophoneCapture:
    """Read one mono microphone frame at a time from an input device."""

    def __init__(
        self,
        sample_rate: int,
        frame_samples: int,
        input_device: int | str | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self.input_device = input_device

    async def frames(self) -> AsyncIterator[AudioFrame]:
        """Yield sequential, copied frames until the caller closes the iterator."""
        sequence = 0
        with sd.InputStream(
            samplerate=self.sample_rate,
            blocksize=self.frame_samples,
            device=self.input_device,
            channels=1,
            dtype="float32",
        ) as stream:
            while True:
                samples, overflowed = await asyncio.to_thread(
                    stream.read, self.frame_samples
                )
                if overflowed:
                    raise RuntimeError("microphone input overflowed")

                yield AudioFrame(
                    samples=np.asarray(samples, dtype=np.float32).reshape(-1).copy(),
                    sample_rate=self.sample_rate,
                    captured_ns=time.monotonic_ns(),
                    sequence=sequence,
                )
                sequence += 1
