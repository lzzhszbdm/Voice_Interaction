"""Cloud text-to-speech backed by the Microsoft Edge TTS service."""

from __future__ import annotations

import io
from collections.abc import AsyncIterator, Callable
from time import monotonic_ns
from typing import Any

import numpy as np
import soundfile as sf

from voice_interaction.events import AudioBuffer


def _default_communicator_factory(**kwargs: object) -> Any:
    """Import edge-tts only when synthesis is requested."""
    import edge_tts

    return edge_tts.Communicate(**kwargs)


class EdgeTts:
    """Synthesize complete utterances from Edge TTS's streamed MP3 response."""

    def __init__(
        self,
        voice: str = "zh-CN-XiaoxiaoNeural",
        speed: float = 1.0,
        communicator_factory: Callable[..., Any] | None = None,
        clock: Callable[[], int] = monotonic_ns,
    ) -> None:
        if not 0.5 <= speed <= 2.0:
            raise ValueError("EdgeTts speed must be between 0.5 and 2.0")
        self._voice = voice
        self._speed = speed
        self._communicator_factory = (
            communicator_factory or _default_communicator_factory
        )
        self._clock = clock

    async def synthesize(self, turn_id: str, text: str) -> AudioBuffer:
        """Collect Edge TTS audio chunks and return decoded mono PCM."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("EdgeTts requires nonblank text")

        rate = f"{round((self._speed - 1.0) * 100):+d}%"
        try:
            communicate = self._communicator_factory(
                text=text,
                voice=self._voice,
                rate=rate,
            )
        except Exception as error:
            raise RuntimeError(f"Edge TTS synthesis failed: {error}") from error
        audio_bytes = bytearray()
        try:
            async for chunk in self._audio_chunks(communicate):
                data = chunk.get("data")
                if not isinstance(data, (bytes, bytearray, memoryview)):
                    raise RuntimeError("Edge TTS returned invalid audio data")
                audio_bytes.extend(data)
        except RuntimeError:
            raise
        except Exception as error:
            raise RuntimeError(f"Edge TTS synthesis failed: {error}") from error

        if not audio_bytes:
            raise RuntimeError("Edge TTS returned no audio")

        try:
            samples, sample_rate = sf.read(
                io.BytesIO(audio_bytes),
                dtype="float32",
                always_2d=True,
            )
        except (OSError, RuntimeError, ValueError) as error:
            raise RuntimeError("Edge TTS returned unreadable audio") from error

        mono_samples = np.ascontiguousarray(
            samples.mean(axis=1, dtype=np.float32),
        )
        return AudioBuffer(
            turn_id=turn_id,
            samples=mono_samples,
            sample_rate=sample_rate,
            generated_ns=self._clock(),
        )

    @staticmethod
    async def _audio_chunks(communicate: Any) -> AsyncIterator[dict[str, Any]]:
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                yield chunk
