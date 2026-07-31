"""Cloud text-to-speech backed by Alibaba Cloud CosyVoice."""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Callable, Iterable, Iterator
from time import monotonic_ns
from typing import Any

import numpy as np

from voice_interaction.events import AudioBuffer


_STREAM_END = object()


def _default_synthesizer_factory(**kwargs: object) -> Iterable[Any]:
    """Import the DashScope SDK only when cloud synthesis is requested."""
    from dashscope.audio.http_tts import HttpSpeechSynthesizer

    return HttpSpeechSynthesizer.call(**kwargs)


class DashScopeCosyVoiceTts:
    """Adapt complete and streaming CosyVoice PCM responses."""

    _UNSUPPORTED_TILDE_PATTERN = re.compile(r"[~～]")

    def __init__(
        self,
        api_key: str,
        model: str = "cosyvoice-v3-flash",
        voice: str = "longxiaochun_v3",
        sample_rate: int = 24_000,
        workspace: str | None = None,
        synthesizer_factory: Callable[..., Iterable[Any]] | None = None,
        clock: Callable[[], int] = monotonic_ns,
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("DashScopeCosyVoiceTts requires a nonblank api_key")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("DashScopeCosyVoiceTts requires a nonblank model")
        if not isinstance(voice, str) or not voice.strip():
            raise ValueError("DashScopeCosyVoiceTts requires a nonblank voice")
        if sample_rate <= 0:
            raise ValueError("DashScopeCosyVoiceTts sample_rate must be positive")

        self._api_key = api_key
        self._model = model
        self._voice = voice
        self._sample_rate = sample_rate
        self._workspace = workspace
        self._synthesizer_factory = synthesizer_factory or _default_synthesizer_factory
        self._clock = clock

    async def synthesize(self, turn_id: str, text: str) -> AudioBuffer:
        """Request streaming PCM without blocking the asyncio event loop."""
        normalized_text = self._normalize_text(text)
        if not normalized_text:
            raise ValueError("DashScopeCosyVoiceTts requires nonblank text")
        return await asyncio.to_thread(
            self._synthesize_sync,
            turn_id,
            normalized_text,
        )

    async def stream_synthesize(
        self, turn_id: str, text: str
    ) -> AsyncIterator[AudioBuffer]:
        """Yield each PCM response chunk without waiting for stream completion."""
        normalized_text = self._normalize_text(text)
        if not normalized_text:
            raise ValueError("DashScopeCosyVoiceTts requires nonblank text")

        try:
            results = await asyncio.to_thread(
                self._synthesizer_factory,
                **self._request_kwargs(normalized_text),
            )
            emitted_audio = False
            iterator = iter(results)
            while True:
                result = await asyncio.to_thread(_next_or_end, iterator)
                if result is _STREAM_END:
                    break
                audio = self._audio_buffer_from_result(turn_id, result)
                if audio is None:
                    continue
                emitted_audio = True
                yield audio
            if not emitted_audio:
                raise RuntimeError("CosyVoice returned no audio")
        except RuntimeError:
            raise
        except Exception as error:
            raise RuntimeError(f"CosyVoice synthesis failed: {error}") from error

    @classmethod
    def _normalize_text(cls, text: object) -> str:
        if not isinstance(text, str):
            return ""
        return cls._UNSUPPORTED_TILDE_PATTERN.sub("", text).strip()

    def _synthesize_sync(self, turn_id: str, text: str) -> AudioBuffer:
        try:
            results = self._synthesizer_factory(**self._request_kwargs(text))
            audio_bytes = bytearray()
            for result in results:
                status_code = getattr(result, "status_code", 0)
                if status_code not in (0, 200):
                    detail = getattr(result, "message", "") or getattr(
                        result, "code", ""
                    )
                    suffix = f": {detail}" if detail else ""
                    raise RuntimeError(
                        f"CosyVoice synthesis failed with status {status_code}{suffix}"
                    )
                # DashScope's final SSE event repeats all prior audio and adds a URL.
                if getattr(result, "audio_url", None):
                    continue
                chunk = getattr(result, "audio_data", None)
                if chunk is None:
                    continue
                if not isinstance(chunk, (bytes, bytearray, memoryview)):
                    raise RuntimeError("CosyVoice returned invalid audio data")
                audio_bytes.extend(chunk)
        except RuntimeError:
            raise
        except Exception as error:
            raise RuntimeError(f"CosyVoice synthesis failed: {error}") from error

        if not audio_bytes:
            raise RuntimeError("CosyVoice returned no audio")
        if len(audio_bytes) % 2:
            raise RuntimeError("CosyVoice returned incomplete PCM audio")

        samples = np.frombuffer(bytes(audio_bytes), dtype="<i2").astype(
            np.float32
        ) / 32_768.0
        return AudioBuffer(
            turn_id=turn_id,
            samples=np.ascontiguousarray(samples),
            sample_rate=self._sample_rate,
            generated_ns=self._clock(),
        )

    def _request_kwargs(self, text: str) -> dict[str, object]:
        return {
            "model": self._model,
            "text": text,
            "voice": self._voice,
            "audio_format": "pcm",
            "sample_rate": self._sample_rate,
            "stream": True,
            "workspace": self._workspace,
            "api_key": self._api_key,
        }

    def _audio_buffer_from_result(
        self, turn_id: str, result: Any
    ) -> AudioBuffer | None:
        status_code = getattr(result, "status_code", 0)
        if status_code not in (0, 200):
            detail = getattr(result, "message", "") or getattr(result, "code", "")
            suffix = f": {detail}" if detail else ""
            raise RuntimeError(
                f"CosyVoice synthesis failed with status {status_code}{suffix}"
            )
        if getattr(result, "audio_url", None):
            return None
        chunk = getattr(result, "audio_data", None)
        if chunk is None:
            return None
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            raise RuntimeError("CosyVoice returned invalid audio data")
        audio_bytes = bytes(chunk)
        if not audio_bytes:
            return None
        if len(audio_bytes) % 2:
            raise RuntimeError("CosyVoice returned incomplete PCM audio")
        samples = np.frombuffer(audio_bytes, dtype="<i2").astype(np.float32) / 32_768.0
        return AudioBuffer(
            turn_id=turn_id,
            samples=np.ascontiguousarray(samples),
            sample_rate=self._sample_rate,
            generated_ns=self._clock(),
        )


def _next_or_end(iterator: Iterator[Any]) -> Any:
    try:
        return next(iterator)
    except StopIteration:
        return _STREAM_END
