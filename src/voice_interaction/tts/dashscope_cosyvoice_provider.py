"""Cloud text-to-speech backed by Alibaba Cloud CosyVoice."""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import re
from collections.abc import AsyncIterator, Callable, Iterable, Iterator
from time import monotonic_ns
from typing import Any

import httpx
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
        http_client_factory: Callable[[], Any] | None = None,
        prewarm_enabled: bool = False,
        prewarm_text: str = "好的。",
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
        self._synthesizer_factory = synthesizer_factory
        self._http_client_factory = http_client_factory or httpx.AsyncClient
        self._http_client: Any | None = None
        self._prewarm_enabled = prewarm_enabled
        self._prewarm_text = self._normalize_text(prewarm_text)
        self._prewarmed = False
        self._clock = clock

    async def synthesize(self, turn_id: str, text: str) -> AudioBuffer:
        """Request streaming PCM without blocking the asyncio event loop."""
        normalized_text = self._normalize_text(text)
        if not normalized_text:
            raise ValueError("DashScopeCosyVoiceTts requires nonblank text")
        if self._synthesizer_factory is not None:
            return await asyncio.to_thread(
                self._synthesize_sync,
                turn_id,
                normalized_text,
            )

        chunks = [
            chunk
            async for chunk in self.stream_synthesize(turn_id, normalized_text)
        ]
        if not chunks:
            raise RuntimeError("CosyVoice returned no audio")
        samples = np.concatenate([chunk.samples for chunk in chunks])
        return AudioBuffer(
            turn_id=turn_id,
            samples=np.ascontiguousarray(samples),
            sample_rate=self._sample_rate,
            generated_ns=self._clock(),
        )

    async def warmup(self) -> bool:
        """Warm the persistent cloud connection before the first user turn."""
        if (
            not self._prewarm_enabled
            or self._prewarmed
            or self._synthesizer_factory is not None
            or not self._prewarm_text
        ):
            return False
        try:
            async for _ in self._stream_http("tts-prewarm", self._prewarm_text):
                pass
        except Exception:
            await self._close_http_client()
            return False
        self._prewarmed = True
        return True

    async def aclose(self) -> None:
        """Close the reusable HTTP client owned by this provider."""
        await self._close_http_client()

    async def stream_synthesize(
        self, turn_id: str, text: str
    ) -> AsyncIterator[AudioBuffer]:
        """Yield each PCM response chunk without waiting for stream completion."""
        normalized_text = self._normalize_text(text)
        if not normalized_text:
            raise ValueError("DashScopeCosyVoiceTts requires nonblank text")

        if self._synthesizer_factory is not None:
            async for audio in self._stream_with_factory(
                turn_id,
                normalized_text,
                self._synthesizer_factory,
            ):
                yield audio
            return

        try:
            async for audio in self._stream_http(turn_id, normalized_text):
                yield audio
        except Exception as http_error:
            # Keep the SDK path available for transient HTTP transport failures.
            await self._close_http_client()
            try:
                async for audio in self._stream_with_factory(
                    turn_id,
                    normalized_text,
                    _default_synthesizer_factory,
                ):
                    yield audio
            except Exception as sdk_error:
                raise RuntimeError(
                    f"CosyVoice synthesis failed: {http_error}"
                ) from sdk_error

    @classmethod
    def _normalize_text(cls, text: object) -> str:
        if not isinstance(text, str):
            return ""
        return cls._UNSUPPORTED_TILDE_PATTERN.sub("", text).strip()

    def _synthesize_sync(self, turn_id: str, text: str) -> AudioBuffer:
        try:
            if self._synthesizer_factory is None:
                raise RuntimeError("synchronous SDK transport is not configured")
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

    async def _stream_with_factory(
        self,
        turn_id: str,
        text: str,
        factory: Callable[..., Iterable[Any]],
    ) -> AsyncIterator[AudioBuffer]:
        try:
            results = await asyncio.to_thread(
                factory,
                **self._request_kwargs(text),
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

    async def _stream_http(
        self,
        turn_id: str,
        text: str,
    ) -> AsyncIterator[AudioBuffer]:
        client = await self._get_http_client()
        emitted_audio = False
        try:
            async with client.stream(
                "POST",
                self._http_url(),
                headers=self._http_headers(),
                json=self._http_body(text),
                timeout=httpx.Timeout(30.0, connect=10.0),
            ) as response:
                if response.status_code != 200:
                    detail = (await response.aread()).decode(
                        "utf-8", errors="replace"
                    )
                    raise RuntimeError(
                        f"CosyVoice HTTP request failed with status "
                        f"{response.status_code}: {detail[:300]}"
                    )
                async for line in response.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    payload = line[len("data:") :].strip()
                    if not payload or payload == "[DONE]":
                        continue
                    try:
                        message = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    output = message.get("output") or {}
                    encoded_audio = (output.get("audio") or {}).get("data")
                    if not encoded_audio:
                        continue
                    audio_bytes = base64.b64decode(encoded_audio)
                    audio = self._audio_buffer_from_bytes(turn_id, audio_bytes)
                    emitted_audio = True
                    yield audio
            if not emitted_audio:
                raise RuntimeError("CosyVoice returned no audio")
        except RuntimeError:
            raise
        except Exception as error:
            raise RuntimeError(f"CosyVoice HTTP synthesis failed: {error}") from error

    async def _get_http_client(self) -> Any:
        if self._http_client is None:
            self._http_client = self._http_client_factory()
        return self._http_client

    async def _close_http_client(self) -> None:
        client = self._http_client
        self._http_client = None
        if client is None:
            return
        close = getattr(client, "aclose", None)
        if not callable(close):
            return
        result = close()
        if inspect.isawaitable(result):
            await result

    def _http_url(self) -> str:
        import dashscope

        return (
            dashscope.base_http_api_url.rstrip("/")
            + "/services/audio/tts/SpeechSynthesizer"
        )

    def _http_headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "text/event-stream",
            "Content-Type": "application/json; charset=utf-8",
            "X-DashScope-SSE": "enable",
            "X-Accel-Buffering": "no",
        }
        if self._workspace:
            headers["X-DashScope-Workspace"] = self._workspace
        return headers

    def _http_body(self, text: str) -> dict[str, object]:
        return {
            "model": self._model,
            "input": {
                "text": text,
                "voice": self._voice,
                "format": "pcm",
                "sample_rate": self._sample_rate,
            },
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
        return self._audio_buffer_from_bytes(turn_id, audio_bytes)

    def _audio_buffer_from_bytes(
        self, turn_id: str, audio_bytes: bytes
    ) -> AudioBuffer | None:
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
