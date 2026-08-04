"""CosyVoice TTS provider backed by DashScope WebSocket bidirectional streaming.

This provider replaces the HTTP SSE transport with a persistent WebSocket
connection, delivering lower first-packet latency through connection reuse.

Architecture
------------
DashScope's ``SpeechSynthesizer`` SDK runs a synchronous ``websocket-client``
connection in a background daemon thread.  Audio chunks arrive via the
``ResultCallback.on_data`` callback on that thread.  This provider bridges
those callbacks into asyncio through a thread-safe queue so the existing
``TtsProvider`` protocol stays async-native.

Key differences from the HTTP SSE path
--------------------------------------
- Single long-lived WebSocket per provider instance (no per-request TLS
  handshake).
- Server pushes PCM binary frames; no base64 SSE parsing needed.
- ``streaming_cancel`` maps naturally to barge-in (cancel directive over
  the same connection, no new connection needed).
- Automatic fallback to the HTTP SSE ``DashScopeCosyVoiceTts`` if the
  WebSocket transport cannot be established.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from time import monotonic_ns
from typing import Any

import numpy as np

from voice_interaction.events import AudioBuffer

logger = logging.getLogger(__name__)

_STREAM_END = object()


def _pcm_format_for_sample_rate(sample_rate: int) -> Any:
    from dashscope.audio.tts_v2 import AudioFormat

    mapping: dict[int, Any] = {
        8_000: AudioFormat.PCM_8000HZ_MONO_16BIT,
        16_000: AudioFormat.PCM_16000HZ_MONO_16BIT,
        22_050: AudioFormat.PCM_22050HZ_MONO_16BIT,
        24_000: AudioFormat.PCM_24000HZ_MONO_16BIT,
        44_100: AudioFormat.PCM_44100HZ_MONO_16BIT,
        48_000: AudioFormat.PCM_48000HZ_MONO_16BIT,
    }
    fmt = mapping.get(sample_rate)
    if fmt is not None:
        return fmt
    raise ValueError(f"Unsupported CosyVoice WebSocket sample rate: {sample_rate}")


class DashScopeCosyVoiceWsTts:
    """Adapt CosyVoice WebSocket streaming PCM responses."""

    _UNSUPPORTED_TILDE_PATTERN = __import__("re").compile(r"[~～]")

    def __init__(
        self,
        api_key: str,
        model: str = "cosyvoice-v3-flash",
        voice: str = "longxiaochun_v3",
        sample_rate: int = 24_000,
        workspace: str | None = None,
        prewarm_enabled: bool = True,
        prewarm_text: str = "好的。",
        clock: Callable[[], int] = monotonic_ns,
        # Fallback HTTP provider factory (lazy-imported).
        fallback_factory: Callable[[], Any] | None = None,
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("DashScopeCosyVoiceWsTts requires a nonblank api_key")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("DashScopeCosyVoiceWsTts requires a nonblank model")
        if not isinstance(voice, str) or not voice.strip():
            raise ValueError("DashScopeCosyVoiceWsTts requires a nonblank voice")
        if sample_rate <= 0:
            raise ValueError("DashScopeCosyVoiceWsTts sample_rate must be positive")

        self._api_key = api_key
        self._model = model
        self._voice = voice
        self._sample_rate = sample_rate
        self._workspace = workspace
        self._audio_format = _pcm_format_for_sample_rate(sample_rate)
        self._prewarm_enabled = prewarm_enabled
        self._prewarm_text = self._normalize_text(prewarm_text)
        self._clock = clock
        self._fallback_factory = fallback_factory

        # Mutable state protected by GIL (single-threaded asyncio event loop).
        self._synthesizer: Any = None
        self._ws_connected: bool = False
        self._current_queue: asyncio.Queue[object] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    # -- TtsProvider protocol ------------------------------------------------

    async def synthesize(self, turn_id: str, text: str) -> AudioBuffer:
        normalized = self._normalize_text(text)
        if not normalized:
            raise ValueError("DashScopeCosyVoiceWsTts requires nonblank text")

        try:
            chunks = [
                chunk async for chunk in self.stream_synthesize(turn_id, normalized)
            ]
        except Exception:
            fallback = await self._try_fallback()
            if fallback is not None:
                return await fallback.synthesize(turn_id, text)
            raise

        if not chunks:
            raise RuntimeError("CosyVoice WebSocket returned no audio")
        samples = np.concatenate([chunk.samples for chunk in chunks])
        return AudioBuffer(
            turn_id=turn_id,
            samples=np.ascontiguousarray(samples),
            sample_rate=self._sample_rate,
            generated_ns=self._clock(),
        )

    async def stream_synthesize(
        self, turn_id: str, text: str
    ) -> AsyncIterator[AudioBuffer]:
        normalized = self._normalize_text(text)
        if not normalized:
            raise ValueError("DashScopeCosyVoiceWsTts requires nonblank text")

        try:
            async for chunk in self._stream_ws(turn_id, normalized):
                yield chunk
        except Exception:
            fallback = await self._try_fallback()
            if fallback is not None:
                async for chunk in fallback.stream_synthesize(turn_id, text):
                    yield chunk
                return
            raise

    async def warmup(self) -> bool:
        if not self._prewarm_enabled or self._ws_connected:
            return False
        try:
            synth = self._ensure_synthesizer()
            # Pre-establish WebSocket connection (5 s timeout).
            connect = getattr(synth, "connect", None)
            if not callable(connect):
                connect = getattr(synth, "_SpeechSynthesizer__connect", None)
            if not callable(connect):
                raise RuntimeError(
                    "DashScope SpeechSynthesizer does not expose a WebSocket connect method"
                )
            await asyncio.to_thread(connect, 5)
            self._ws_connected = True
            return True
        except Exception:
            await self._teardown_synthesizer()
            return False

    async def aclose(self) -> None:
        await self._teardown_synthesizer()

    # -- Internal: WebSocket streaming ---------------------------------------

    async def _stream_ws(
        self, turn_id: str, text: str
    ) -> AsyncIterator[AudioBuffer]:
        synth = self._ensure_synthesizer()
        self._loop = asyncio.get_running_loop()

        queue: asyncio.Queue[object] = asyncio.Queue(maxsize=64)
        self._current_queue = queue

        def run_synthesis() -> None:
            try:
                synth.call(text)
            except Exception as exc:
                self._loop.call_soon_threadsafe(queue.put_nowait, exc)

        synth_future = asyncio.ensure_future(
            asyncio.to_thread(run_synthesis)
        )

        try:
            emitted = False
            while True:
                item = await queue.get()
                if item is _STREAM_END:
                    break
                if isinstance(item, BaseException):
                    raise RuntimeError(
                        f"CosyVoice WebSocket synthesis failed: {item}"
                    ) from item
                if isinstance(item, (bytes, bytearray, memoryview)):
                    audio = self._pcm_bytes_to_buffer(turn_id, bytes(item))
                    emitted = True
                    yield audio
            if not emitted:
                raise RuntimeError("CosyVoice WebSocket returned no audio")
        finally:
            self._current_queue = None
            if not synth_future.done():
                # Generator was closed early (barge-in).
                try:
                    await asyncio.to_thread(synth.streaming_cancel, 5_000)
                except Exception:
                    pass
                try:
                    await synth_future
                except Exception:
                    pass
            # Reset internal state so the synthesizer can be reused on the
            # same WebSocket connection for the next turn.
            try:
                await asyncio.to_thread(synth._SpeechSynthesizer__reset)
            except Exception:
                pass

    # -- Callbacks (called from WebSocket daemon thread) ---------------------

    def _on_data(self, data: bytes) -> None:
        q = self._current_queue
        loop = self._loop
        if q is not None and loop is not None:
            try:
                loop.call_soon_threadsafe(q.put_nowait, data)
            except asyncio.QueueFull:
                logger.warning("CosyVoice WebSocket audio queue full, dropping chunk")

    def _on_complete(self) -> None:
        q = self._current_queue
        loop = self._loop
        if q is not None and loop is not None:
            loop.call_soon_threadsafe(q.put_nowait, _STREAM_END)

    def _on_error(self, message: str) -> None:
        q = self._current_queue
        loop = self._loop
        if q is not None and loop is not None:
            loop.call_soon_threadsafe(q.put_nowait, RuntimeError(message))

    # -- Internal helpers ----------------------------------------------------

    def _ensure_synthesizer(self) -> Any:
        if self._synthesizer is not None:
            return self._synthesizer

        import dashscope
        from dashscope.audio.tts_v2 import ResultCallback, SpeechSynthesizer

        # The installed tts_v2 SDK reads the key from this module global;
        # unlike the HTTP adapter, SpeechSynthesizer has no api_key argument.
        dashscope.api_key = self._api_key
        provider = self  # Capture for nested class.

        class _BridgeCallback(ResultCallback):
            def on_data(self_, data: bytes) -> None:
                provider._on_data(data)

            def on_complete(self_) -> None:
                provider._on_complete()

            def on_error(self_, message: str) -> None:
                provider._on_error(message)

        synth = SpeechSynthesizer(
            model=self._model,
            voice=self._voice,
            format=self._audio_format,
            callback=_BridgeCallback(),
            workspace=self._workspace,
        )
        # Keep WebSocket open across turns for connection reuse.
        synth._close_ws_after_use = False
        self._synthesizer = synth
        return synth

    async def _teardown_synthesizer(self) -> None:
        synth = self._synthesizer
        self._synthesizer = None
        self._ws_connected = False
        if synth is None:
            return
        try:
            await asyncio.to_thread(synth.close)
        except Exception:
            logger.debug("Failed to close CosyVoice WebSocket synthesizer", exc_info=True)

    async def _try_fallback(self) -> Any | None:
        """Return an HTTP-based fallback provider, or None if unavailable."""
        await self._teardown_synthesizer()
        if self._fallback_factory is None:
            return None
        try:
            fallback = self._fallback_factory()
            warmup = getattr(fallback, "warmup", None)
            if callable(warmup):
                result = warmup()
                if asyncio.iscoroutine(result):
                    await result
            return fallback
        except Exception:
            return None

    # -- Static helpers ------------------------------------------------------

    @classmethod
    def _normalize_text(cls, text: object) -> str:
        if not isinstance(text, str):
            return ""
        return cls._UNSUPPORTED_TILDE_PATTERN.sub("", text).strip()

    def _pcm_bytes_to_buffer(
        self, turn_id: str, audio_bytes: bytes
    ) -> AudioBuffer | None:
        if not audio_bytes:
            return None
        if len(audio_bytes) % 2:
            raise RuntimeError("CosyVoice returned incomplete PCM audio")
        samples = (
            np.frombuffer(audio_bytes, dtype="<i2").astype(np.float32) / 32_768.0
        )
        return AudioBuffer(
            turn_id=turn_id,
            samples=np.ascontiguousarray(samples),
            sample_rate=self._sample_rate,
            generated_ns=self._clock(),
        )
