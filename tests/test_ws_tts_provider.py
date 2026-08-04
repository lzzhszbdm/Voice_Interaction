"""Unit tests for the CosyVoice WebSocket streaming TTS provider."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Fake DashScope WebSocket SpeechSynthesizer
# ---------------------------------------------------------------------------

class FakeResultCallback:
    def on_open(self) -> None:
        pass

    def on_complete(self) -> None:
        pass

    def on_error(self, message: str) -> None:
        pass

    def on_close(self) -> None:
        pass

    def on_event(self, message: str) -> None:
        pass

    def on_data(self, data: bytes) -> None:
        pass


class FakeSpeechSynthesizer:
    """Simulates the DashScope SpeechSynthesizer WebSocket behaviour.

    ``call(text)`` delivers audio chunks through ``callback.on_data`` in the
    calling thread, mimicking the real SDK's daemon-thread delivery.
    """

    def __init__(
        self,
        audio_chunks: list[bytes] | None = None,
        connect_delay: float = 0.0,
        call_delay: float = 0.0,
        call_error: Exception | None = None,
        model: str = "",
        voice: str = "",
        format: Any = None,
        callback: Any = None,
        workspace: str | None = None,
    ) -> None:
        self.model = model
        self.voice = voice
        self.format = format
        self.callback: Any = callback or FakeResultCallback()
        self.workspace = workspace
        self._audio_chunks = audio_chunks or []
        self._connect_delay = connect_delay
        self._call_delay = call_delay
        self._call_error = call_error
        self._close_ws_after_use = False

        self._connect_called = False
        self._close_called = False
        self._call_count = 0
        self._cancel_count = 0
        self._reset_count = 0
        self.last_response: Any = None

    def connect(self, timeout_seconds: int = 5) -> None:
        self._connect_called = True
        if self._connect_delay > 0:
            threading.Event().wait(self._connect_delay)

    def call(self, text: str, timeout_millis: int | None = None) -> None:
        self._call_count += 1
        if self._call_delay > 0:
            threading.Event().wait(self._call_delay)
        if self._call_error is not None:
            raise self._call_error
        if self.callback:
            self.callback.on_open()
            for chunk in self._audio_chunks:
                self.callback.on_data(chunk)
            self.callback.on_complete()
            self.callback.on_close()

    def streaming_cancel(self, complete_timeout_millis: int = 10_000) -> None:
        self._cancel_count += 1
        if self.callback:
            self.callback.on_close()

    def close(self) -> None:
        self._close_called = True

    def get_last_request_id(self) -> str:
        return "fake-request-id"

    def get_first_package_delay(self) -> float:
        return 100.0

    # Name-mangled reset for inter-call state reuse.
    def _SpeechSynthesizer__reset(self) -> None:  # type: ignore[name-defined]
        self._reset_count += 1


class PrivateConnectOnlyFake(FakeSpeechSynthesizer):
    connect = None

    def _SpeechSynthesizer__connect(self, timeout_seconds: int = 5) -> None:
        self._private_connect_called = timeout_seconds


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pcm_bytes(*values: int) -> bytes:
    return np.array(values, dtype="<i2").tobytes()


def _install_fake_synthesizer(
    monkeypatch: pytest.MonkeyPatch,
    fake_synth: FakeSpeechSynthesizer,
) -> None:
    """Patch ``dashscope.audio.tts_v2.SpeechSynthesizer`` to return *fake_synth*
    while wiring up the provider-created ``_BridgeCallback``."""

    import dashscope.audio.tts_v2 as tts_v2_module

    def factory(**kwargs: object) -> FakeSpeechSynthesizer:
        callback = kwargs.get("callback")
        if callback is not None:
            fake_synth.callback = callback
        return fake_synth

    monkeypatch.setattr(tts_v2_module, "SpeechSynthesizer", factory)


def _make_http_fallback_factory() -> Any:
    """Return a factory that builds a fake HTTP-based fallback provider."""
    from voice_interaction.tts.dashscope_cosyvoice_provider import (
        DashScopeCosyVoiceTts,
    )

    pcm = _pcm_bytes(0, 16384)

    class FakeHttpClient:
        def __init__(self) -> None:
            self.requests: list[dict[str, object]] = []

        def stream(self, method: str, url: str, **kwargs: object) -> Any:
            import base64
            import json

            self.requests.append({"method": method, "url": url, **kwargs})
            encoded = base64.b64encode(pcm).decode("ascii")
            lines = [
                "data: "
                + json.dumps({"output": {"audio": {"data": encoded}}}),
            ]

            class FakeResponse:
                status_code = 200

                async def __aenter__(self) -> "FakeResponse":
                    return self

                async def __aexit__(self, *_: object) -> None:
                    pass

                @staticmethod
                async def aread() -> bytes:
                    return b""

                async def aiter_lines(self):
                    for line in lines:
                        yield line

            return FakeResponse()

        async def aclose(self) -> None:
            pass

    return lambda: DashScopeCosyVoiceTts(
        api_key="fallback-key",
        http_client_factory=FakeHttpClient,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


async def test_stream_synthesize_yields_pcm_chunks_through_websocket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_interaction.tts.dashscope_cosyvoice_ws_provider import (
        DashScopeCosyVoiceWsTts,
    )

    pcm1 = _pcm_bytes(0, 16384)  # -> [0.0, 0.5]
    pcm2 = _pcm_bytes(-16384, 32767)  # -> [-0.5, ~1.0]
    fake = FakeSpeechSynthesizer(audio_chunks=[pcm1, pcm2])
    _install_fake_synthesizer(monkeypatch, fake)

    provider = DashScopeCosyVoiceWsTts(api_key="secret", clock=lambda: 789)
    chunks = [c async for c in provider.stream_synthesize("turn-ws", "你好")]

    assert fake._call_count == 1
    assert len(chunks) == 2
    assert [c.turn_id for c in chunks] == ["turn-ws", "turn-ws"]
    assert [c.generated_ns for c in chunks] == [789, 789]
    np.testing.assert_allclose(
        chunks[0].samples, np.array([0.0, 0.5], dtype=np.float32)
    )
    np.testing.assert_allclose(
        chunks[1].samples,
        np.array([-0.5, 32767 / 32768], dtype=np.float32),
    )


async def test_configured_api_key_is_applied_to_dashscope_sdk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import dashscope

    from voice_interaction.tts.dashscope_cosyvoice_ws_provider import (
        DashScopeCosyVoiceWsTts,
    )

    fake = FakeSpeechSynthesizer(audio_chunks=[_pcm_bytes(0, 16384)])
    _install_fake_synthesizer(monkeypatch, fake)
    monkeypatch.setattr(dashscope, "api_key", None)

    provider = DashScopeCosyVoiceWsTts(api_key="configured-key")
    _chunks = [c async for c in provider.stream_synthesize("turn-key", "浣犲ソ")]

    assert dashscope.api_key == "configured-key"


async def test_synthesize_aggregates_all_websocket_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_interaction.tts.dashscope_cosyvoice_ws_provider import (
        DashScopeCosyVoiceWsTts,
    )

    pcm1 = _pcm_bytes(0, 16384)
    pcm2 = _pcm_bytes(-16384, 32767)
    fake = FakeSpeechSynthesizer(audio_chunks=[pcm1, pcm2])
    _install_fake_synthesizer(monkeypatch, fake)

    provider = DashScopeCosyVoiceWsTts(api_key="secret", clock=lambda: 456)
    audio = await provider.synthesize("turn-agg", "你好")

    assert audio.turn_id == "turn-agg"
    assert audio.sample_rate == 24_000
    assert audio.generated_ns == 456
    np.testing.assert_allclose(
        audio.samples,
        np.array([0.0, 0.5, -0.5, 32767 / 32768], dtype=np.float32),
    )


async def test_rejects_blank_text_before_starting_synthesis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_interaction.tts.dashscope_cosyvoice_ws_provider import (
        DashScopeCosyVoiceWsTts,
    )

    fake = FakeSpeechSynthesizer()
    _install_fake_synthesizer(monkeypatch, fake)

    provider = DashScopeCosyVoiceWsTts(api_key="secret")
    with pytest.raises(ValueError, match="nonblank text"):
        await provider.synthesize("turn-empty", "  ")
    assert fake._call_count == 0


async def test_reports_missing_audio_from_websocket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_interaction.tts.dashscope_cosyvoice_ws_provider import (
        DashScopeCosyVoiceWsTts,
    )

    fake = FakeSpeechSynthesizer(audio_chunks=[])  # No audio delivered
    _install_fake_synthesizer(monkeypatch, fake)

    provider = DashScopeCosyVoiceWsTts(api_key="secret")
    with pytest.raises(RuntimeError, match="no audio"):
        await provider.synthesize("turn-no-audio", "你好")


async def test_warmup_pre_connects_websocket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_interaction.tts.dashscope_cosyvoice_ws_provider import (
        DashScopeCosyVoiceWsTts,
    )

    fake = FakeSpeechSynthesizer()
    _install_fake_synthesizer(monkeypatch, fake)

    provider = DashScopeCosyVoiceWsTts(api_key="secret", prewarm_enabled=True)
    assert await provider.warmup() is True
    assert fake._connect_called is True
    # Second warmup is a no-op.
    assert await provider.warmup() is False


async def test_warmup_does_nothing_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_interaction.tts.dashscope_cosyvoice_ws_provider import (
        DashScopeCosyVoiceWsTts,
    )

    fake = FakeSpeechSynthesizer()
    _install_fake_synthesizer(monkeypatch, fake)

    provider = DashScopeCosyVoiceWsTts(api_key="secret", prewarm_enabled=False)
    assert await provider.warmup() is False
    assert fake._connect_called is False


async def test_warmup_supports_dashscope_private_connect_method(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_interaction.tts.dashscope_cosyvoice_ws_provider import (
        DashScopeCosyVoiceWsTts,
    )

    fake = PrivateConnectOnlyFake()
    fake._private_connect_called = None
    _install_fake_synthesizer(monkeypatch, fake)

    provider = DashScopeCosyVoiceWsTts(api_key="secret", prewarm_enabled=True)

    assert await provider.warmup() is True
    assert fake._private_connect_called == 5


async def test_aclose_shuts_down_websocket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_interaction.tts.dashscope_cosyvoice_ws_provider import (
        DashScopeCosyVoiceWsTts,
    )

    fake = FakeSpeechSynthesizer(audio_chunks=[_pcm_bytes(0, 16384)])
    _install_fake_synthesizer(monkeypatch, fake)

    provider = DashScopeCosyVoiceWsTts(api_key="secret")
    # Trigger synthesis to create the synthesizer, then close.
    _chunks = [c async for c in provider.stream_synthesize("turn-1", "你好")]
    await provider.aclose()
    assert fake._close_called is True
    assert provider._synthesizer is None


async def test_resets_synthesizer_between_calls_for_connection_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_interaction.tts.dashscope_cosyvoice_ws_provider import (
        DashScopeCosyVoiceWsTts,
    )

    pcm = _pcm_bytes(0, 16384)
    fake = FakeSpeechSynthesizer(audio_chunks=[pcm])
    _install_fake_synthesizer(monkeypatch, fake)

    provider = DashScopeCosyVoiceWsTts(api_key="secret")
    _chunks1 = [c async for c in provider.stream_synthesize("turn-1", "第一句")]
    assert fake._call_count == 1
    assert fake._reset_count >= 1

    _chunks2 = [c async for c in provider.stream_synthesize("turn-2", "第二句")]
    assert fake._call_count == 2
    assert fake._reset_count >= 2


async def test_falls_back_to_http_when_websocket_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_interaction.tts.dashscope_cosyvoice_ws_provider import (
        DashScopeCosyVoiceWsTts,
    )

    fake = FakeSpeechSynthesizer(
        call_error=ConnectionError("WS connection refused")
    )
    _install_fake_synthesizer(monkeypatch, fake)

    provider = DashScopeCosyVoiceWsTts(
        api_key="secret",
        fallback_factory=_make_http_fallback_factory(),
    )
    audio = await provider.synthesize("turn-fallback", "你好")
    assert audio.turn_id == "turn-fallback"
    assert audio.samples.size > 0


async def test_barge_in_cancels_active_synthesis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the consuming task is cancelled, streaming_cancel must be called."""
    from voice_interaction.tts.dashscope_cosyvoice_ws_provider import (
        DashScopeCosyVoiceWsTts,
    )

    fake = FakeSpeechSynthesizer(
        audio_chunks=[_pcm_bytes(0, 16384)],
        call_delay=10.0,  # Simulate long-running synthesis
    )
    _install_fake_synthesizer(monkeypatch, fake)

    provider = DashScopeCosyVoiceWsTts(api_key="secret")

    async def consume() -> None:
        async for _chunk in provider.stream_synthesize("turn-cancel", "你好"):
            pass

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.05)  # Let synthesis thread start
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass

    await asyncio.sleep(0.1)  # Let cleanup complete
    assert fake._cancel_count >= 1
