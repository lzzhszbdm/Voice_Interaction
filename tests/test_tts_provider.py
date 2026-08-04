from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf


class FakeSherpaGeneratedAudio:
    samples = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    sample_rate = 22_050


class FakeSherpaTts:
    def __init__(self) -> None:
        self.calls: list[tuple[str, float, int]] = []

    def generate(
        self, text: str, speed: float, sid: int
    ) -> FakeSherpaGeneratedAudio:
        self.calls.append((text, speed, sid))
        return FakeSherpaGeneratedAudio()


async def test_synthesize_invokes_piper_and_returns_timed_mono_audio(
    tmp_path: Path,
) -> None:
    from voice_interaction.tts.piper_provider import PiperTts

    model_path = tmp_path / "zh.onnx"
    config_path = tmp_path / "zh.onnx.json"
    model_path.write_bytes(b"model")
    config_path.write_text("{}", encoding="utf-8")
    calls: list[tuple[list[str], str]] = []

    def fake_runner(command: list[str], text: str) -> None:
        calls.append((command, text))
        output_path = Path(command[command.index("--output_file") + 1])
        sf.write(
            output_path,
            np.array([[0.25, 0.75], [-0.5, 0.5]], dtype=np.float32),
            22_050,
        )

    provider = PiperTts(
        model_path=model_path,
        config_path=config_path,
        executable="piper-test",
        runner=fake_runner,
        clock=lambda: 123_456,
    )

    audio = await provider.synthesize("turn-tts", "你好，机器人。")

    assert len(calls) == 1
    command, text = calls[0]
    assert command[:6] == [
        "piper-test",
        "--model",
        str(model_path),
        "--config",
        str(config_path),
        "--output_file",
    ]
    assert command[6].endswith("output.wav")
    assert text == "你好，机器人。"
    assert audio.turn_id == "turn-tts"
    assert audio.sample_rate == 22_050
    assert audio.generated_ns == 123_456
    assert audio.samples.dtype == np.float32
    assert audio.samples.ndim == 1
    np.testing.assert_allclose(audio.samples, np.array([0.5, 0.0], dtype=np.float32))


async def test_synthesize_reports_a_missing_model_before_running_piper(
    tmp_path: Path,
) -> None:
    from voice_interaction.tts.piper_provider import PiperTts

    config_path = tmp_path / "zh.onnx.json"
    config_path.write_text("{}", encoding="utf-8")
    called = False

    def fake_runner(command: list[str], text: str) -> None:
        nonlocal called
        called = True

    provider = PiperTts(
        model_path=tmp_path / "missing.onnx",
        config_path=config_path,
        runner=fake_runner,
    )

    with pytest.raises(FileNotFoundError, match="Piper model file does not exist"):
        await provider.synthesize("turn-missing", "你好")

    assert not called


async def test_synthesize_reports_piper_cli_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from voice_interaction.tts import piper_provider

    model_path = tmp_path / "zh.onnx"
    config_path = tmp_path / "zh.onnx.json"
    model_path.write_bytes(b"model")
    config_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        piper_provider.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=2, stderr="bad model"),
    )
    provider = piper_provider.PiperTts(model_path, config_path)

    with pytest.raises(
        RuntimeError,
        match="Piper synthesis failed with exit code 2: bad model",
    ):
        await provider.synthesize("turn-cli-error", "你好")


def test_run_piper_encodes_text_input_as_utf_8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_interaction.tts import piper_provider

    captured: dict[str, object] = {}

    def fake_run(*args: object, **kwargs: object) -> SimpleNamespace:
        captured["command"] = args[0]
        captured.update(kwargs)
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(piper_provider.subprocess, "run", fake_run)

    piper_provider._run_piper(["piper", "--model", "zh.onnx"], "你好，机器人。")

    assert captured["command"] == ["piper", "--model", "zh.onnx"]
    assert captured["input"] == "你好，机器人。"
    assert captured["text"] is True
    assert captured["encoding"] == "utf-8"


def test_run_piper_forces_utf8_for_the_child_stdin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_interaction.tts import piper_provider

    captured: dict[str, object] = {}

    def fake_run(*args: object, **kwargs: object) -> SimpleNamespace:
        captured.update(kwargs)
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(piper_provider.subprocess, "run", fake_run)

    piper_provider._run_piper(["piper"], "你好")

    env = captured["env"]
    assert isinstance(env, dict)
    assert env["PYTHONIOENCODING"] == "utf-8"


class FakeEdgeCommunicate:
    def __init__(self, chunks: list[dict[str, object]], **kwargs: object) -> None:
        self.chunks = chunks
        self.kwargs = kwargs

    def stream(self):
        async def iterator():
            for chunk in self.chunks:
                yield chunk

        return iterator()


async def test_edge_tts_collects_stream_and_returns_mono_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_interaction.tts import edge_tts_provider

    communicate_calls: list[dict[str, object]] = []

    def communicator(**kwargs: object) -> FakeEdgeCommunicate:
        communicate_calls.append(kwargs)
        return FakeEdgeCommunicate(
            [
                {"type": "WordBoundary", "offset": 1},
                {"type": "audio", "data": b"first"},
                {"type": "audio", "data": b"second"},
            ],
            **kwargs,
        )

    read_calls: list[bytes] = []

    def fake_read(source: object, **kwargs: object) -> tuple[np.ndarray, int]:
        read_calls.append(source.read())
        assert kwargs == {"dtype": "float32", "always_2d": True}
        return np.array([[0.25, 0.75], [-0.5, 0.5]], dtype=np.float32), 24_000

    monkeypatch.setattr(edge_tts_provider.sf, "read", fake_read)
    provider = edge_tts_provider.EdgeTts(
        voice="zh-CN-YunxiNeural",
        speed=1.2,
        communicator_factory=communicator,
        clock=lambda: 321,
    )

    audio = await provider.synthesize("turn-edge", "你好，机器人。")

    assert communicate_calls == [
        {"text": "你好，机器人。", "voice": "zh-CN-YunxiNeural", "rate": "+20%"}
    ]
    assert read_calls == [b"firstsecond"]
    assert audio.turn_id == "turn-edge"
    assert audio.sample_rate == 24_000
    assert audio.generated_ns == 321
    np.testing.assert_allclose(audio.samples, np.array([0.5, 0.0], dtype=np.float32))


async def test_edge_tts_rejects_blank_text_and_surfaces_stream_errors() -> None:
    from voice_interaction.tts.edge_tts_provider import EdgeTts

    provider = EdgeTts(communicator_factory=lambda **_: None)

    with pytest.raises(ValueError, match="nonblank text"):
        await provider.synthesize("turn-empty", "  ")

    class FailingCommunicate:
        def stream(self):
            async def iterator():
                raise ConnectionError("offline")
                yield  # pragma: no cover

            return iterator()

    provider = EdgeTts(communicator_factory=lambda **_: FailingCommunicate())

    with pytest.raises(RuntimeError, match="Edge TTS synthesis failed: offline"):
        await provider.synthesize("turn-offline", "你好")


async def test_edge_tts_rejects_a_stream_without_audio() -> None:
    from voice_interaction.tts.edge_tts_provider import EdgeTts

    class EmptyCommunicate:
        def stream(self):
            async def iterator():
                yield {"type": "WordBoundary", "offset": 0}

            return iterator()

    provider = EdgeTts(communicator_factory=lambda **_: EmptyCommunicate())

    with pytest.raises(RuntimeError, match="Edge TTS returned no audio"):
        await provider.synthesize("turn-no-audio", "你好")


async def test_sherpa_onnx_synthesizes_with_configured_model_and_speed(
    tmp_path: Path,
) -> None:
    from voice_interaction.tts.sherpa_onnx_provider import SherpaOnnxTts

    model_path = tmp_path / "vits-zh.onnx"
    tokens_path = tmp_path / "tokens.txt"
    lexicon_path = tmp_path / "lexicon.txt"
    model_path.write_bytes(b"model")
    tokens_path.write_text("tokens", encoding="utf-8")
    lexicon_path.write_text("lexicon", encoding="utf-8")
    (tmp_path / "phontab").write_text("", encoding="utf-8")
    (tmp_path / "phonindex").write_text("", encoding="utf-8")
    (tmp_path / "phondata").write_text("", encoding="utf-8")
    (tmp_path / "intonations").write_text("", encoding="utf-8")
    fake_tts = FakeSherpaTts()
    captured: dict[str, object] = {}

    def factory(config: object) -> FakeSherpaTts:
        captured["config"] = config
        return fake_tts

    provider = SherpaOnnxTts(
        model_path=model_path,
        tokens_path=tokens_path,
        lexicon_path=lexicon_path,
        data_dir=tmp_path,
        num_threads=2,
        speed=1.2,
        speaker_id=10,
        tts_factory=factory,
        clock=lambda: 654,
    )

    audio = await provider.synthesize("turn-sherpa", "你好，机器人。~")

    assert captured["config"] is not None
    assert captured["config"].model.vits.lexicon == str(lexicon_path)
    assert fake_tts.calls == [("你好，机器人。", 1.2, 10)]
    assert audio.turn_id == "turn-sherpa"
    assert audio.sample_rate == 22_050
    assert audio.generated_ns == 654
    np.testing.assert_array_equal(audio.samples, np.array([0.1, -0.2, 0.3], dtype=np.float32))


async def test_sherpa_onnx_returns_empty_audio_for_blank_text(tmp_path: Path) -> None:
    from voice_interaction.tts.sherpa_onnx_provider import SherpaOnnxTts

    provider = SherpaOnnxTts(
        model_path=tmp_path / "vits-zh.onnx",
        tokens_path=tmp_path / "tokens.txt",
        tts_factory=lambda _: pytest.fail("blank text must not load Sherpa"),
        clock=lambda: 987,
    )

    audio = await provider.synthesize("turn-empty", "  ")

    assert audio.turn_id == "turn-empty"
    assert audio.samples.size == 0
    assert audio.sample_rate == 22_050
    assert audio.generated_ns == 987


class FakeCosyVoiceResult:
    def __init__(
        self,
        audio_data: bytes,
        status_code: int = 200,
        audio_url: str | None = None,
    ) -> None:
        self.audio_data = audio_data
        self.status_code = status_code
        self.code = ""
        self.message = ""
        self.audio_url = audio_url


class FakeHttpResponse:
    def __init__(self, lines: list[str], status_code: int = 200) -> None:
        self.lines = lines
        self.status_code = status_code
        self.closed = False

    async def __aenter__(self) -> "FakeHttpResponse":
        return self

    async def __aexit__(self, *_: object) -> None:
        self.closed = True

    async def aiter_lines(self):
        for line in self.lines:
            yield line


class FakeHttpClient:
    def __init__(self, responses: list[FakeHttpResponse]) -> None:
        self.responses = iter(responses)
        self.requests: list[dict[str, object]] = []
        self.closed = False

    def stream(self, method: str, url: str, **kwargs: object) -> FakeHttpResponse:
        self.requests.append({"method": method, "url": url, **kwargs})
        return next(self.responses)

    async def aclose(self) -> None:
        self.closed = True


def cosyvoice_sse_lines(audio: bytes) -> list[str]:
    return [
        "data: "
        + json.dumps(
            {
                "output": {
                    "type": "sentence-end",
                    "audio": {"data": base64.b64encode(audio).decode("ascii")},
                }
            }
        ),
        "data: " + json.dumps({"output": {"finish_reason": "stop"}}),
    ]


async def test_cosyvoice_reuses_http_client_and_streams_pcm() -> None:
    from voice_interaction.tts.dashscope_cosyvoice_provider import DashScopeCosyVoiceTts

    pcm = np.array([0, 16_384], dtype="<i2").tobytes()
    client = FakeHttpClient(
        [FakeHttpResponse(cosyvoice_sse_lines(pcm)), FakeHttpResponse(cosyvoice_sse_lines(pcm))]
    )
    provider = DashScopeCosyVoiceTts(
        api_key="secret",
        http_client_factory=lambda: client,
    )

    chunks = [
        chunk
        async for chunk in provider.stream_synthesize("turn-http", "你好")
    ]
    chunks += [
        chunk
        async for chunk in provider.stream_synthesize("turn-http-2", "你好")
    ]

    assert len(chunks) == 2
    assert len(client.requests) == 2
    assert client.requests[0]["method"] == "POST"
    assert client.requests[0]["headers"]["Authorization"] == "Bearer secret"
    assert client.requests[0]["json"]["input"]["text"] == "你好"
    await provider.aclose()
    assert client.closed is True


async def test_cosyvoice_warmup_runs_once_before_real_request() -> None:
    from voice_interaction.tts.dashscope_cosyvoice_provider import DashScopeCosyVoiceTts

    pcm = np.array([0, 16_384], dtype="<i2").tobytes()
    client = FakeHttpClient(
        [
            FakeHttpResponse(cosyvoice_sse_lines(pcm)),
            FakeHttpResponse(cosyvoice_sse_lines(pcm)),
        ]
    )
    provider = DashScopeCosyVoiceTts(
        api_key="secret",
        http_client_factory=lambda: client,
        prewarm_enabled=True,
        prewarm_text="好的。",
    )

    assert await provider.warmup() is True
    assert await provider.warmup() is False
    [chunk async for chunk in provider.stream_synthesize("turn-http", "你好")]

    assert [request["json"]["input"]["text"] for request in client.requests] == [
        "好的。",
        "你好",
    ]


async def test_cosyvoice_falls_back_to_sdk_after_http_transport_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import voice_interaction.tts.dashscope_cosyvoice_provider as cosyvoice_module

    from voice_interaction.tts.dashscope_cosyvoice_provider import DashScopeCosyVoiceTts

    class FailingHttpClient:
        def stream(self, *_: object, **__: object):
            raise OSError("connection reset")

        async def aclose(self) -> None:
            pass

    pcm = np.array([0, 16_384], dtype="<i2").tobytes()
    fallback_calls: list[dict[str, object]] = []

    def fallback_factory(**kwargs: object):
        fallback_calls.append(kwargs)
        return iter([FakeCosyVoiceResult(pcm)])

    monkeypatch.setattr(cosyvoice_module, "_default_synthesizer_factory", fallback_factory)
    provider = DashScopeCosyVoiceTts(
        api_key="secret",
        http_client_factory=FailingHttpClient,
    )

    chunks = [
        chunk
        async for chunk in provider.stream_synthesize("turn-fallback", "你好")
    ]

    assert len(chunks) == 1
    assert fallback_calls[0]["text"] == "你好"


async def test_cosyvoice_collects_streaming_pcm_and_returns_audio() -> None:
    from voice_interaction.tts.dashscope_cosyvoice_provider import DashScopeCosyVoiceTts

    first = np.array([0, 16_384], dtype="<i2").tobytes()
    second = np.array([-16_384, 32_767], dtype="<i2").tobytes()
    calls: list[dict[str, object]] = []

    def fake_synthesizer(**kwargs: object):
        calls.append(kwargs)
        return iter(
            [
                FakeCosyVoiceResult(first),
                FakeCosyVoiceResult(second),
                FakeCosyVoiceResult(first + second, audio_url="https://example.invalid/audio"),
            ]
        )

    provider = DashScopeCosyVoiceTts(
        api_key="secret",
        synthesizer_factory=fake_synthesizer,
        workspace="workspace-id",
        clock=lambda: 456,
    )

    audio = await provider.synthesize("turn-cosy", "你好～")

    assert calls == [
        {
            "model": "cosyvoice-v3-flash",
            "text": "你好",
            "voice": "longxiaochun_v3",
            "audio_format": "pcm",
            "sample_rate": 24_000,
            "stream": True,
            "workspace": "workspace-id",
            "api_key": "secret",
        }
    ]
    assert audio.turn_id == "turn-cosy"
    assert audio.sample_rate == 24_000
    assert audio.generated_ns == 456
    assert audio.samples.dtype == np.float32
    np.testing.assert_allclose(
        audio.samples,
        np.array([0.0, 0.5, -0.5, 32_767 / 32_768], dtype=np.float32),
    )


async def test_cosyvoice_stream_synthesize_yields_each_pcm_chunk_immediately() -> None:
    from voice_interaction.tts.dashscope_cosyvoice_provider import DashScopeCosyVoiceTts

    first = np.array([0, 16_384], dtype="<i2").tobytes()
    second = np.array([-16_384, 32_767], dtype="<i2").tobytes()
    calls: list[dict[str, object]] = []

    def fake_synthesizer(**kwargs: object):
        calls.append(kwargs)
        return iter(
            [
                FakeCosyVoiceResult(first),
                FakeCosyVoiceResult(second),
                FakeCosyVoiceResult(first + second, audio_url="https://example.invalid/audio"),
            ]
        )

    provider = DashScopeCosyVoiceTts(
        api_key="secret",
        synthesizer_factory=fake_synthesizer,
        clock=lambda: 789,
    )

    chunks = [
        chunk
        async for chunk in provider.stream_synthesize("turn-cosy", "浣犲ソ")
    ]

    assert len(chunks) == 2
    assert [chunk.turn_id for chunk in chunks] == ["turn-cosy", "turn-cosy"]
    assert [chunk.generated_ns for chunk in chunks] == [789, 789]
    np.testing.assert_allclose(chunks[0].samples, np.array([0.0, 0.5], dtype=np.float32))
    np.testing.assert_allclose(
        chunks[1].samples,
        np.array([-0.5, 32_767 / 32_768], dtype=np.float32),
    )
    assert calls[0]["stream"] is True


async def test_cosyvoice_rejects_blank_text_without_calling_service() -> None:
    from voice_interaction.tts.dashscope_cosyvoice_provider import DashScopeCosyVoiceTts

    called = False

    def fake_synthesizer(**_: object):
        nonlocal called
        called = True
        return iter(())

    provider = DashScopeCosyVoiceTts(
        api_key="secret",
        synthesizer_factory=fake_synthesizer,
    )

    with pytest.raises(ValueError, match="nonblank text"):
        await provider.synthesize("turn-empty", "  ")

    assert not called


@pytest.mark.parametrize(
    ("result", "error_message"),
    [
        (FakeCosyVoiceResult(b"", status_code=400), "status 400"),
        (None, "no audio"),
    ],
)
async def test_cosyvoice_reports_failed_or_empty_stream(
    result: FakeCosyVoiceResult | None,
    error_message: str,
) -> None:
    from voice_interaction.tts.dashscope_cosyvoice_provider import DashScopeCosyVoiceTts

    provider = DashScopeCosyVoiceTts(
        api_key="secret",
        synthesizer_factory=lambda **_: iter([result]) if result is not None else iter(()),
    )

    with pytest.raises(RuntimeError, match=error_message):
        await provider.synthesize("turn-error", "你好")
