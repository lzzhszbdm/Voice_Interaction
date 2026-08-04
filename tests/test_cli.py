import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from voice_interaction.events import AudioFrame, SpeechSegment, TextDelta, Transcript
from voice_interaction.metrics import TurnMetrics
from voice_interaction.speaker import SpeakerAttribution
from voice_interaction.vad.webrtc_endpoint import EndpointDetector


def test_list_devices_does_not_construct_settings(monkeypatch, capsys) -> None:
    import voice_interaction.cli as cli

    def settings_must_not_be_constructed() -> object:
        raise AssertionError("--list-devices must not load Settings")

    monkeypatch.setattr(cli, "Settings", settings_must_not_be_constructed)
    monkeypatch.setattr(
        cli,
        "list_devices",
        lambda: [{"index": 4, "name": "Test microphone", "inputs": 1}],
    )

    assert cli.main(["--list-devices"]) == 0
    assert json.loads(capsys.readouterr().out) == [
        {"index": 4, "name": "Test microphone", "inputs": 1}
    ]


def test_build_endpoint_detector_passes_vad_rms_threshold(monkeypatch) -> None:
    import voice_interaction.cli as cli

    calls: dict[str, object] = {}

    class FakeWebRtcVad:
        def __init__(self, aggressiveness: int, min_rms_db: float) -> None:
            calls["aggressiveness"] = aggressiveness
            calls["min_rms_db"] = min_rms_db

    class FakeEndpointDetector:
        def __init__(self, **kwargs: object) -> None:
            calls["endpoint"] = kwargs

    monkeypatch.setattr(cli, "WebRtcVad", FakeWebRtcVad)
    monkeypatch.setattr(cli, "EndpointDetector", FakeEndpointDetector)
    settings = cli.Settings(
        _env_file=None,
        llm_api_key="secret",
        vad_aggressiveness=3,
        vad_min_rms_db=-35.0,
    )

    cli.build_endpoint_detector(settings)

    assert calls["aggressiveness"] == 3
    assert calls["min_rms_db"] == -35.0
    endpoint = calls["endpoint"]
    assert isinstance(endpoint, dict)
    assert isinstance(endpoint["vad"], FakeWebRtcVad)
    assert endpoint["start_frames"] == 3
    assert endpoint["end_silence_frames"] == 10
    assert endpoint["pre_roll_frames"] == 10


def test_listen_for_segment_processes_fake_capture_with_fake_vad() -> None:
    import voice_interaction.cli as cli

    speech_frame = AudioFrame(
        samples=np.zeros(320, dtype=np.float32),
        sample_rate=16_000,
        captured_ns=100,
        sequence=0,
    )
    silence_frame = AudioFrame(
        samples=np.zeros(320, dtype=np.float32),
        sample_rate=16_000,
        captured_ns=120,
        sequence=1,
    )

    class FakeCapture:
        def __init__(self) -> None:
            self.closed = False

        async def frames(self):
            try:
                yield speech_frame
                yield silence_frame
                raise AssertionError("listener did not stop after the endpoint")
            finally:
                self.closed = True

    class FakeVad:
        def __init__(self) -> None:
            self.frames: list[AudioFrame] = []

        def is_speech(self, received: AudioFrame) -> bool:
            self.frames.append(received)
            return received is speech_frame

    capture = FakeCapture()
    vad = FakeVad()
    endpoint = EndpointDetector(
        vad=vad,
        start_frames=1,
        end_silence_frames=1,
        pre_roll_frames=0,
    )
    speech_started: list[bool] = []

    speech = asyncio.run(
        cli.listen_for_segment(
            capture,
            endpoint,
            on_speech_started=lambda: speech_started.append(True),
        )
    )
    assert speech.samples.size == 640
    assert speech.speech_started_ns == 100
    assert speech.last_voice_ns == 100
    assert speech.endpoint_detected_ns == 120
    assert vad.frames == [speech_frame, silence_frame]
    assert capture.closed is True
    assert speech_started == [True]


def test_process_turn_with_barge_in_cancels_reply_and_returns_new_speech() -> None:
    import voice_interaction.cli as cli

    first_speech = SpeechSegment(
        turn_id="turn-1",
        samples=np.zeros(1, dtype=np.float32),
        sample_rate=16_000,
        speech_started_ns=0,
        last_voice_ns=1,
        endpoint_detected_ns=2,
    )
    next_speech = SpeechSegment(
        turn_id="turn-2",
        samples=np.ones(1, dtype=np.float32),
        sample_rate=16_000,
        speech_started_ns=3,
        last_voice_ns=4,
        endpoint_detected_ns=5,
    )

    class FakePipeline:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.cancelled_turns: list[str] = []

        async def process_turn(self, speech: SpeechSegment) -> TurnMetrics:
            self.started.set()
            await asyncio.Event().wait()
            raise AssertionError("reply should have been interrupted")

        def cancel_turn(self, turn_id: str) -> None:
            self.cancelled_turns.append(turn_id)

    pipeline = FakePipeline()

    async def listen_for_interrupt(on_speech_started) -> tuple[
        SpeechSegment, Transcript | None
    ]:
        await pipeline.started.wait()
        on_speech_started()
        return next_speech, Transcript("turn-2", "继续", "zh", None, completed_ns=6)

    metrics, interrupted = asyncio.run(
        cli.process_turn_with_barge_in(
            pipeline,
            first_speech,
            listen_for_interrupt,
        )
    )

    assert metrics is None
    assert interrupted == (
        next_speech,
        Transcript("turn-2", "继续", "zh", None, completed_ns=6),
    )
    assert pipeline.cancelled_turns == ["turn-1"]


def test_listen_for_realtime_segment_streams_frames_before_endpoint() -> None:
    import voice_interaction.cli as cli

    speech_frame = AudioFrame(
        samples=np.ones(320, dtype=np.float32),
        sample_rate=16_000,
        captured_ns=100,
        sequence=0,
    )
    silence_frame = AudioFrame(
        samples=np.zeros(320, dtype=np.float32),
        sample_rate=16_000,
        captured_ns=120,
        sequence=1,
    )

    class FakeCapture:
        async def frames(self):
            yield speech_frame
            yield silence_frame

    class FakeVad:
        def is_speech(self, received: AudioFrame) -> bool:
            return received is speech_frame

    class FakeSession:
        def __init__(self, turn_id: str) -> None:
            self.turn_id = turn_id
            self.frames: list[AudioFrame] = []
            self.started = False
            self.finished = False
            self.cancelled = False

        async def start(self) -> None:
            self.started = True

        async def send_frame(self, frame: AudioFrame) -> None:
            self.frames.append(frame)

        async def finish(self) -> Transcript:
            self.finished = True
            return Transcript(self.turn_id, "hello", "en", None, 400)

        async def cancel(self) -> None:
            self.cancelled = True

    sessions: list[FakeSession] = []

    def create_session(turn_id: str) -> FakeSession:
        session = FakeSession(turn_id)
        sessions.append(session)
        return session

    endpoint = EndpointDetector(
        vad=FakeVad(),
        start_frames=1,
        end_silence_frames=1,
        pre_roll_frames=0,
    )

    speech, transcript = asyncio.run(
        cli.listen_for_realtime_segment(
            FakeCapture(),
            endpoint,
            create_session,
        )
    )

    assert transcript is not None
    assert transcript.turn_id == speech.turn_id
    assert transcript.text == "hello"
    assert sessions[0].started is True
    assert sessions[0].finished is True
    assert sessions[0].frames == [speech_frame, silence_frame]


def test_realtime_endpoint_finishes_asr_and_identifies_speaker_in_parallel() -> None:
    import voice_interaction.cli as cli

    speech_frame = AudioFrame(
        samples=np.ones(320, dtype=np.float32),
        sample_rate=16_000,
        captured_ns=100,
        sequence=0,
    )
    silence_frame = AudioFrame(
        samples=np.zeros(320, dtype=np.float32),
        sample_rate=16_000,
        captured_ns=120,
        sequence=1,
    )

    class FakeCapture:
        async def frames(self):
            yield speech_frame
            yield silence_frame

    class FakeVad:
        def is_speech(self, received: AudioFrame) -> bool:
            return received is speech_frame

    class FakeSession:
        def __init__(self, turn_id: str) -> None:
            self.turn_id = turn_id
            self.finish_started = asyncio.Event()
            self.release_finish = asyncio.Event()

        async def start(self) -> None:
            pass

        async def send_frame(self, frame: AudioFrame) -> None:
            pass

        async def finish(self) -> Transcript:
            self.finish_started.set()
            await self.release_finish.wait()
            return Transcript(self.turn_id, "hello", "en", None, 400)

        async def cancel(self) -> None:
            self.release_finish.set()

    session: FakeSession | None = None

    def create_session(turn_id: str) -> FakeSession:
        nonlocal session
        session = FakeSession(turn_id)
        return session

    class FakeResolver:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def identify(self, speech: SpeechSegment) -> SpeakerAttribution:
            self.started.set()
            await self.release.wait()
            return SpeakerAttribution("speaker-0", "Speaker A", 0.95, True)

        async def aclose(self) -> None:
            pass

    resolver = FakeResolver()
    endpoint = EndpointDetector(
        vad=FakeVad(),
        start_frames=1,
        end_silence_frames=1,
        pre_roll_frames=0,
    )

    async def run() -> tuple[SpeechSegment, Transcript | None]:
        result_task = asyncio.create_task(
            cli.listen_for_realtime_segment(
                FakeCapture(),
                endpoint,
                create_session,
                speaker_resolver=resolver,
            )
        )
        await resolver.started.wait()
        assert session is not None
        await session.finish_started.wait()
        resolver.release.set()
        session.release_finish.set()
        return await result_task

    speech, transcript = asyncio.run(run())

    assert transcript is not None
    assert transcript.speaker_id == "speaker-0"
    assert transcript.speaker_label == "Speaker A"
    assert transcript.speaker_confidence == 0.95
    assert {
        "speaker_identification_started_ns",
        "speaker_identification_completed_ns",
    } <= set(transcript.timings_ns)
    assert speech.turn_id == transcript.turn_id


def test_realtime_speaker_failure_keeps_asr_transcript_as_unknown() -> None:
    import voice_interaction.cli as cli

    speech_frame = AudioFrame(
        samples=np.ones(320, dtype=np.float32),
        sample_rate=16_000,
        captured_ns=100,
        sequence=0,
    )
    silence_frame = AudioFrame(
        samples=np.zeros(320, dtype=np.float32),
        sample_rate=16_000,
        captured_ns=120,
        sequence=1,
    )

    class FakeCapture:
        async def frames(self):
            yield speech_frame
            yield silence_frame

    class FakeSession:
        def __init__(self, turn_id: str) -> None:
            self.turn_id = turn_id

        async def start(self) -> None:
            pass

        async def send_frame(self, frame: AudioFrame) -> None:
            pass

        async def finish(self) -> Transcript:
            return Transcript(self.turn_id, "hello", "en", None, 400)

        async def cancel(self) -> None:
            pass

    class FakeResolver:
        async def identify(self, speech: SpeechSegment) -> SpeakerAttribution:
            raise RuntimeError("embedding unavailable")

        async def aclose(self) -> None:
            pass

    endpoint = EndpointDetector(
        vad=type("FakeVad", (), {"is_speech": lambda self, frame: frame is speech_frame})(),
        start_frames=1,
        end_silence_frames=1,
        pre_roll_frames=0,
    )

    speech, transcript = asyncio.run(
        cli.listen_for_realtime_segment(
            FakeCapture(),
            endpoint,
            lambda turn_id: FakeSession(turn_id),
            speaker_resolver=FakeResolver(),
        )
    )

    assert transcript is not None
    assert transcript.text == "hello"
    assert transcript.speaker_id == "unknown"
    assert transcript.speaker_label == "Unknown speaker"
    assert speech.turn_id == transcript.turn_id


def test_run_turns_closes_llm_when_endpoint_setup_fails(monkeypatch) -> None:
    import voice_interaction.cli as cli

    class FakeLlm:
        def __init__(self) -> None:
            self.close_calls = 0

        async def aclose(self) -> None:
            self.close_calls += 1

    llm = FakeLlm()

    monkeypatch.setattr(
        cli,
        "build_pipeline",
        lambda settings, **kwargs: (object(), object(), llm),
    )

    def endpoint_setup_fails(settings: object) -> object:
        raise RuntimeError("endpoint initialization failed")

    monkeypatch.setattr(cli, "build_endpoint_detector", endpoint_setup_fails)

    with pytest.raises(RuntimeError, match="endpoint initialization failed"):
        asyncio.run(cli.run_turns(object(), 1))

    assert llm.close_calls == 1


def test_turn_summary_formats_required_latencies_and_missing_values() -> None:
    import voice_interaction.cli as cli

    metrics = TurnMetrics(
        turn_id="turn-1",
        timestamps_ns={
            "last_voice_ns": 1_000_000,
            "endpoint_detected_ns": 2_500_000,
            "asr_final_callback_ns": 3_500_000,
            "speaker_identification_started_ns": 2_500_000,
            "speaker_identification_completed_ns": 4_000_000,
            "asr_stage_complete_ns": 5_000_000,
            "asr_final_ns": 5_000_000,
            "llm_request_ns": 6_000_000,
            "llm_first_token_ns": 10_500_000,
            "tts_first_chunk_ns": 12_000_000,
            "playback_started_ns": 13_250_000,
        },
    )

    assert cli._turn_summary(metrics) == (
        "耗时（毫秒）：VAD 收尾 1.500 ms | "
        "endpoint→ASR final callback 1.000 ms | "
        "endpoint→speaker 完成 1.500 ms | "
        "endpoint→ASR 阶段完成 2.500 ms | "
        "ASR 阶段完成→LLM 首 token 5.500 ms | LLM 首 token→TTS 请求 n/a ms | "
        "TTS 请求→首音频 1.500 ms | 首音频→播放队列 1.250 ms | "
        "队列→设备首帧 n/a ms | 说完→首声 12.250 ms"
    )
    assert "VAD 收尾 n/a ms" in cli._turn_summary(TurnMetrics(turn_id="turn-2"))


def test_run_turns_prints_transcript_deltas_and_latency_summary(monkeypatch, capsys) -> None:
    import voice_interaction.cli as cli

    class FakeLlm:
        async def aclose(self) -> None:
            pass

    class FakePipeline:
        def __init__(self, on_transcript, on_reply_delta) -> None:
            self._on_transcript = on_transcript
            self._on_reply_delta = on_reply_delta
            self.closed = False

        async def aclose(self) -> None:
            self.closed = True

        async def process_turn(self, speech: SpeechSegment) -> TurnMetrics:
            self._on_transcript(Transcript("turn-1", "你好", "zh", 0.99, 0))
            self._on_reply_delta(TextDelta("turn-1", "你", 0))
            self._on_reply_delta(TextDelta("turn-1", "好！", 0))
            return TurnMetrics(
                turn_id="turn-1",
                timestamps_ns={
                    "last_voice_ns": 0,
                    "endpoint_detected_ns": 1_000_000,
                    "asr_final_callback_ns": 1_500_000,
                    "asr_stage_complete_ns": 2_000_000,
                    "asr_final_ns": 2_000_000,
                    "llm_request_ns": 3_000_000,
                    "llm_first_token_ns": 4_000_000,
                    "tts_first_chunk_ns": 5_000_000,
                    "playback_started_ns": 6_000_000,
                },
            )

    created: dict[str, FakePipeline] = {}

    def build_pipeline(settings: object, **kwargs: object) -> tuple[object, object, FakeLlm]:
        pipeline = FakePipeline(kwargs["on_transcript"], kwargs["on_reply_delta"])
        created["pipeline"] = pipeline
        return (
            object(),
            pipeline,
            FakeLlm(),
        )

    async def listen_for_segment(capture: object, endpoint: object) -> SpeechSegment:
        return SpeechSegment(
            turn_id="turn-1",
            samples=np.zeros(1, dtype=np.float32),
            sample_rate=16_000,
            speech_started_ns=0,
            last_voice_ns=0,
            endpoint_detected_ns=0,
        )

    monkeypatch.setattr(cli, "build_pipeline", build_pipeline)
    monkeypatch.setattr(cli, "build_endpoint_detector", lambda settings: object())
    monkeypatch.setattr(cli, "listen_for_segment", listen_for_segment)

    asyncio.run(cli.run_turns(object(), 1))

    assert created["pipeline"].closed is True
    assert capsys.readouterr().out == (
        "请说话...\n"
        "识别和回复中...\n"
        "用户: 你好\n"
        "助手: 你好！\n"
        "耗时（毫秒）：VAD 收尾 1.000 ms | endpoint→ASR final callback 0.500 ms | "
        "endpoint→speaker 完成 n/a ms | endpoint→ASR 阶段完成 1.000 ms | "
        "ASR 阶段完成→LLM 首 token 2.000 ms | LLM 首 token→TTS 请求 n/a ms | "
        "TTS 请求→首音频 1.000 ms | 首音频→播放队列 1.000 ms | "
        "队列→设备首帧 n/a ms | 说完→首声 6.000 ms\n"
    )


def test_run_turns_reports_empty_asr_transcript_without_traceback(monkeypatch, capsys) -> None:
    import voice_interaction.cli as cli

    class FakeLlm:
        async def aclose(self) -> None:
            pass

    class FakePipeline:
        async def process_turn(self, speech: SpeechSegment) -> TurnMetrics:
            raise RuntimeError("ASR returned empty transcript")

    async def listen_for_segment(capture: object, endpoint: object) -> SpeechSegment:
        return SpeechSegment(
            turn_id="turn-1",
            samples=np.zeros(1, dtype=np.float32),
            sample_rate=16_000,
            speech_started_ns=0,
            last_voice_ns=0,
            endpoint_detected_ns=0,
        )

    monkeypatch.setattr(
        cli,
        "build_pipeline",
        lambda settings, **kwargs: (object(), FakePipeline(), FakeLlm()),
    )
    monkeypatch.setattr(cli, "build_endpoint_detector", lambda settings: object())
    monkeypatch.setattr(cli, "listen_for_segment", listen_for_segment)

    asyncio.run(cli.run_turns(object(), 1))

    assert capsys.readouterr().out == (
        "请说话...\n"
        "识别和回复中...\n"
        "本轮没有识别到清晰语音，请再说一次。\n"
    )


def test_main_without_turn_limit_starts_a_continuous_dialogue(monkeypatch) -> None:
    import voice_interaction.cli as cli

    settings = object()
    calls: list[tuple[object, int | None]] = []

    monkeypatch.setattr(cli, "Settings", lambda: settings)

    async def run_turns(received_settings: object, turns: int | None) -> None:
        calls.append((received_settings, turns))

    monkeypatch.setattr(cli, "run_turns", run_turns)

    assert cli.main([]) == 0
    assert calls == [(settings, None)]


def test_run_turns_reports_processing_failure_and_continues(monkeypatch, capsys) -> None:
    import voice_interaction.cli as cli

    class FakeLlm:
        async def aclose(self) -> None:
            pass

    class FakePipeline:
        def __init__(self) -> None:
            self.calls = 0

        async def process_turn(self, speech: SpeechSegment) -> TurnMetrics:
            self.calls += 1
            if self.calls == 1:
                raise ValueError("cloud request failed")
            return TurnMetrics(turn_id=speech.turn_id)

    pipeline = FakePipeline()
    monkeypatch.setattr(
        cli,
        "build_pipeline",
        lambda settings, **kwargs: (object(), pipeline, FakeLlm()),
    )
    monkeypatch.setattr(cli, "build_endpoint_detector", lambda settings: object())

    async def listen_for_segment(capture: object, endpoint: object) -> SpeechSegment:
        return SpeechSegment(
            turn_id="turn-1",
            samples=np.zeros(1, dtype=np.float32),
            sample_rate=16_000,
            speech_started_ns=0,
            last_voice_ns=0,
            endpoint_detected_ns=0,
        )

    monkeypatch.setattr(cli, "listen_for_segment", listen_for_segment)

    asyncio.run(cli.run_turns(object(), 2))

    assert pipeline.calls == 2
    assert "本轮处理失败，已记录到日志，请再说一次。" in capsys.readouterr().out


def test_run_turns_processes_barge_in_speech_as_the_next_turn(monkeypatch) -> None:
    import voice_interaction.cli as cli

    first_speech = SpeechSegment(
        turn_id="turn-1",
        samples=np.zeros(1, dtype=np.float32),
        sample_rate=16_000,
        speech_started_ns=0,
        last_voice_ns=0,
        endpoint_detected_ns=0,
    )
    interrupted_speech = SpeechSegment(
        turn_id="turn-2",
        samples=np.ones(1, dtype=np.float32),
        sample_rate=16_000,
        speech_started_ns=1,
        last_voice_ns=1,
        endpoint_detected_ns=1,
    )

    class FakeLlm:
        async def aclose(self) -> None:
            pass

    class FakePipeline:
        def __init__(self) -> None:
            self.first_started = asyncio.Event()
            self.processed: list[str] = []
            self.cancelled: list[str] = []

        async def process_turn(self, speech: SpeechSegment) -> TurnMetrics:
            self.processed.append(speech.turn_id)
            if speech.turn_id == "turn-1":
                self.first_started.set()
                await asyncio.Event().wait()
            return TurnMetrics(turn_id=speech.turn_id)

        def cancel_turn(self, turn_id: str) -> None:
            self.cancelled.append(turn_id)

        async def aclose(self) -> None:
            pass

    pipeline = FakePipeline()
    listen_calls = 0

    async def listen_for_segment(
        capture: object,
        endpoint: object,
        **kwargs: object,
    ) -> SpeechSegment:
        nonlocal listen_calls
        listen_calls += 1
        if listen_calls == 1:
            return first_speech
        await pipeline.first_started.wait()
        callback = kwargs.get("on_speech_started")
        if callable(callback):
            callback()
        return interrupted_speech

    monkeypatch.setattr(
        cli,
        "build_pipeline",
        lambda settings, **kwargs: (object(), pipeline, FakeLlm()),
    )
    monkeypatch.setattr(cli, "build_endpoint_detector", lambda settings: object())
    monkeypatch.setattr(cli, "listen_for_segment", listen_for_segment)

    asyncio.run(cli.run_turns(object(), 1))

    assert pipeline.processed == ["turn-1", "turn-2"]
    assert pipeline.cancelled == ["turn-1"]
    assert listen_calls == 2


def test_build_pipeline_selects_cosyvoice_websocket_with_http_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import voice_interaction.cli as cli

    class FakeProvider:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    class FakeAsr(FakeProvider):
        pass

    class FakeWsTts(FakeProvider):
        pass

    class FakeHttpTts(FakeProvider):
        pass

    monkeypatch.setattr(cli, "DashScopeAsrProvider", FakeAsr)
    monkeypatch.setattr(cli, "DashScopeCosyVoiceWsTts", FakeWsTts)
    monkeypatch.setattr(cli, "DashScopeCosyVoiceTts", FakeHttpTts)
    monkeypatch.setattr(cli, "OpenAICompatibleLLM", lambda **kwargs: object())
    monkeypatch.setattr(cli, "Playback", lambda **kwargs: object())
    monkeypatch.setattr(cli, "MicrophoneCapture", lambda **kwargs: object())
    monkeypatch.setattr(cli, "VoicePipeline", lambda **kwargs: kwargs)

    settings = cli.Settings(
        _env_file=None,
        llm_api_key="secret",
        tts_provider="cosyvoice",
        tts_cosyvoice_ws_enabled=True,
    )

    _, pipeline, _ = cli.build_pipeline(settings)

    assert isinstance(pipeline["tts"], FakeWsTts)
    assert pipeline["metadata"]["tts_transport"] == "websocket"
    fallback_factory = pipeline["tts"].kwargs["fallback_factory"]
    assert callable(fallback_factory)
    assert isinstance(fallback_factory(), FakeHttpTts)

    http_settings = settings.model_copy(update={"tts_cosyvoice_ws_enabled": False})
    _, http_pipeline, _ = cli.build_pipeline(http_settings)

    assert isinstance(http_pipeline["tts"], FakeHttpTts)
    assert http_pipeline["metadata"]["tts_transport"] == "http_sse"


def test_build_pipeline_selects_configured_asr_and_tts_providers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    import voice_interaction.cli as cli
    from voice_interaction.conversation import ConversationContext

    calls: list[tuple[str, dict[str, object]]] = []

    class FakeProvider:
        def __init__(self, **kwargs: object) -> None:
            calls.append((self.__class__.__name__, kwargs))

    class DashScope(FakeProvider):
        pass

    class FasterWhisper(FakeProvider):
        pass

    class EdgeTts(FakeProvider):
        pass

    class Piper(FakeProvider):
        pass

    class SherpaOnnx(FakeProvider):
        pass

    class CosyVoice(FakeProvider):
        pass

    monkeypatch.setattr(cli, "DashScopeAsrProvider", DashScope)
    monkeypatch.setattr(cli, "FasterWhisperAsr", FasterWhisper)
    monkeypatch.setattr(cli, "EdgeTts", EdgeTts)
    monkeypatch.setattr(cli, "PiperTts", Piper)
    monkeypatch.setattr(cli, "SherpaOnnxTts", SherpaOnnx)
    monkeypatch.setattr(cli, "DashScopeCosyVoiceTts", CosyVoice)
    monkeypatch.setattr(cli, "OpenAICompatibleLLM", lambda **kwargs: object())
    monkeypatch.setattr(cli, "Playback", lambda **kwargs: object())
    monkeypatch.setattr(cli, "MicrophoneCapture", lambda **kwargs: object())
    monkeypatch.setattr(cli, "VoicePipeline", lambda **kwargs: kwargs)

    settings = cli.Settings(
        _env_file=None,
        llm_api_key="secret",
        asr_provider="faster_whisper",
        asr_model="base",
        asr_device="cpu",
        asr_compute_type="int8",
        asr_language="zh",
        asr_download_root=tmp_path / "faster-whisper",
        hf_home=tmp_path / "huggingface",
        tts_provider="piper",
        piper_model=tmp_path / "zh.onnx",
        piper_config=tmp_path / "zh.onnx.json",
    )

    _, pipeline, _ = cli.build_pipeline(settings)
    _, second_pipeline, _ = cli.build_pipeline(settings)

    assert pipeline["asr"].__class__ is FasterWhisper
    assert pipeline["tts"].__class__ is Piper
    assert pipeline["max_reply_chunk_chars"] == 16
    assert isinstance(pipeline["context"], ConversationContext)
    assert pipeline["context"].conversation_id != second_pipeline["context"].conversation_id
    assert pipeline["context"].conversation_id.startswith("conversation-")
    assert pipeline["metadata"]["conversation_id"] == pipeline["context"].conversation_id
    expected_provider_calls = [
        (
            "FasterWhisper",
            {
                "model_name": "base",
                "device": "cpu",
                "compute_type": "int8",
                "language": "zh",
                "download_root": tmp_path / "faster-whisper",
                "hf_home": tmp_path / "huggingface",
            },
        ),
        (
            "Piper",
            {
                "model_path": tmp_path / "zh.onnx",
                "config_path": tmp_path / "zh.onnx.json",
                "executable": "piper",
            },
        ),
    ]
    assert calls == expected_provider_calls * 2


def test_build_pipeline_uses_new_default_providers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    import voice_interaction.cli as cli

    created: dict[str, dict[str, object]] = {}

    class FakeDashScope:
        def __init__(self, **kwargs: object) -> None:
            created["asr"] = kwargs

    class FakeCosyVoiceWs:
        def __init__(self, **kwargs: object) -> None:
            created["tts"] = {
                key: value
                for key, value in kwargs.items()
                if key != "fallback_factory"
            }

    monkeypatch.setattr(cli, "DashScopeAsrProvider", FakeDashScope)
    monkeypatch.setattr(cli, "DashScopeCosyVoiceWsTts", FakeCosyVoiceWs)
    monkeypatch.setattr(cli, "OpenAICompatibleLLM", lambda **kwargs: object())
    monkeypatch.setattr(cli, "Playback", lambda **kwargs: object())
    monkeypatch.setattr(cli, "MicrophoneCapture", lambda **kwargs: object())
    monkeypatch.setattr(cli, "VoicePipeline", lambda **kwargs: kwargs)

    settings = cli.Settings(
        _env_file=None,
        llm_api_key="secret",
        asr_dashscope_api_key="asr-secret",
        metrics_path=tmp_path / "turns.jsonl",
    )

    _, pipeline, _ = cli.build_pipeline(settings)

    assert created == {
        "asr": {
            "api_key": "asr-secret",
            "model": "fun-asr-realtime",
            "workspace": None,
            "language_hints": ["zh"],
            "realtime_enabled": False,
        },
        "tts": {
            "api_key": "asr-secret",
            "model": "cosyvoice-v3-flash",
            "voice": "longxiaochun_v3",
            "sample_rate": 24_000,
            "workspace": None,
            "prewarm_enabled": True,
            "prewarm_text": "好的。",
        },
    }
    assert pipeline["max_reply_chunk_chars"] == 16


def test_build_pipeline_configures_one_shared_speaker_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import voice_interaction.cli as cli
    from voice_interaction.speaker import SpeakerDirectory

    created: dict[str, object] = {}

    class FakeAsr:
        def __init__(self, **kwargs: object) -> None:
            pass

    class FakeTts:
        def __init__(self, **kwargs: object) -> None:
            pass

    class FakeResolver:
        def __init__(self, **kwargs: object) -> None:
            created["resolver_kwargs"] = kwargs
            self.directory = kwargs["directory"]

    monkeypatch.setattr(cli, "DashScopeAsrProvider", FakeAsr)
    monkeypatch.setattr(cli, "DashScopeCosyVoiceTts", FakeTts)
    monkeypatch.setattr(cli, "EcapaSpeakerResolver", FakeResolver)
    monkeypatch.setattr(cli, "OpenAICompatibleLLM", lambda **kwargs: object())
    monkeypatch.setattr(cli, "Playback", lambda **kwargs: object())
    monkeypatch.setattr(cli, "MicrophoneCapture", lambda **kwargs: object())
    monkeypatch.setattr(cli, "VoicePipeline", lambda **kwargs: kwargs)

    settings = cli.Settings(
        _env_file=None,
        llm_api_key="secret",
        metrics_path=tmp_path / "turns.jsonl",
        speaker_enabled=True,
        speaker_max_speakers=3,
        speaker_match_threshold=0.81,
        speaker_new_speaker_confirmations=3,
        speaker_min_speech_ms=900,
        speaker_device="cpu",
        speaker_model_source="test/ecapa",
        speaker_model_dir=tmp_path / "speaker-model",
        hf_home=tmp_path / "huggingface",
    )

    _, pipeline, _ = cli.build_pipeline(settings)

    resolver_kwargs = created["resolver_kwargs"]
    assert isinstance(resolver_kwargs, dict)
    directory = resolver_kwargs["directory"]
    assert isinstance(directory, SpeakerDirectory)
    assert resolver_kwargs["device"] == "cpu"
    assert directory.new_speaker_confirmations == 3
    assert resolver_kwargs["min_speech_ms"] == 900
    assert resolver_kwargs["model_source"] == "test/ecapa"
    assert resolver_kwargs["model_dir"] == tmp_path / "speaker-model"
    assert resolver_kwargs["hf_home"] == tmp_path / "huggingface"
    assert pipeline["speaker_resolver"].directory is directory
    assert pipeline["speaker_directory"] is directory


def test_build_pipeline_disables_speaker_resolver_without_changing_core_chain(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import voice_interaction.cli as cli

    monkeypatch.setattr(cli, "DashScopeAsrProvider", lambda **kwargs: object())
    monkeypatch.setattr(cli, "DashScopeCosyVoiceTts", lambda **kwargs: object())
    monkeypatch.setattr(cli, "EcapaSpeakerResolver", lambda **kwargs: pytest.fail("disabled"))
    monkeypatch.setattr(cli, "OpenAICompatibleLLM", lambda **kwargs: object())
    monkeypatch.setattr(cli, "Playback", lambda **kwargs: object())
    monkeypatch.setattr(cli, "MicrophoneCapture", lambda **kwargs: object())
    monkeypatch.setattr(cli, "VoicePipeline", lambda **kwargs: kwargs)

    settings = cli.Settings(
        _env_file=None,
        llm_api_key="secret",
        metrics_path=tmp_path / "turns.jsonl",
        speaker_enabled=False,
    )

    _, pipeline, _ = cli.build_pipeline(settings)

    assert pipeline["speaker_resolver"] is None
    assert pipeline["speaker_directory"] is None
