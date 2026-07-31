from __future__ import annotations

import asyncio

import numpy as np

from voice_interaction.events import AudioFrame, SpeechSegment


class FakeRecognitionResult:
    status_code = 200
    code = None
    message = None

    def __init__(self, sentence: dict[str, object]) -> None:
        self._sentence = sentence

    def get_sentence(self) -> dict[str, object]:
        return self._sentence


class FakeRealtimeRecognition:
    instances: list["FakeRealtimeRecognition"] = []

    def __init__(self, **kwargs: object) -> None:
        self.callback = kwargs["callback"]
        self.frames: list[bytes] = []
        self.started = False
        self.stopped = False
        self.cancelled = False
        type(self).instances.append(self)

    def start(self) -> None:
        self.started = True
        self.callback.on_open()

    def send_audio_frame(self, frame: bytes) -> None:
        self.frames.append(frame)
        self.callback.on_event(
            FakeRecognitionResult({"text": "partial", "end_time": None})
        )

    def stop(self) -> None:
        self.stopped = True
        self.callback.on_event(
            FakeRecognitionResult({"text": "final", "end_time": 120})
        )
        self.callback.on_complete()
        self.callback.on_close()

    def cancel(self) -> None:
        self.cancelled = True
        self.callback.on_close()


class FakePartialOnlyRecognition(FakeRealtimeRecognition):
    def stop(self) -> None:
        self.stopped = True
        self.callback.on_complete()
        self.callback.on_close()


async def _collect_updates(session: object) -> list[object]:
    updates: list[object] = []
    async for update in session.updates():
        updates.append(update)
    return updates


def _frame() -> AudioFrame:
    return AudioFrame(
        samples=np.array([1.0, -1.0, 0.5], dtype=np.float32),
        sample_rate=16_000,
        captured_ns=100,
        sequence=0,
    )


def _speech() -> SpeechSegment:
    return SpeechSegment(
        turn_id="turn-realtime",
        samples=np.array([0.25, -0.5], dtype=np.float32),
        sample_rate=16_000,
        speech_started_ns=100,
        last_voice_ns=200,
        endpoint_detected_ns=300,
    )


async def test_realtime_session_streams_pcm_frames_and_final_transcript() -> None:
    from voice_interaction.asr.dashscope_asr_provider import DashScopeAsrProvider

    FakeRealtimeRecognition.instances.clear()
    provider = DashScopeAsrProvider(
        api_key="dashscope-key",
        model="fun-asr-realtime",
        language_hints=["zh"],
        recognition_factory=FakeRealtimeRecognition,
        clock=lambda: 456,
    )
    session = provider.create_realtime_session("turn-realtime")
    updates_task = asyncio.create_task(_collect_updates(session))

    await session.start()
    await session.send_frame(_frame())
    transcript = await session.finish()

    updates = await updates_task
    recognition = FakeRealtimeRecognition.instances[0]
    assert recognition.started is True
    assert recognition.stopped is True
    assert recognition.frames == [b"\xff\x7f\x00\x80\x00@"]
    assert [update.text for update in updates] == ["partial", "final"]
    assert [update.is_final for update in updates] == [False, True]
    assert transcript.turn_id == "turn-realtime"
    assert transcript.text == "final"
    assert transcript.completed_ns == 456
    assert set(transcript.timings_ns) >= {
        "asr_request_started_ns",
        "asr_first_interim_ns",
        "asr_finish_requested_ns",
        "asr_final_callback_ns",
        "asr_session_closed_ns",
    }


async def test_realtime_session_rejects_frames_from_another_sample_rate() -> None:
    from voice_interaction.asr.dashscope_asr_provider import DashScopeAsrProvider

    provider = DashScopeAsrProvider(
        api_key="dashscope-key",
        recognition_factory=FakeRealtimeRecognition,
    )
    session = provider.create_realtime_session("turn-realtime")
    await session.start()
    invalid_frame = AudioFrame(
        samples=np.array([0.0], dtype=np.float32),
        sample_rate=48_000,
        captured_ns=100,
        sequence=0,
    )

    try:
        await session.send_frame(invalid_frame)
    except ValueError as error:
        assert "16 kHz" in str(error)
    else:
        raise AssertionError("expected a 16 kHz validation error")

    await session.cancel()


async def test_realtime_session_cancel_completes_updates_without_stale_audio() -> None:
    from voice_interaction.asr.dashscope_asr_provider import DashScopeAsrProvider

    FakeRealtimeRecognition.instances.clear()
    provider = DashScopeAsrProvider(
        api_key="dashscope-key",
        recognition_factory=FakeRealtimeRecognition,
    )
    session = provider.create_realtime_session("turn-realtime")
    updates_task = asyncio.create_task(_collect_updates(session))

    await session.start()
    await session.cancel()

    assert await updates_task == []
    assert FakeRealtimeRecognition.instances[0].cancelled is True


async def test_realtime_flag_uses_session_for_batch_compatibility_path() -> None:
    from voice_interaction.asr.dashscope_asr_provider import DashScopeAsrProvider

    FakeRealtimeRecognition.instances.clear()
    provider = DashScopeAsrProvider(
        api_key="dashscope-key",
        recognition_factory=FakeRealtimeRecognition,
        realtime_enabled=True,
        clock=lambda: 789,
    )

    transcript = await provider.transcribe(_speech())

    assert transcript.text == "final"
    assert transcript.completed_ns == 789
    assert FakeRealtimeRecognition.instances[0].frames == [b"\x00 \x00\xc0"]


async def test_realtime_session_promotes_last_interim_to_final_on_completion() -> None:
    from voice_interaction.asr.dashscope_asr_provider import DashScopeAsrProvider

    FakePartialOnlyRecognition.instances.clear()
    provider = DashScopeAsrProvider(
        api_key="dashscope-key",
        recognition_factory=FakePartialOnlyRecognition,
        clock=lambda: 999,
    )
    session = provider.create_realtime_session("turn-realtime")
    updates_task = asyncio.create_task(_collect_updates(session))

    await session.start()
    await session.send_frame(_frame())
    transcript = await session.finish()

    updates = await updates_task
    assert [update.text for update in updates] == ["partial", "partial"]
    assert [update.is_final for update in updates] == [False, True]
    assert transcript.text == "partial"
