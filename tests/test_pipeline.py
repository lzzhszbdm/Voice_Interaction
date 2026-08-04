from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
import pytest

from voice_interaction.conversation import ConversationContext
from voice_interaction.events import AudioBuffer, SpeechSegment, TextDelta, Transcript
from voice_interaction.metrics import JsonlMetricsSink
from voice_interaction.speaker import SpeakerAttribution, SpeakerDirectory


class FakeClock:
    def __init__(self, *timestamps_ns: int) -> None:
        self._timestamps = iter(timestamps_ns)
        self._last = timestamps_ns[-1] if timestamps_ns else 0

    def __call__(self) -> int:
        try:
            self._last = next(self._timestamps)
        except StopIteration:
            pass
        return self._last


class FakeAsr:
    def __init__(self, transcript: Transcript) -> None:
        self.transcript = transcript
        self.calls: list[SpeechSegment] = []

    async def transcribe(self, speech: SpeechSegment) -> Transcript:
        self.calls.append(speech)
        return self.transcript


class FakeLlm:
    def __init__(self, deltas: list[TextDelta]) -> None:
        self.deltas = deltas
        self.calls: list[tuple[str, str, list[dict[str, str]]]] = []

    async def _stream(self) -> AsyncIterator[TextDelta]:
        for delta in self.deltas:
            yield delta

    def stream_reply(
        self,
        turn_id: str,
        user_text: str,
        *,
        history=None,
    ) -> AsyncIterator[TextDelta]:
        self.calls.append((turn_id, user_text, list(history or ())))
        return self._stream()


class FakeTts:
    def __init__(self, *, fail: Exception | None = None) -> None:
        self.fail = fail
        self.calls: list[tuple[str, str]] = []

    async def synthesize(self, turn_id: str, text: str) -> AudioBuffer:
        self.calls.append((turn_id, text))
        if self.fail is not None:
            raise self.fail
        return AudioBuffer(
            turn_id=turn_id,
            samples=np.array([0.25], dtype=np.float32),
            sample_rate=22_050,
            generated_ns=0,
        )


class FakeStreamingTts:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def stream_synthesize(self, turn_id: str, text: str):
        self.calls.append((turn_id, text))
        yield AudioBuffer(
            turn_id=turn_id,
            samples=np.array([0.25], dtype=np.float32),
            sample_rate=24_000,
            generated_ns=0,
        )
        yield AudioBuffer(
            turn_id=turn_id,
            samples=np.array([-0.25], dtype=np.float32),
            sample_rate=24_000,
            generated_ns=0,
        )


class TimedStreamingTts(FakeStreamingTts):
    def __init__(self) -> None:
        super().__init__()
        self.first_request = asyncio.Event()

    async def stream_synthesize(self, turn_id: str, text: str):
        self.first_request.set()
        async for chunk in super().stream_synthesize(turn_id, text):
            yield chunk


class FakePlayback:
    def __init__(self) -> None:
        self.calls: list[AudioBuffer] = []
        self.closed = False
        self.cancelled_turns: list[str] = []

    async def play(self, audio: AudioBuffer) -> None:
        self.calls.append(audio)

    def close(self) -> None:
        self.closed = True

    def cancel_turn(self, turn_id: str) -> None:
        self.cancelled_turns.append(turn_id)


class FakeSpeakerResolver:
    def __init__(self, attributions: list[SpeakerAttribution]) -> None:
        self.attributions = iter(attributions)
        self.directory = SpeakerDirectory()
        self.calls: list[SpeechSegment] = []
        self._embedding_index = 0

    async def identify(self, speech: SpeechSegment) -> SpeakerAttribution:
        self.calls.append(speech)
        attribution = next(self.attributions)
        directory_result = self.directory.identify_or_create(
            np.eye(4, dtype=np.float32)[self._embedding_index],
            turn_id=speech.turn_id,
        )
        if directory_result.speaker_id == "unknown":
            self.directory.identify_or_create(
                np.eye(4, dtype=np.float32)[self._embedding_index],
                turn_id=speech.turn_id,
            )
        self._embedding_index += 1
        return attribution

    async def aclose(self) -> None:
        pass


class BlockingSpeakerResolver:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.directory = SpeakerDirectory()

    async def identify(self, speech: SpeechSegment) -> SpeakerAttribution:
        self.started.set()
        await self.release.wait()
        return SpeakerAttribution("unknown", "Unknown speaker", 0.0, False)

    async def aclose(self) -> None:
        pass


async def test_pipeline_warms_and_closes_tts_provider(tmp_path: Path) -> None:
    from voice_interaction.orchestration.pipeline import VoicePipeline

    class ResourceTts(FakeTts):
        def __init__(self) -> None:
            super().__init__()
            self.warmup_calls = 0
            self.close_calls = 0

        async def warmup(self) -> None:
            self.warmup_calls += 1

        async def aclose(self) -> None:
            self.close_calls += 1

    class ResourceSpeaker:
        def __init__(self) -> None:
            self.warmup_calls = 0
            self.close_calls = 0

        async def warmup(self) -> None:
            self.warmup_calls += 1

        async def aclose(self) -> None:
            self.close_calls += 1

    tts = ResourceTts()
    speaker = ResourceSpeaker()
    pipeline = VoicePipeline(
        asr=FakeAsr(Transcript("turn-1", "你好", "zh", 1.0, 0)),
        llm=FakeLlm([]),
        tts=tts,
        playback=FakePlayback(),
        metrics_sink=JsonlMetricsSink(tmp_path / "turns.jsonl"),
        speaker_resolver=speaker,
    )

    await pipeline.warmup()
    await pipeline.aclose()

    assert tts.warmup_calls == 1
    assert tts.close_calls == 1
    assert speaker.warmup_calls == 1
    assert speaker.close_calls == 1


async def test_process_turn_cancellation_stops_playback_and_records_interruption(
    tmp_path: Path,
) -> None:
    from voice_interaction.orchestration.pipeline import VoicePipeline

    llm_started = asyncio.Event()
    context = ConversationContext(conversation_id="conversation-cancelled")

    class BlockingLlm:
        async def _stream(self) -> AsyncIterator[TextDelta]:
            llm_started.set()
            await asyncio.Event().wait()
            yield TextDelta("turn-1", "unreachable", received_ns=0)

        def stream_reply(
            self,
            turn_id: str,
            user_text: str,
            *,
            history=None,
        ) -> AsyncIterator[TextDelta]:
            return self._stream()

    playback = FakePlayback()
    pipeline = VoicePipeline(
        asr=FakeAsr(Transcript("turn-1", "Hello", "en", 0.99, completed_ns=80)),
        llm=BlockingLlm(),
        tts=FakeTts(),
        playback=playback,
        metrics_sink=JsonlMetricsSink(tmp_path / "turns.jsonl"),
        context=context,
    )

    process_task = asyncio.create_task(pipeline.process_turn(_speech()))
    await llm_started.wait()
    process_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await process_task

    assert playback.cancelled_turns == ["turn-1"]
    record = json.loads((tmp_path / "turns.jsonl").read_text(encoding="utf-8"))
    assert record["error"] == "CancelledError: turn interrupted"
    assert record["failure_stage"] == "llm"
    assert "playback_stopped_ns" in record["timestamps_ns"]
    assert context.messages() == []


async def test_successful_turns_send_previous_history_and_commit_it(
    tmp_path: Path,
) -> None:
    from voice_interaction.orchestration.pipeline import VoicePipeline

    context = ConversationContext(conversation_id="conversation-test")
    asr = FakeAsr(Transcript("turn-1", "I am Li.", "en", 1.0, completed_ns=80))
    llm = FakeLlm([TextDelta("turn-1", "Hello, Li.", received_ns=0)])
    pipeline = VoicePipeline(
        asr=asr,
        llm=llm,
        tts=FakeTts(),
        playback=FakePlayback(),
        metrics_sink=JsonlMetricsSink(tmp_path / "turns.jsonl"),
        context=context,
    )

    await pipeline.process_turn(_speech())
    asr.transcript = Transcript(
        "turn-1", "What is my name?", "en", 1.0, completed_ns=80
    )
    llm.deltas = [TextDelta("turn-1", "You are Li.", received_ns=0)]
    metrics = await pipeline.process_turn(_speech())

    assert llm.calls[0] == ("turn-1", "I am Li.", [])
    assert llm.calls[1] == (
        "turn-1",
        "What is my name?",
        [
            {"role": "user", "content": "I am Li."},
            {"role": "assistant", "content": "Hello, Li."},
        ],
    )
    assert context.messages() == [
        {"role": "user", "content": "I am Li."},
        {"role": "assistant", "content": "Hello, Li."},
        {"role": "user", "content": "What is my name?"},
        {"role": "assistant", "content": "You are Li."},
    ]
    assert metrics.metadata["conversation_id"] == "conversation-test"


async def test_empty_assistant_reply_does_not_commit_context(tmp_path: Path) -> None:
    from voice_interaction.orchestration.pipeline import VoicePipeline

    context = ConversationContext(conversation_id="conversation-empty")
    pipeline = VoicePipeline(
        asr=FakeAsr(Transcript("turn-1", "Hello", "en", 1.0, completed_ns=80)),
        llm=FakeLlm([]),
        tts=FakeTts(),
        playback=FakePlayback(),
        metrics_sink=JsonlMetricsSink(tmp_path / "turns.jsonl"),
        context=context,
    )

    with pytest.raises(RuntimeError, match="LLM returned empty reply"):
        await pipeline.process_turn(_speech())

    assert context.messages() == []


async def test_speaker_identification_runs_in_parallel_with_batch_asr(
    tmp_path: Path,
) -> None:
    from voice_interaction.orchestration.pipeline import VoicePipeline

    class BlockingAsr(FakeAsr):
        def __init__(self) -> None:
            super().__init__(Transcript("turn-1", "hello", "en", 1.0, 80))
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def transcribe(self, speech: SpeechSegment) -> Transcript:
            self.started.set()
            await self.release.wait()
            return self.transcript

    asr = BlockingAsr()
    resolver = BlockingSpeakerResolver()
    pipeline = VoicePipeline(
        asr=asr,
        llm=FakeLlm([TextDelta("turn-1", "reply", 0)]),
        tts=FakeTts(),
        playback=FakePlayback(),
        metrics_sink=JsonlMetricsSink(tmp_path / "turns.jsonl"),
        speaker_resolver=resolver,
    )

    process_task = asyncio.create_task(pipeline.process_turn(_speech()))
    await asyncio.gather(asr.started.wait(), resolver.started.wait())
    assert not process_task.done()
    asr.release.set()
    resolver.release.set()
    metrics = await process_task

    assert metrics.timestamps_ns["speaker_identification_started_ns"] <= (
        metrics.timestamps_ns["asr_request_started_ns"]
    )
    assert metrics.metadata["speaker_id"] == "unknown"


async def test_speaker_context_and_labels_are_sent_and_committed(
    tmp_path: Path,
) -> None:
    from voice_interaction.orchestration.pipeline import VoicePipeline

    context = ConversationContext(conversation_id="conversation-group")
    resolver = FakeSpeakerResolver(
        [
            SpeakerAttribution("speaker-0", "Speaker A", 0.95, True),
            SpeakerAttribution("speaker-1", "Speaker B", 0.91, True),
        ]
    )
    asr = FakeAsr(Transcript("turn-1", "I am in Shanghai", "zh", 1.0, 80))
    llm = FakeLlm([TextDelta("turn-1", "记住了", 0)])
    pipeline = VoicePipeline(
        asr=asr,
        llm=llm,
        tts=FakeTts(),
        playback=FakePlayback(),
        metrics_sink=JsonlMetricsSink(tmp_path / "turns.jsonl"),
        context=context,
        speaker_resolver=resolver,
        speaker_directory=resolver.directory,
    )

    await pipeline.process_turn(_speech())
    asr.transcript = Transcript("turn-1", "I am in Nanjing", "zh", 1.0, 80)
    llm.deltas = [TextDelta("turn-1", "我记住了", 0)]
    metrics = await pipeline.process_turn(_speech())

    assert "当前说话人：Speaker A" in llm.calls[0][2][0]["content"]
    assert llm.calls[0][1] == "[Speaker A] I am in Shanghai"
    assert llm.calls[1][1] == "[Speaker B] I am in Nanjing"
    assert any(
        message["content"] == "[Speaker A] I am in Shanghai"
        for message in llm.calls[1][2]
    )
    assert "当前参与人数：2" in llm.calls[1][2][0]["content"]
    assert "当前说话人：Speaker B" in llm.calls[1][2][0]["content"]
    assert metrics.metadata["speaker_id"] == "speaker-1"
    assert metrics.metadata["speaker_label"] == "Speaker B"
    assert metrics.metadata["participant_count"] == 2
    assert context.messages()[0]["content"] == "[Speaker A] I am in Shanghai"


async def test_new_speaker_is_rolled_back_when_turn_fails(tmp_path: Path) -> None:
    from voice_interaction.orchestration.pipeline import VoicePipeline

    directory = SpeakerDirectory()
    attribution = SpeakerAttribution("speaker-0", "Speaker A", 0.95, True)

    class Resolver:
        def __init__(self) -> None:
            self.directory = directory

        async def identify(self, speech: SpeechSegment) -> SpeakerAttribution:
            directory.identify_or_create(np.array([1, 0], dtype=np.float32), turn_id=speech.turn_id)
            return attribution

        async def aclose(self) -> None:
            pass

    pipeline = VoicePipeline(
        asr=FakeAsr(Transcript("turn-1", "hello", "en", 1.0, 80)),
        llm=FakeLlm([TextDelta("turn-1", "reply", 0)]),
        tts=FakeTts(fail=RuntimeError("tts failed")),
        playback=FakePlayback(),
        metrics_sink=JsonlMetricsSink(tmp_path / "turns.jsonl"),
        speaker_resolver=Resolver(),
        speaker_directory=directory,
    )

    with pytest.raises(RuntimeError, match="tts failed"):
        await pipeline.process_turn(_speech())

    assert directory.participant_count == 0


class FakeStreamingPlayback:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[AudioBuffer]]] = []
        self.queue_first_write_ns = 107
        self.device_started_ns = 108

    async def play_stream(self, turn_id: str, chunks) -> None:
        received = [chunk async for chunk in chunks]
        self.calls.append((turn_id, received))


class BlockingStreamingPlayback(FakeStreamingPlayback):
    def __init__(self) -> None:
        super().__init__()
        self.first_playback_started = asyncio.Event()
        self.release_first_playback = asyncio.Event()

    async def play_stream(self, turn_id: str, chunks) -> None:
        received = [chunk async for chunk in chunks]
        if not self.calls:
            self.first_playback_started.set()
            await self.release_first_playback.wait()
        self.calls.append((turn_id, received))


def _speech() -> SpeechSegment:
    return SpeechSegment(
        turn_id="turn-1",
        samples=np.array([0.1, -0.2], dtype=np.float32),
        sample_rate=16_000,
        speech_started_ns=10,
        last_voice_ns=20,
        endpoint_detected_ns=30,
    )


async def test_process_turn_streams_complete_sentences_to_tts_and_playback(
    tmp_path: Path,
) -> None:
    from voice_interaction.orchestration.pipeline import VoicePipeline

    transcript = Transcript("turn-1", "What happened?", "en", 0.99, completed_ns=80)
    asr = FakeAsr(transcript)
    llm = FakeLlm(
        [
            TextDelta("turn-1", "Hello", received_ns=0),
            TextDelta("turn-1", ".", received_ns=0),
            TextDelta("turn-1", " World!", received_ns=0),
        ]
    )
    tts = FakeTts()
    playback = FakePlayback()
    metrics_path = tmp_path / "turns.jsonl"
    pipeline = VoicePipeline(
        asr=asr,
        llm=llm,
        tts=tts,
        playback=playback,
        metrics_sink=JsonlMetricsSink(metrics_path),
        clock=FakeClock(101, 102, 103, 104, 105, 106),
    )

    speech = _speech()
    metrics = await pipeline.process_turn(speech)

    assert len(asr.calls) == 1
    assert asr.calls[0] is speech
    assert llm.calls == [("turn-1", "What happened?", [])]
    assert tts.calls == [("turn-1", "Hello."), ("turn-1", " World!")]
    assert [audio.turn_id for audio in playback.calls] == ["turn-1", "turn-1"]
    assert metrics.transcript == "What happened?"
    assert metrics.reply_text == "Hello. World!"
    assert metrics.error is None
    assert metrics.timestamps_ns["speech_started_ns"] == 10
    assert metrics.timestamps_ns["last_voice_ns"] == 20
    assert metrics.timestamps_ns["endpoint_detected_ns"] == 30
    assert metrics.timestamps_ns["asr_request_started_ns"] == 101
    assert metrics.timestamps_ns["asr_final_ns"] == 102
    assert metrics.timestamps_ns["llm_request_started_ns"] == 103
    assert metrics.timestamps_ns["llm_request_ns"] == 103
    assert metrics.timestamps_ns["llm_first_token_ns"] == 104
    assert metrics.timestamps_ns["llm_response_started_ns"] == 104
    assert metrics.timestamps_ns["llm_completed_ns"] >= 104
    assert metrics.timestamps_ns["tts_request_started_ns"] >= 104
    assert metrics.timestamps_ns["tts_first_audio_ns"] >= metrics.timestamps_ns[
        "tts_request_started_ns"
    ]
    assert metrics.timestamps_ns["tts_first_chunk_ns"] == metrics.timestamps_ns[
        "tts_first_audio_ns"
    ]
    assert "turn_completed_ns" in metrics.timestamps_ns
    assert json.loads(metrics_path.read_text(encoding="utf-8")) == metrics.as_record()


async def test_process_turn_uses_precomputed_realtime_transcript_without_batch_asr(
    tmp_path: Path,
) -> None:
    from voice_interaction.orchestration.pipeline import VoicePipeline

    transcript = Transcript(
        "turn-1",
        "Realtime transcript",
        "en",
        None,
        80,
        timings_ns={
            "asr_request_started_ns": 40,
            "asr_first_interim_ns": 50,
            "asr_finish_requested_ns": 60,
            "asr_final_callback_ns": 70,
            "asr_session_closed_ns": 80,
        },
    )
    asr = FakeAsr(Transcript("turn-1", "batch transcript", "en", None, 80))
    pipeline = VoicePipeline(
        asr=asr,
        llm=FakeLlm([TextDelta("turn-1", "Reply.", received_ns=0)]),
        tts=FakeTts(),
        playback=FakePlayback(),
        metrics_sink=JsonlMetricsSink(tmp_path / "turns.jsonl"),
        clock=FakeClock(101, 102, 103, 104, 105, 106),
    )

    metrics = await pipeline.process_turn(_speech(), transcript=transcript)

    assert asr.calls == []
    assert metrics.transcript == "Realtime transcript"
    assert metrics.timestamps_ns["asr_request_started_ns"] == 40
    assert metrics.timestamps_ns["asr_first_interim_ns"] == 50
    assert metrics.timestamps_ns["asr_finish_requested_ns"] == 60
    assert metrics.timestamps_ns["asr_final_callback_ns"] == 70
    assert metrics.timestamps_ns["asr_session_closed_ns"] == 80


async def test_process_turn_records_tts_request_and_audio_boundaries(
    tmp_path: Path,
) -> None:
    from voice_interaction.orchestration.pipeline import VoicePipeline

    pipeline = VoicePipeline(
        asr=FakeAsr(Transcript("turn-1", "Hello", "en", 0.99, completed_ns=80)),
        llm=FakeLlm([TextDelta("turn-1", "Reply.", received_ns=0)]),
        tts=FakeTts(),
        playback=FakePlayback(),
        metrics_sink=JsonlMetricsSink(tmp_path / "turns.jsonl"),
        clock=FakeClock(101, 102, 103, 104, 105, 106),
    )

    metrics = await pipeline.process_turn(_speech())

    assert metrics.timestamps_ns["tts_request_started_ns"] == 105
    assert metrics.timestamps_ns["tts_first_audio_ns"] == 106
    assert metrics.timestamps_ns["tts_completed_ns"] == 106
    assert metrics.timestamps_ns["playback_queue_first_write_ns"] == 106


async def test_process_turn_uses_streaming_tts_and_playback_when_available(
    tmp_path: Path,
) -> None:
    from voice_interaction.orchestration.pipeline import VoicePipeline

    tts = FakeStreamingTts()
    playback = FakeStreamingPlayback()
    pipeline = VoicePipeline(
        asr=FakeAsr(Transcript("turn-1", "Hello", "en", 0.99, completed_ns=80)),
        llm=FakeLlm([TextDelta("turn-1", "Reply.", received_ns=0)]),
        tts=tts,
        playback=playback,
        metrics_sink=JsonlMetricsSink(tmp_path / "turns.jsonl"),
        clock=FakeClock(101, 102, 103, 104, 105, 106),
    )

    metrics = await pipeline.process_turn(_speech())

    assert tts.calls == [("turn-1", "Reply.")]
    assert len(playback.calls) == 1
    assert [audio.samples[0] for audio in playback.calls[0][1]] == [0.25, -0.25]
    assert metrics.timestamps_ns["tts_request_started_ns"] == 106
    assert metrics.timestamps_ns["tts_first_audio_ns"] == 106
    assert metrics.timestamps_ns["tts_completed_ns"] == 106
    assert metrics.timestamps_ns["playback_queue_first_write_ns"] == 107
    assert metrics.timestamps_ns["playback_device_started_ns"] == 108


async def test_streaming_reply_allows_llm_to_continue_while_first_audio_plays(
    tmp_path: Path,
) -> None:
    from voice_interaction.orchestration.pipeline import VoicePipeline

    playback = BlockingStreamingPlayback()

    class CoordinatedLlm(FakeLlm):
        def __init__(self) -> None:
            super().__init__([])
            self.second_delta_emitted = asyncio.Event()

        async def _stream(self) -> AsyncIterator[TextDelta]:
            yield TextDelta("turn-1", "First.", received_ns=0)
            await playback.first_playback_started.wait()
            self.second_delta_emitted.set()
            yield TextDelta("turn-1", "Second.", received_ns=0)

    llm = CoordinatedLlm()
    pipeline = VoicePipeline(
        asr=FakeAsr(Transcript("turn-1", "Hello", "en", 0.99, completed_ns=80)),
        llm=llm,
        tts=FakeStreamingTts(),
        playback=playback,
        metrics_sink=JsonlMetricsSink(tmp_path / "turns.jsonl"),
        clock=FakeClock(101, 102, 103, 104, 105, 106),
    )

    process_task = asyncio.create_task(pipeline.process_turn(_speech()))
    await asyncio.wait_for(llm.second_delta_emitted.wait(), timeout=0.5)
    playback.release_first_playback.set()
    await process_task

    assert [text for _, text in pipeline._tts.calls] == ["First.", "Second."]


async def test_streaming_reply_flushes_short_text_after_max_wait(
    tmp_path: Path,
) -> None:
    from voice_interaction.orchestration.pipeline import VoicePipeline

    tts = TimedStreamingTts()
    playback = FakeStreamingPlayback()

    class SlowLlm(FakeLlm):
        async def _stream(self) -> AsyncIterator[TextDelta]:
            yield TextDelta("turn-1", "短", received_ns=0)
            await asyncio.sleep(0.5)
            yield TextDelta("turn-1", "文本", received_ns=0)

    pipeline = VoicePipeline(
        asr=FakeAsr(Transcript("turn-1", "Hello", "en", 0.99, completed_ns=80)),
        llm=SlowLlm([]),
        tts=tts,
        playback=playback,
        metrics_sink=JsonlMetricsSink(tmp_path / "turns.jsonl"),
        first_tts_max_wait_ms=50,
        clock=FakeClock(101, 102, 103, 104, 105, 106),
    )

    process_task = asyncio.create_task(pipeline.process_turn(_speech()))
    await asyncio.wait_for(tts.first_request.wait(), timeout=0.3)
    await process_task

    assert tts.calls[0] == ("turn-1", "短")


async def test_pipeline_aclose_closes_owned_playback(tmp_path: Path) -> None:
    from voice_interaction.orchestration.pipeline import VoicePipeline

    playback = FakePlayback()
    pipeline = VoicePipeline(
        asr=FakeAsr(Transcript("turn-1", "Hello", "en", 0.99, completed_ns=80)),
        llm=FakeLlm([]),
        tts=FakeTts(),
        playback=playback,
        metrics_sink=JsonlMetricsSink(tmp_path / "turns.jsonl"),
    )

    await pipeline.aclose()

    assert playback.closed is True


async def test_process_turn_uses_configured_reply_chunk_limit(
    tmp_path: Path,
) -> None:
    from voice_interaction.orchestration.pipeline import VoicePipeline

    pipeline = VoicePipeline(
        asr=FakeAsr(Transcript("turn-1", "你好", "zh", None, completed_ns=80)),
        llm=FakeLlm([TextDelta("turn-1", "a" * 25, received_ns=0)]),
        tts=FakeTts(),
        playback=FakePlayback(),
        metrics_sink=JsonlMetricsSink(tmp_path / "turns.jsonl"),
        max_reply_chunk_chars=24,
        clock=FakeClock(101, 102, 103, 104, 105, 106),
    )

    await pipeline.process_turn(_speech())

    assert pipeline._tts.calls == [("turn-1", "a" * 24), ("turn-1", "a")]


async def test_process_turn_notifies_transcript_and_reply_delta_callbacks(
    tmp_path: Path,
) -> None:
    from voice_interaction.orchestration.pipeline import VoicePipeline

    transcript = Transcript("turn-1", "What happened?", "en", 0.99, completed_ns=80)
    deltas = [
        TextDelta("turn-1", "Hello", received_ns=0),
        TextDelta("turn-1", ".", received_ns=0),
    ]
    received_transcripts: list[Transcript] = []
    received_deltas: list[TextDelta] = []
    pipeline = VoicePipeline(
        asr=FakeAsr(transcript),
        llm=FakeLlm(deltas),
        tts=FakeTts(),
        playback=FakePlayback(),
        metrics_sink=JsonlMetricsSink(tmp_path / "turns.jsonl"),
        clock=FakeClock(101, 102, 103, 104, 105, 106),
        on_transcript=received_transcripts.append,
        on_reply_delta=received_deltas.append,
    )

    await pipeline.process_turn(_speech())

    assert received_transcripts == [transcript]
    assert received_deltas == deltas


async def test_process_turn_records_error_before_reraising_provider_failure(
    tmp_path: Path,
) -> None:
    from voice_interaction.orchestration.pipeline import VoicePipeline

    metrics_path = tmp_path / "turns.jsonl"
    context = ConversationContext(conversation_id="conversation-tts-failure")
    pipeline = VoicePipeline(
        asr=FakeAsr(Transcript("turn-1", "Hello", "en", 0.99, completed_ns=80)),
        llm=FakeLlm([TextDelta("turn-1", "Reply.", received_ns=0)]),
        tts=FakeTts(fail=RuntimeError("piper unavailable")),
        playback=FakePlayback(),
        metrics_sink=JsonlMetricsSink(metrics_path),
        clock=FakeClock(101, 102, 103, 104),
        context=context,
    )

    with pytest.raises(RuntimeError, match="piper unavailable"):
        await pipeline.process_turn(_speech())

    record = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert record["turn_id"] == "turn-1"
    assert record["transcript"] == "Hello"
    assert record["reply_text"] == "Reply."
    assert record["error"] == "RuntimeError: piper unavailable"
    assert pipeline._playback.cancelled_turns == ["turn-1"]
    assert context.messages() == []


async def test_process_turn_rejects_empty_asr_transcript_before_downstream_stages(
    tmp_path: Path,
) -> None:
    from voice_interaction.orchestration.pipeline import VoicePipeline

    metrics_path = tmp_path / "turns.jsonl"
    llm = FakeLlm([TextDelta("turn-1", "Reply.", received_ns=0)])
    tts = FakeTts()
    playback = FakePlayback()
    pipeline = VoicePipeline(
        asr=FakeAsr(Transcript("turn-1", " \t\n", "en", 0.99, completed_ns=80)),
        llm=llm,
        tts=tts,
        playback=playback,
        metrics_sink=JsonlMetricsSink(metrics_path),
        clock=FakeClock(101, 102, 103, 104, 105),
    )

    with pytest.raises(RuntimeError, match="ASR returned empty transcript"):
        await pipeline.process_turn(_speech())

    assert llm.calls == []
    assert tts.calls == []
    assert playback.calls == []
    record = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert record["turn_id"] == "turn-1"
    assert record["error"] == "RuntimeError: ASR returned empty transcript"
    assert record["timestamps_ns"]["asr_final_ns"] == 102


async def test_process_turn_rejects_provider_results_for_another_turn(
    tmp_path: Path,
) -> None:
    from voice_interaction.orchestration.pipeline import VoicePipeline

    metrics_path = tmp_path / "turns.jsonl"
    received_transcripts: list[Transcript] = []
    pipeline = VoicePipeline(
        asr=FakeAsr(Transcript("other-turn", "Hello", "en", 0.99, completed_ns=80)),
        llm=FakeLlm([]),
        tts=FakeTts(),
        playback=FakePlayback(),
        metrics_sink=JsonlMetricsSink(metrics_path),
        clock=FakeClock(101),
        on_transcript=received_transcripts.append,
    )

    with pytest.raises(ValueError, match="ASR transcript turn_id .* does not match speech turn_id"):
        await pipeline.process_turn(_speech())

    record = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert record["error"] == "ValueError: ASR transcript turn_id 'other-turn' does not match speech turn_id 'turn-1'"
    assert received_transcripts == []
