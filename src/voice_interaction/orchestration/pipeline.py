"""Minimal serial orchestration for one voice interaction turn."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from time import monotonic_ns

from voice_interaction.asr.base import AsrProvider
from voice_interaction.conversation import ConversationContext
from voice_interaction.events import AudioBuffer, SpeechSegment, TextDelta, Transcript
from voice_interaction.llm.base import LlmProvider
from voice_interaction.metrics import JsonlMetricsSink, TurnMetrics
from voice_interaction.text import SentenceChunker
from voice_interaction.tts.base import TtsProvider


class VoicePipeline:
    """Run ASR, streamed LLM text, TTS, and playback for one completed segment.

    The MVP deliberately processes each emitted sentence serially. This keeps a
    complete per-turn record while allowing speech to start once the LLM emits
    its first complete sentence.
    """

    def __init__(
        self,
        *,
        asr: AsrProvider,
        llm: LlmProvider,
        tts: TtsProvider,
        playback: object,
        metrics_sink: JsonlMetricsSink,
        max_reply_chunk_chars: int = 24,
        first_tts_max_wait_ms: int = 180,
        clock: Callable[[], int] = monotonic_ns,
        on_transcript: Callable[[Transcript], None] | None = None,
        on_reply_delta: Callable[[TextDelta], None] | None = None,
        metadata: Mapping[str, object] | None = None,
        context: ConversationContext | None = None,
    ) -> None:
        self._asr = asr
        self._llm = llm
        self._tts = tts
        self._playback = playback
        self._metrics_sink = metrics_sink
        self._max_reply_chunk_chars = max_reply_chunk_chars
        if (
            isinstance(first_tts_max_wait_ms, bool)
            or not isinstance(first_tts_max_wait_ms, int)
            or not 20 <= first_tts_max_wait_ms <= 2_000
        ):
            raise ValueError("first_tts_max_wait_ms must be between 20 and 2000")
        self._first_tts_max_wait_seconds = first_tts_max_wait_ms / 1_000
        self._clock = clock
        self._on_transcript = on_transcript
        self._on_reply_delta = on_reply_delta
        self._context = context or ConversationContext()
        self._metadata = dict(metadata or {})
        self._metadata["conversation_id"] = self._context.conversation_id
        self._cancelled_turns: set[str] = set()

    async def aclose(self) -> None:
        """Release playback resources owned by this pipeline."""
        close = getattr(self._playback, "close", None)
        if callable(close):
            await asyncio.to_thread(close)

    def create_realtime_asr_session(self, turn_id: str) -> object | None:
        """Return the optional realtime ASR session for one reserved turn."""
        create_session = getattr(self._asr, "create_realtime_session", None)
        if not callable(create_session):
            return None
        return create_session(turn_id)

    @property
    def conversation_id(self) -> str:
        """Return the ID shared by all turns processed by this pipeline."""
        return self._context.conversation_id

    def cancel_turn(self, turn_id: str) -> None:
        """Stop playback for ``turn_id`` once, so a new user turn can take over."""
        if turn_id in self._cancelled_turns:
            return
        self._cancelled_turns.add(turn_id)
        cancel_turn = getattr(self._playback, "cancel_turn", None)
        if callable(cancel_turn):
            try:
                cancel_turn(turn_id)
            except Exception:
                pass

    async def process_turn(
        self,
        speech: SpeechSegment,
        *,
        transcript: Transcript | None = None,
        asr_timestamps_ns: Mapping[str, int] | None = None,
    ) -> TurnMetrics:
        """Process ``speech`` and persist one metrics record, even on failure."""
        metrics = TurnMetrics(turn_id=speech.turn_id, metadata=dict(self._metadata))
        metrics.mark("speech_started_ns", speech.speech_started_ns)
        metrics.mark("last_voice_ns", speech.last_voice_ns)
        metrics.mark("endpoint_detected_ns", speech.endpoint_detected_ns)

        stage = "asr"
        try:
            if transcript is None:
                metrics.mark("asr_request_started_ns", self._clock())
            else:
                transcript_timestamps = asr_timestamps_ns or getattr(
                    transcript, "timings_ns", {}
                )
                for name in (
                    "asr_request_started_ns",
                    "asr_first_interim_ns",
                    "asr_finish_requested_ns",
                    "asr_final_callback_ns",
                    "asr_session_closed_ns",
                ):
                    timestamp_ns = transcript_timestamps.get(name)
                    if timestamp_ns is not None:
                        metrics.mark(name, timestamp_ns)
            if transcript is None:
                transcript = await self._asr.transcribe(speech)
            self._require_matching_turn_id(
                "ASR transcript", transcript.turn_id, speech.turn_id
            )
            metrics.mark("asr_final_ns", self._clock())
            if not transcript.text.strip():
                raise RuntimeError("ASR returned empty transcript")
            metrics.transcript = transcript.text
            if self._on_transcript is not None:
                self._on_transcript(transcript)

            chunker = SentenceChunker(max_chars=self._max_reply_chunk_chars)
            stage = "llm"
            llm_request_ns = self._clock()
            metrics.mark("llm_request_started_ns", llm_request_ns)
            metrics.mark("llm_request_ns", llm_request_ns)
            history = self._context.messages()
            received_first_token = False
            received_first_audio = False
            started_playback = False
            streaming_tts = callable(getattr(self._tts, "stream_synthesize", None))
            streaming_playback = callable(getattr(self._playback, "play_stream", None))
            sentence_queue: asyncio.Queue[object] | None = None
            worker_task: asyncio.Task[None] | None = None
            flush_timer_task: asyncio.Task[None] | None = None
            sentence_enqueue_lock = asyncio.Lock()
            sentence_end = object()

            if streaming_tts and streaming_playback:
                sentence_queue = asyncio.Queue(maxsize=2)

                async def tts_worker() -> None:
                    nonlocal received_first_audio, started_playback, stage
                    while True:
                        sentence = await sentence_queue.get()
                        try:
                            if sentence is sentence_end:
                                return
                            if not isinstance(sentence, str):
                                raise TypeError("TTS sentence queue contained non-text data")
                            stage = "tts"
                            received_first_audio, started_playback = await self._speak_sentence(
                                turn_id=speech.turn_id,
                                sentence=sentence,
                                metrics=metrics,
                                received_first_audio=received_first_audio,
                                started_playback=started_playback,
                            )
                        finally:
                            sentence_queue.task_done()

                worker_task = asyncio.create_task(tts_worker())

            async def enqueue_sentences(sentences: list[str]) -> None:
                if sentence_queue is None:
                    return
                async with sentence_enqueue_lock:
                    for sentence in sentences:
                        await sentence_queue.put(sentence)

            async def flush_after_timeout() -> None:
                await asyncio.sleep(self._first_tts_max_wait_seconds)
                await enqueue_sentences(chunker.flush())

            def schedule_flush_timer() -> None:
                nonlocal flush_timer_task
                if sentence_queue is None or not chunker.has_pending:
                    return
                if flush_timer_task is None or flush_timer_task.done():
                    flush_timer_task = asyncio.create_task(flush_after_timeout())

            async def cancel_flush_timer() -> None:
                nonlocal flush_timer_task
                if flush_timer_task is None:
                    return
                if not flush_timer_task.done():
                    flush_timer_task.cancel()
                await asyncio.gather(flush_timer_task, return_exceptions=True)
                flush_timer_task = None

            try:
                async for delta in self._llm.stream_reply(
                    speech.turn_id,
                    transcript.text,
                    history=history,
                ):
                    self._require_matching_turn_id("LLM delta", delta.turn_id, speech.turn_id)
                    if delta.text and not received_first_token:
                        first_token_ns = self._clock()
                        metrics.mark("llm_response_started_ns", first_token_ns)
                        metrics.mark("llm_first_token_ns", first_token_ns)
                        received_first_token = True
                    if self._on_reply_delta is not None:
                        self._on_reply_delta(delta)
                    metrics.reply_text += delta.text
                    sentences = chunker.push(delta.text)
                    if sentences and sentence_queue is not None:
                        await cancel_flush_timer()
                    for sentence in sentences:
                        if sentence_queue is None:
                            stage = "tts"
                            received_first_audio, started_playback = await self._speak_sentence(
                                turn_id=speech.turn_id,
                                sentence=sentence,
                                metrics=metrics,
                                received_first_audio=received_first_audio,
                                started_playback=started_playback,
                            )
                    if sentence_queue is not None:
                        await enqueue_sentences(sentences)
                        schedule_flush_timer()

                metrics.mark("llm_completed_ns", self._clock())
                await cancel_flush_timer()
                for sentence in chunker.flush():
                    if sentence_queue is None:
                        stage = "tts"
                        received_first_audio, started_playback = await self._speak_sentence(
                            turn_id=speech.turn_id,
                            sentence=sentence,
                            metrics=metrics,
                            received_first_audio=received_first_audio,
                            started_playback=started_playback,
                        )
                    else:
                        await enqueue_sentences([sentence])

                if sentence_queue is not None and worker_task is not None:
                    await enqueue_sentences([sentence_end])
                    await worker_task
                if not metrics.reply_text.strip():
                    raise RuntimeError("LLM returned empty reply")
            except BaseException:
                await cancel_flush_timer()
                if worker_task is not None and not worker_task.done():
                    worker_task.cancel()
                if worker_task is not None:
                    await asyncio.gather(worker_task, return_exceptions=True)
                raise
        except asyncio.CancelledError:
            self.cancel_turn(speech.turn_id)
            metrics.mark("playback_stopped_ns", self._clock())
            metrics.error = "CancelledError: turn interrupted"
            metrics.failure_stage = stage
            self._metrics_sink.write(metrics)
            raise
        except Exception as error:
            self.cancel_turn(speech.turn_id)
            metrics.mark("playback_stopped_ns", self._clock())
            metrics.error = f"{type(error).__name__}: {error}"
            metrics.failure_stage = stage
            self._metrics_sink.write(metrics)
            raise

        self._cancelled_turns.discard(speech.turn_id)
        metrics.mark("turn_completed_ns", self._clock())
        self._metrics_sink.write(metrics)
        self._context.commit(metrics.transcript, metrics.reply_text)
        return metrics

    async def _speak_sentence(
        self,
        *,
        turn_id: str,
        sentence: str,
        metrics: TurnMetrics,
        received_first_audio: bool,
        started_playback: bool,
    ) -> tuple[bool, bool]:
        if not received_first_audio:
            metrics.mark("tts_request_started_ns", self._clock())

        stream_synthesize = getattr(self._tts, "stream_synthesize", None)
        play_stream = getattr(self._playback, "play_stream", None)
        if callable(stream_synthesize) and callable(play_stream):
            first_audio_seen = False

            async def audio_chunks():
                nonlocal first_audio_seen
                async for audio in stream_synthesize(turn_id, sentence):
                    self._require_matching_turn_id("TTS audio", audio.turn_id, turn_id)
                    if not first_audio_seen:
                        if "tts_first_audio_ns" not in metrics.timestamps_ns:
                            first_audio_ns = self._clock()
                            metrics.mark("tts_first_audio_ns", first_audio_ns)
                            metrics.mark("tts_first_chunk_ns", first_audio_ns)
                        first_audio_seen = True
                    yield audio
                if first_audio_seen and "tts_completed_ns" not in metrics.timestamps_ns:
                    metrics.mark("tts_completed_ns", self._clock())

            await play_stream(turn_id, audio_chunks())
            if not first_audio_seen:
                raise RuntimeError("TTS stream returned no audio")
            received_first_audio = True

            queue_first_write_ns = getattr(
                self._playback, "queue_first_write_ns", None
            )
            if (
                isinstance(queue_first_write_ns, int)
                and "playback_queue_first_write_ns" not in metrics.timestamps_ns
            ):
                metrics.mark("playback_queue_first_write_ns", queue_first_write_ns)
            device_started_ns = getattr(self._playback, "device_started_ns", None)
            if (
                isinstance(device_started_ns, int)
                and "playback_device_started_ns" not in metrics.timestamps_ns
            ):
                metrics.mark("playback_device_started_ns", device_started_ns)
            if not started_playback:
                playback_started_ns = device_started_ns or queue_first_write_ns
                if not isinstance(playback_started_ns, int):
                    playback_started_ns = self._clock()
                metrics.mark("playback_started_ns", playback_started_ns)
                started_playback = True
            return received_first_audio, started_playback

        audio = await self._tts.synthesize(turn_id, sentence)
        self._require_matching_turn_id("TTS audio", audio.turn_id, turn_id)
        if not received_first_audio:
            first_audio_ns = self._clock()
            metrics.mark("tts_first_audio_ns", first_audio_ns)
            metrics.mark("tts_first_chunk_ns", first_audio_ns)
            metrics.mark("tts_completed_ns", first_audio_ns)
            received_first_audio = True
        if not started_playback:
            playback_started_ns = self._clock()
            metrics.mark("playback_queue_first_write_ns", playback_started_ns)
            metrics.mark("playback_started_ns", playback_started_ns)
            started_playback = True
        await self._play(audio)
        return received_first_audio, started_playback

    async def _play(self, audio: AudioBuffer) -> None:
        await self._playback.play(audio)

    @staticmethod
    def _require_matching_turn_id(stage: str, actual: str, expected: str) -> None:
        if actual != expected:
            raise ValueError(
                f"{stage} turn_id {actual!r} does not match speech turn_id {expected!r}"
            )
