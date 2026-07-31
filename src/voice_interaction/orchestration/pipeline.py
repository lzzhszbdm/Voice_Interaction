"""Minimal serial orchestration for one voice interaction turn."""

from __future__ import annotations

from collections.abc import Callable
from time import monotonic_ns

from voice_interaction.asr.base import AsrProvider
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
        clock: Callable[[], int] = monotonic_ns,
        on_transcript: Callable[[Transcript], None] | None = None,
        on_reply_delta: Callable[[TextDelta], None] | None = None,
    ) -> None:
        self._asr = asr
        self._llm = llm
        self._tts = tts
        self._playback = playback
        self._metrics_sink = metrics_sink
        self._max_reply_chunk_chars = max_reply_chunk_chars
        self._clock = clock
        self._on_transcript = on_transcript
        self._on_reply_delta = on_reply_delta

    async def process_turn(self, speech: SpeechSegment) -> TurnMetrics:
        """Process ``speech`` and persist one metrics record, even on failure."""
        metrics = TurnMetrics(turn_id=speech.turn_id)
        metrics.mark("speech_started_ns", speech.speech_started_ns)
        metrics.mark("last_voice_ns", speech.last_voice_ns)
        metrics.mark("endpoint_detected_ns", speech.endpoint_detected_ns)

        try:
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
            metrics.mark("llm_request_ns", self._clock())
            received_first_token = False
            received_first_audio = False
            started_playback = False

            async for delta in self._llm.stream_reply(speech.turn_id, transcript.text):
                self._require_matching_turn_id("LLM delta", delta.turn_id, speech.turn_id)
                if delta.text and not received_first_token:
                    metrics.mark("llm_first_token_ns", self._clock())
                    received_first_token = True
                if self._on_reply_delta is not None:
                    self._on_reply_delta(delta)
                metrics.reply_text += delta.text
                for sentence in chunker.push(delta.text):
                    received_first_audio, started_playback = await self._speak_sentence(
                        turn_id=speech.turn_id,
                        sentence=sentence,
                        metrics=metrics,
                        received_first_audio=received_first_audio,
                        started_playback=started_playback,
                    )

            for sentence in chunker.flush():
                received_first_audio, started_playback = await self._speak_sentence(
                    turn_id=speech.turn_id,
                    sentence=sentence,
                    metrics=metrics,
                    received_first_audio=received_first_audio,
                    started_playback=started_playback,
                )
        except Exception as error:
            metrics.error = f"{type(error).__name__}: {error}"
            self._metrics_sink.write(metrics)
            raise

        self._metrics_sink.write(metrics)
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
