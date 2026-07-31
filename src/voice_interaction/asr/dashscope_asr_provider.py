"""Low-latency cloud ASR backed by Alibaba Cloud DashScope Recognition."""

from __future__ import annotations

import asyncio
import re
import tempfile
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from pathlib import Path
from time import monotonic_ns
from typing import Any

import numpy as np
import soundfile as sf

from voice_interaction.events import AudioFrame, AsrUpdate, SpeechSegment, Transcript


def _import_recognition() -> Callable[..., Any]:
    """Import DashScope Recognition only when a transcription is requested."""
    from dashscope.audio.asr.recognition import Recognition

    return Recognition


_SESSION_END = object()


class _RealtimeCallback:
    """Bridge DashScope's worker-thread callbacks into one session."""

    def __init__(self, session: "DashScopeRealtimeAsrSession") -> None:
        self._session = session

    def on_open(self) -> None:
        return None

    def on_event(self, result: Any) -> None:
        self._session._on_event(result)

    def on_complete(self) -> None:
        self._session._on_complete()

    def on_error(self, result: Any) -> None:
        self._session._on_error(result)

    def on_close(self) -> None:
        self._session._on_close()


class DashScopeRealtimeAsrSession:
    """Adapt DashScope Recognition's threaded callback API to asyncio."""

    def __init__(
        self,
        *,
        turn_id: str,
        api_key: str,
        model: str,
        language_hints: Sequence[str],
        workspace: str | None,
        recognition_factory: Callable[..., Any] | None,
        clock: Callable[[], int],
    ) -> None:
        if not turn_id.strip():
            raise ValueError("turn_id must be nonblank")
        self._turn_id = turn_id
        self._api_key = api_key
        self._model = model
        self._language_hints = list(language_hints)
        self._workspace = workspace
        self._recognition_factory = recognition_factory
        self._clock = clock
        self._loop: asyncio.AbstractEventLoop | None = None
        self._recognition: Any | None = None
        self._queue: asyncio.Queue[object] = asyncio.Queue()
        self._done = asyncio.Event()
        self._started = False
        self._finishing = False
        self._cancelled = False
        self._error: RuntimeError | None = None
        self._final_text = ""
        self._current_text = ""
        self._last_update: tuple[str, bool] | None = None
        self._timestamps_ns: dict[str, int] = {}

    @property
    def timings_ns(self) -> dict[str, int]:
        """Return local monotonic boundaries observed by the realtime session."""
        return dict(self._timestamps_ns)

    async def start(self) -> None:
        """Create and start the cloud session."""
        if self._started:
            raise RuntimeError("ASR realtime session has already started")
        if self._cancelled:
            raise RuntimeError("ASR realtime session has been cancelled")
        self._timestamps_ns.setdefault("asr_request_started_ns", self._clock())
        self._loop = asyncio.get_running_loop()
        callback = _RealtimeCallback(self)
        recognition_factory = self._recognition_factory or _import_recognition()
        self._recognition = recognition_factory(
            model=self._model,
            callback=callback,
            format="pcm",
            sample_rate=16_000,
            workspace=self._workspace,
            api_key=self._api_key,
            language_hints=self._language_hints or None,
        )
        await asyncio.to_thread(self._recognition.start)
        self._started = True

    async def send_frame(self, frame: AudioFrame) -> None:
        """Convert one local frame to PCM16 once at the cloud boundary."""
        self._require_started()
        if frame.sample_rate != 16_000:
            raise ValueError(
                "DashScope realtime ASR requires 16 kHz audio; "
                f"received {frame.sample_rate} Hz."
            )
        if self._finishing or self._cancelled:
            raise RuntimeError("ASR realtime session is no longer accepting audio")
        samples = np.clip(frame.samples, -1.0, 1.0)
        pcm16 = np.where(
            samples >= 1.0,
            32_767,
            np.rint(samples * 32_768),
        ).astype(np.int16)
        await asyncio.to_thread(self._recognition.send_audio_frame, pcm16.tobytes())

    async def updates(self) -> AsyncIterator[AsrUpdate]:
        """Yield callback results until the remote session is complete."""
        while True:
            item = await self._queue.get()
            if item is _SESSION_END:
                if self._error is not None:
                    raise self._error
                return
            if isinstance(item, AsrUpdate):
                yield item

    async def finish(self) -> Transcript:
        """Stop recognition and return the latest stable transcript."""
        self._require_started()
        if self._cancelled:
            raise RuntimeError("ASR realtime session has been cancelled")
        if not self._done.is_set():
            self._finishing = True
            self._timestamps_ns.setdefault("asr_finish_requested_ns", self._clock())
            await asyncio.to_thread(self._recognition.stop)
            await asyncio.sleep(0)
            if not self._done.is_set():
                self._complete_on_loop()
        await self._done.wait()
        if self._error is not None:
            raise self._error
        return Transcript(
            turn_id=self._turn_id,
            text=self._final_text.strip(),
            language=self._language_hints[0] if self._language_hints else None,
            language_probability=None,
            completed_ns=self._clock(),
            timings_ns=self.timings_ns,
        )

    async def cancel(self) -> None:
        """Stop recognition and discard every update not already consumed."""
        if self._done.is_set():
            return
        self._cancelled = True
        self._finishing = True
        recognition = self._recognition
        if self._started and recognition is not None:
            cancel = getattr(recognition, "cancel", None)
            stop = cancel if callable(cancel) else recognition.stop
            await asyncio.to_thread(stop)
        self._drain_queue()
        self._complete_on_loop()

    def _require_started(self) -> None:
        if not self._started or self._recognition is None:
            raise RuntimeError("ASR realtime session has not started")

    def _on_event(self, result: Any) -> None:
        if self._cancelled or self._done.is_set():
            return
        sentences = result.get_sentence()
        if isinstance(sentences, Mapping):
            sentences = [sentences]
        if not isinstance(sentences, Sequence) or isinstance(
            sentences, (str, bytes, bytearray)
        ):
            return
        for sentence in sentences:
            if not isinstance(sentence, Mapping) or sentence.get("heartbeat"):
                continue
            text = self._clean_text(str(sentence.get("text", "")))
            if not text:
                continue
            is_final = sentence.get("end_time") is not None
            if is_final:
                self._timestamps_ns.setdefault("asr_final_callback_ns", self._clock())
            elif "asr_first_interim_ns" not in self._timestamps_ns:
                self._timestamps_ns["asr_first_interim_ns"] = self._clock()
            if is_final:
                self._final_text += text
                self._current_text = ""
                update_text = self._final_text
            else:
                self._current_text = text
                update_text = self._final_text + self._current_text
            self._emit_update(update_text, is_final)

    def _on_complete(self) -> None:
        self._call_on_loop(self._complete_on_loop)

    def _on_error(self, result: Any) -> None:
        code = getattr(result, "code", None)
        message = getattr(result, "message", None) or code or "unknown error"
        self._error = RuntimeError(f"DashScope realtime ASR request failed: {message}")
        self._call_on_loop(self._complete_on_loop)

    def _on_close(self) -> None:
        if self._finishing or self._cancelled:
            self._call_on_loop(self._complete_on_loop)

    def _emit_update(self, text: str, is_final: bool) -> None:
        key = (text, is_final)
        if key == self._last_update or self._loop is None:
            return
        self._last_update = key
        update = AsrUpdate(
            turn_id=self._turn_id,
            text=text,
            is_final=is_final,
            received_ns=self._clock(),
        )
        self._call_on_loop(lambda: self._queue.put_nowait(update))

    def _call_on_loop(self, callback: Callable[[], None]) -> None:
        if self._loop is None:
            return
        try:
            self._loop.call_soon_threadsafe(callback)
        except RuntimeError:
            return

    def _complete_on_loop(self) -> None:
        if self._done.is_set():
            return
        if not self._cancelled and self._current_text:
            self._final_text += self._current_text
            self._current_text = ""
            update = AsrUpdate(
                turn_id=self._turn_id,
                text=self._final_text,
                is_final=True,
                received_ns=self._clock(),
            )
            if (self._final_text, True) != self._last_update:
                self._last_update = (self._final_text, True)
                self._queue.put_nowait(update)
        self._done.set()
        self._timestamps_ns.setdefault("asr_session_closed_ns", self._clock())
        self._queue.put_nowait(_SESSION_END)

    def _drain_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                return

    @classmethod
    def _clean_text(cls, text: str) -> str:
        return DashScopeAsrProvider._clean_text(text)


class DashScopeAsrProvider:
    """Transcribe one completed speech segment without batch-task polling."""

    _SPECIAL_TOKEN_PATTERN = re.compile(r"<\|/?(?:Speech|/Speech)\|>")

    def __init__(
        self,
        api_key: str,
        model: str = "sensevoice-v1",
        language_hints: Sequence[str] | None = None,
        workspace: str | None = None,
        recognition_factory: Callable[..., Any] | None = None,
        clock: Callable[[], int] = monotonic_ns,
        realtime_enabled: bool = False,
    ) -> None:
        if not api_key.strip():
            raise ValueError("DashScopeAsrProvider requires a nonblank api_key")
        self._api_key = api_key
        self._model = model
        self._language_hints = list(language_hints or ["zh", "en"])
        self._workspace = workspace
        self._recognition_factory = recognition_factory
        self._clock = clock
        self._realtime_enabled = realtime_enabled

    def create_realtime_session(
        self,
        turn_id: str,
    ) -> DashScopeRealtimeAsrSession:
        """Create an opt-in realtime session for one interaction turn."""
        return DashScopeRealtimeAsrSession(
            turn_id=turn_id,
            api_key=self._api_key,
            model=self._model,
            language_hints=self._language_hints,
            workspace=self._workspace,
            recognition_factory=self._recognition_factory,
            clock=self._clock,
        )

    async def transcribe(self, speech: SpeechSegment) -> Transcript:
        """Recognize ``speech`` without blocking the event loop."""
        if speech.sample_rate != 16_000:
            raise ValueError(
                "DashScopeAsrProvider requires 16 kHz audio; "
                f"received {speech.sample_rate} Hz."
            )
        if speech.samples.size == 0:
            return Transcript(
                turn_id=speech.turn_id,
                text="",
                language=self._language_hints[0] if self._language_hints else None,
                language_probability=None,
                completed_ns=self._clock(),
            )
        if self._realtime_enabled:
            return await self._transcribe_realtime(speech)
        return await asyncio.to_thread(self._transcribe_sync, speech)

    async def _transcribe_realtime(self, speech: SpeechSegment) -> Transcript:
        session = self.create_realtime_session(speech.turn_id)
        await session.start()
        try:
            await session.send_frame(
                AudioFrame(
                    samples=speech.samples,
                    sample_rate=speech.sample_rate,
                    captured_ns=speech.speech_started_ns,
                    sequence=0,
                )
            )
            return await session.finish()
        except BaseException:
            await session.cancel()
            raise

    def _transcribe_sync(self, speech: SpeechSegment) -> Transcript:
        with tempfile.TemporaryDirectory(prefix="voice-dashscope-") as directory:
            audio_path = Path(directory) / "input.wav"
            sf.write(
                audio_path,
                speech.samples,
                speech.sample_rate,
                subtype="PCM_16",
            )
            recognition_kwargs: dict[str, object] = {
                "model": self._model,
                "callback": None,
                "format": "wav",
                "sample_rate": speech.sample_rate,
                "workspace": self._workspace,
                "api_key": self._api_key,
                "language_hints": self._language_hints or None,
            }
            recognition_factory = self._recognition_factory or _import_recognition()
            recognition = recognition_factory(**recognition_kwargs)
            response = recognition.call(str(audio_path))

        self._raise_for_response_error(response)
        return Transcript(
            turn_id=speech.turn_id,
            text=self._clean_text(self._extract_text(response)),
            language=self._language_hints[0] if self._language_hints else None,
            language_probability=None,
            completed_ns=self._clock(),
        )

    @staticmethod
    def _raise_for_response_error(response: Any) -> None:
        status_code = getattr(response, "status_code", 200)
        code = getattr(response, "code", None)
        if (status_code is not None and int(status_code) != 200) or code:
            message = getattr(response, "message", None) or code or "unknown error"
            raise RuntimeError(f"DashScope ASR request failed: {message}")

    @staticmethod
    def _extract_text(response: Any) -> str:
        sentences = response.get_sentence()
        if isinstance(sentences, Mapping):
            sentences = [sentences]
        if not isinstance(sentences, Sequence) or isinstance(
            sentences, (str, bytes, bytearray)
        ):
            return ""
        return "".join(
            str(sentence.get("text", ""))
            for sentence in sentences
            if isinstance(sentence, Mapping)
        ).strip()

    @classmethod
    def _clean_text(cls, text: str) -> str:
        return cls._SPECIAL_TOKEN_PATTERN.sub("", text).strip()
