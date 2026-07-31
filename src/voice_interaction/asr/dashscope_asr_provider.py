"""Low-latency cloud ASR backed by Alibaba Cloud DashScope Recognition."""

from __future__ import annotations

import asyncio
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from time import monotonic_ns
from typing import Any

import numpy as np
import soundfile as sf

from voice_interaction.events import SpeechSegment, Transcript


def _import_recognition() -> Callable[..., Any]:
    """Import DashScope Recognition only when a transcription is requested."""
    from dashscope.audio.asr.recognition import Recognition

    return Recognition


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
    ) -> None:
        if not api_key.strip():
            raise ValueError("DashScopeAsrProvider requires a nonblank api_key")
        self._api_key = api_key
        self._model = model
        self._language_hints = list(language_hints or ["zh", "en"])
        self._workspace = workspace
        self._recognition_factory = recognition_factory
        self._clock = clock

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
        return await asyncio.to_thread(self._transcribe_sync, speech)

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
