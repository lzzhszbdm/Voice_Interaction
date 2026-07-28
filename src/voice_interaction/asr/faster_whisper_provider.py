"""Local final-result ASR backed by faster-whisper."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import os
from pathlib import Path
from time import monotonic_ns
from typing import Any

from voice_interaction.events import SpeechSegment, Transcript


def _import_whisper_model() -> Callable[..., Any]:
    """Import faster-whisper only after its Hugging Face cache is configured."""
    from faster_whisper import WhisperModel

    return WhisperModel


class FasterWhisperAsr:
    """Transcribe completed speech segments with a lazily loaded Whisper model."""

    def __init__(
        self,
        model_name: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str | None = "zh",
        download_root: Path = Path("models/faster-whisper"),
        hf_home: Path = Path("models/huggingface"),
        clock: Callable[[], int] = monotonic_ns,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._compute_type = compute_type
        self._language = language
        self._download_root = download_root
        self._hf_home = hf_home
        self._clock = clock
        self._model: Any | None = None

    async def transcribe(self, speech: SpeechSegment) -> Transcript:
        """Recognize ``speech`` without blocking the event loop."""
        if speech.sample_rate != 16_000:
            raise ValueError(
                "FasterWhisperAsr requires 16 kHz audio; "
                f"received {speech.sample_rate} Hz."
            )
        return await asyncio.to_thread(self._transcribe_sync, speech)

    def _transcribe_sync(self, speech: SpeechSegment) -> Transcript:
        model = self._get_model()
        segments, info = model.transcribe(
            speech.samples,
            language=self._language,
            beam_size=1,
            best_of=1,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        return Transcript(
            turn_id=speech.turn_id,
            text="".join(segment.text for segment in segments).strip(),
            language=info.language,
            language_probability=info.language_probability,
            completed_ns=self._clock(),
        )

    def _get_model(self) -> Any:
        if self._model is None:
            self._download_root.mkdir(parents=True, exist_ok=True)
            self._hf_home.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("HF_HOME", str(self._hf_home))
            whisper_model = _import_whisper_model()
            self._model = whisper_model(
                self._model_name,
                device=self._device,
                compute_type=self._compute_type,
                download_root=str(self._download_root),
            )
        return self._model
