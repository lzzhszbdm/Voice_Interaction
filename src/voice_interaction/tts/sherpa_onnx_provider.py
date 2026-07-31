"""Local text-to-speech backed by a Sherpa-ONNX VITS model."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from pathlib import Path
from time import monotonic_ns
from typing import Any

import numpy as np

from voice_interaction.events import AudioBuffer


def _import_sherpa_onnx() -> Any:
    """Import Sherpa-ONNX only when a nonblank utterance is synthesized."""
    import sherpa_onnx

    return sherpa_onnx


class SherpaOnnxTts:
    """Synthesize complete utterances with a local Sherpa-ONNX VITS model."""

    _UNSUPPORTED_TILDE_PATTERN = re.compile(r"[~～]+")

    def __init__(
        self,
        model_path: str | Path,
        tokens_path: str | Path,
        lexicon_path: str | Path | None = None,
        data_dir: str | Path | None = None,
        num_threads: int = 2,
        speed: float = 1.0,
        speaker_id: int = 10,
        tts_factory: Callable[[Any], Any] | None = None,
        clock: Callable[[], int] = monotonic_ns,
    ) -> None:
        if num_threads < 1:
            raise ValueError("SherpaOnnxTts num_threads must be at least 1")
        if not 0.5 <= speed <= 2.0:
            raise ValueError("SherpaOnnxTts speed must be between 0.5 and 2.0")
        if speaker_id < 0:
            raise ValueError("SherpaOnnxTts speaker_id must be non-negative")
        self._model_path = Path(model_path)
        self._tokens_path = Path(tokens_path)
        self._lexicon_path = Path(lexicon_path) if lexicon_path else None
        self._data_dir = Path(data_dir) if data_dir else None
        self._num_threads = num_threads
        self._speed = speed
        self._speaker_id = speaker_id
        self._tts_factory = tts_factory
        self._clock = clock
        self._tts: Any | None = None

    async def synthesize(self, turn_id: str, text: str) -> AudioBuffer:
        """Generate mono PCM without blocking the event loop."""
        normalized_text = self._normalize_text(text)
        if not normalized_text:
            return AudioBuffer(
                turn_id=turn_id,
                samples=np.array([], dtype=np.float32),
                sample_rate=22_050,
                generated_ns=self._clock(),
            )
        return await asyncio.to_thread(
            self._synthesize_sync, turn_id, normalized_text
        )

    @classmethod
    def _normalize_text(cls, text: object) -> str:
        if not isinstance(text, str):
            return ""
        return cls._UNSUPPORTED_TILDE_PATTERN.sub("", text).strip()

    def _synthesize_sync(self, turn_id: str, text: str) -> AudioBuffer:
        tts = self._get_tts()
        generated = tts.generate(
            text,
            sid=self._speaker_id,
            speed=self._speed,
        )
        samples = np.ascontiguousarray(
            np.asarray(generated.samples, dtype=np.float32).reshape(-1),
        )
        return AudioBuffer(
            turn_id=turn_id,
            samples=samples,
            sample_rate=int(generated.sample_rate),
            generated_ns=self._clock(),
        )

    def _get_tts(self) -> Any:
        if self._tts is not None:
            return self._tts
        if not self._model_path.is_file():
            raise FileNotFoundError(
                f"Sherpa-ONNX TTS model file does not exist: {self._model_path}"
            )
        if not self._tokens_path.is_file():
            raise FileNotFoundError(
                f"Sherpa-ONNX TTS tokens file does not exist: {self._tokens_path}"
            )
        if self._lexicon_path is not None and not self._lexicon_path.is_file():
            raise FileNotFoundError(
                "Sherpa-ONNX TTS lexicon file does not exist: "
                f"{self._lexicon_path}"
            )

        sherpa_onnx = _import_sherpa_onnx()
        vits_config = sherpa_onnx.OfflineTtsVitsModelConfig(
            model=str(self._model_path),
            lexicon=str(self._lexicon_path) if self._lexicon_path else "",
            tokens=str(self._tokens_path),
            data_dir=str(self._data_dir) if self._data_dir is not None else "",
        )
        model_config = sherpa_onnx.OfflineTtsModelConfig(
            vits=vits_config,
            num_threads=self._num_threads,
        )
        config = sherpa_onnx.OfflineTtsConfig(model=model_config)
        if not config.validate():
            raise ValueError(
                "Invalid Sherpa-ONNX TTS configuration; check model and token files"
            )
        factory = self._tts_factory or sherpa_onnx.OfflineTts
        self._tts = factory(config)
        return self._tts
