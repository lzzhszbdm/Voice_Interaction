"""Local, single-utterance text-to-speech backed by the Piper CLI."""

from __future__ import annotations

import asyncio
import os
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from time import monotonic_ns

import numpy as np
import soundfile as sf

from voice_interaction.events import AudioBuffer


PiperRunner = Callable[[list[str], str], None]


class PiperTts:
    """Synthesize complete utterances locally with a configured Piper model."""

    def __init__(
        self,
        model_path: str | Path,
        config_path: str | Path,
        executable: str = "piper",
        runner: PiperRunner | None = None,
        clock: Callable[[], int] = monotonic_ns,
    ) -> None:
        self._model_path = Path(model_path)
        self._config_path = Path(config_path)
        self._executable = executable
        self._runner = runner or _run_piper
        self._clock = clock

    async def synthesize(self, turn_id: str, text: str) -> AudioBuffer:
        """Run Piper off the event loop and return its WAV output as mono PCM."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("PiperTts requires nonblank text")
        self._validate_model_files()
        return await asyncio.to_thread(self._synthesize_sync, turn_id, text)

    def _synthesize_sync(self, turn_id: str, text: str) -> AudioBuffer:
        with tempfile.TemporaryDirectory(prefix="voice-piper-") as directory:
            output_path = Path(directory) / "output.wav"
            command = [
                self._executable,
                "--model",
                str(self._model_path),
                "--config",
                str(self._config_path),
                "--output_file",
                str(output_path),
            ]
            self._runner(command, text)
            samples, sample_rate = self._read_mono_wav(output_path)

        return AudioBuffer(
            turn_id=turn_id,
            samples=samples,
            sample_rate=sample_rate,
            generated_ns=self._clock(),
        )

    def _validate_model_files(self) -> None:
        if not self._model_path.is_file():
            raise FileNotFoundError(
                f"Piper model file does not exist: {self._model_path}"
            )
        if not self._config_path.is_file():
            raise FileNotFoundError(
                f"Piper config file does not exist: {self._config_path}"
            )

    @staticmethod
    def _read_mono_wav(output_path: Path) -> tuple[np.ndarray, int]:
        try:
            samples, sample_rate = sf.read(
                output_path,
                dtype="float32",
                always_2d=True,
            )
        except (OSError, RuntimeError) as error:
            raise RuntimeError(
                f"Piper did not produce a readable WAV file: {output_path}"
            ) from error
        return np.ascontiguousarray(samples.mean(axis=1, dtype=np.float32)), sample_rate


def _run_piper(command: list[str], text: str) -> None:
    """Execute Piper and surface process failures with actionable context."""
    try:
        child_environment = os.environ.copy()
        # Piper is a Python CLI on Windows; force its stdin to decode UTF-8
        # instead of inheriting the system GBK code page.
        child_environment["PYTHONIOENCODING"] = "utf-8"
        completed = subprocess.run(
            command,
            input=text,
            text=True,
            encoding="utf-8",
            env=child_environment,
            capture_output=True,
            check=False,
        )
    except OSError as error:
        raise RuntimeError(
            f"Could not start Piper executable '{command[0]}': {error}"
        ) from error

    if completed.returncode != 0:
        detail = completed.stderr.strip()
        suffix = f": {detail}" if detail else ""
        raise RuntimeError(
            f"Piper synthesis failed with exit code {completed.returncode}{suffix}"
        )
