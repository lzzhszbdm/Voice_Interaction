"""Interfaces shared by text-to-speech providers."""

from collections.abc import AsyncIterator
from typing import Protocol

from voice_interaction.events import AudioBuffer


class TtsProvider(Protocol):
    """Synthesize text for one interaction turn."""

    async def synthesize(self, turn_id: str, text: str) -> AudioBuffer:
        """Return synthesized audio for ``turn_id`` and ``text``."""

    def stream_synthesize(
        self, turn_id: str, text: str
    ) -> AsyncIterator[AudioBuffer]:
        """Yield playable audio chunks as soon as they are available."""
