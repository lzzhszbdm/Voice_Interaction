"""Interfaces shared by text-to-speech providers."""

from typing import Protocol

from voice_interaction.events import AudioBuffer


class TtsProvider(Protocol):
    """Synthesize one complete reply for an interaction turn."""

    async def synthesize(self, turn_id: str, text: str) -> AudioBuffer:
        """Return synthesized audio for ``turn_id`` and ``text``."""
