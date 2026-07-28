"""Interfaces shared by automatic speech recognition providers."""

from typing import Protocol

from voice_interaction.events import SpeechSegment, Transcript


class AsrProvider(Protocol):
    """Recognize the completed speech segment for one interaction turn."""

    async def transcribe(self, speech: SpeechSegment) -> Transcript:
        """Return the final transcript for ``speech``."""
