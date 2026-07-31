"""Interfaces shared by automatic speech recognition providers."""

from collections.abc import AsyncIterator
from typing import Protocol

from voice_interaction.events import AudioFrame, AsrUpdate, SpeechSegment, Transcript


class AsrProvider(Protocol):
    """Recognize the completed speech segment for one interaction turn."""

    async def transcribe(self, speech: SpeechSegment) -> Transcript:
        """Return the final transcript for ``speech``."""


class RealtimeAsrSession(Protocol):
    """Provider-neutral lifecycle for streaming audio to cloud ASR."""

    async def start(self) -> None:
        """Open the remote recognition session."""

    async def send_frame(self, frame: AudioFrame) -> None:
        """Send one captured audio frame to the remote session."""

    def updates(self) -> AsyncIterator[AsrUpdate]:
        """Yield interim and final transcript updates in callback order."""

    async def finish(self) -> Transcript:
        """Stop the session and return its final transcript."""

    async def cancel(self) -> None:
        """Stop the session without allowing queued results to escape."""


class RealtimeAsrProvider(Protocol):
    """Optional capability implemented by providers with realtime ASR."""

    def create_realtime_session(self, turn_id: str) -> RealtimeAsrSession:
        """Create a new session for one interaction turn."""
