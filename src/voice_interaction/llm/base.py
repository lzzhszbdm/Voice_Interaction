"""Interfaces shared by language-model providers."""

from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Protocol

from voice_interaction.events import TextDelta


class LlmProvider(Protocol):
    """Stream reply text associated with a single interaction turn."""

    async def aclose(self) -> None:
        """Release resources owned by the provider."""

    def stream_reply(
        self,
        turn_id: str,
        user_text: str,
        *,
        history: Sequence[Mapping[str, str]] | None = None,
    ) -> AsyncIterator[TextDelta]:
        """Yield incremental reply text for ``turn_id``."""
