"""In-memory conversation history for one voice-mvp process."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    """One complete user question and assistant answer."""

    user_text: str
    assistant_text: str
    speaker_id: str | None = None
    speaker_label: str | None = None


class ConversationContext:
    """Keep bounded, successfully completed turns for one process session."""

    def __init__(
        self,
        *,
        conversation_id: str | None = None,
        max_turns: int = 8,
        max_chars: int = 8_000,
    ) -> None:
        if isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 1:
            raise ValueError("max_turns must be a positive integer")
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
            raise ValueError("max_chars must be a positive integer")
        self._conversation_id = conversation_id or f"conversation-{uuid4().hex}"
        self._max_turns = max_turns
        self._max_chars = max_chars
        self._turns: list[ConversationTurn] = []

    @property
    def conversation_id(self) -> str:
        return self._conversation_id

    def messages(self) -> list[dict[str, str]]:
        """Return a new OpenAI-compatible message list for committed history."""
        return [
            {"role": role, "content": content}
            for turn in self._turns
            for role, content in (
                ("user", self._format_user_text(turn)),
                ("assistant", turn.assistant_text),
            )
        ]

    def commit(
        self,
        user_text: str,
        assistant_text: str,
        *,
        speaker_id: str | None = None,
        speaker_label: str | None = None,
    ) -> None:
        """Append one complete turn and remove oldest complete turns as needed."""
        if not isinstance(user_text, str) or not user_text.strip():
            raise ValueError("user_text must be a nonblank string")
        if not isinstance(assistant_text, str) or not assistant_text.strip():
            raise ValueError("assistant_text must be a nonblank string")
        if speaker_id is not None and (
            not isinstance(speaker_id, str) or not speaker_id.strip()
        ):
            raise ValueError("speaker_id must be a nonblank string or None")
        if speaker_label is not None and (
            not isinstance(speaker_label, str) or not speaker_label.strip()
        ):
            raise ValueError("speaker_label must be a nonblank string or None")
        if speaker_id is not None and speaker_label is None:
            raise ValueError("speaker_label is required when speaker_id is set")
        self._turns.append(
            ConversationTurn(user_text, assistant_text, speaker_id, speaker_label)
        )
        self._turns = self._turns[-self._max_turns :]
        while self._turns and self._history_chars() > self._max_chars:
            self._turns.pop(0)

    def clear(self) -> None:
        """Remove all committed turns while retaining the conversation ID."""
        self._turns.clear()

    def _history_chars(self) -> int:
        return sum(
            len(self._format_user_text(turn)) + len(turn.assistant_text)
            for turn in self._turns
        )

    @staticmethod
    def _format_user_text(turn: ConversationTurn) -> str:
        if turn.speaker_label is None:
            return turn.user_text
        return f"[{turn.speaker_label}] {turn.user_text}"
