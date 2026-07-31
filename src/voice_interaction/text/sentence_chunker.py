"""Streaming text chunking for incremental text-to-speech."""

from __future__ import annotations


class SentenceChunker:
    """Accumulate streamed text and yield TTS-friendly chunks.

    Completed sentences are emitted as soon as a sentence terminator arrives.
    Text that grows past ``max_chars`` is split at the nearest natural boundary
    before that limit, or at the limit when no such boundary exists.

    ``max_chars`` is a target for text splitting.  A terminal punctuation group
    may make its final text-containing chunk longer when splitting it would
    otherwise emit punctuation by itself.
    """

    _MIN_CHARS = 12
    _MAX_CHARS = 120
    _SENTENCE_TERMINATORS = frozenset("。！？!?.\n")
    _PREFERRED_SPLIT_CHARS = frozenset("。！？!?.，,；;：:、 \t\n")

    def __init__(self, max_chars: int = 48) -> None:
        """Create a chunker using the same bounds as reply chunk settings."""
        if (
            isinstance(max_chars, bool)
            or not isinstance(max_chars, int)
            or not self._MIN_CHARS <= max_chars <= self._MAX_CHARS
        ):
            raise ValueError(
                f"max_chars must be between {self._MIN_CHARS} and {self._MAX_CHARS}"
            )

        self._max_chars = max_chars
        self._buffer = ""

    def push(self, text: str) -> list[str]:
        """Add a streamed delta and return any chunks now ready for TTS."""
        self._buffer += text
        chunks: list[str] = []

        while self._buffer:
            sentence_end = self._next_sentence_end()
            if sentence_end is not None and sentence_end <= self._max_chars:
                chunks.append(self._take(sentence_end))
                continue

            if len(self._buffer) > self._max_chars:
                chunks.append(self._take(self._split_index()))
                continue

            break

        return chunks

    def flush(self) -> list[str]:
        """Return any non-empty text still buffered after the stream ends."""
        if not self._buffer:
            return []
        return [self._take(len(self._buffer))]

    @property
    def has_pending(self) -> bool:
        """Return whether text is waiting for a boundary or explicit flush."""
        return bool(self._buffer)

    def _next_sentence_end(self) -> int | None:
        for index, character in enumerate(self._buffer):
            if character in self._SENTENCE_TERMINATORS:
                end = index + 1
                while (
                    end < len(self._buffer)
                    and self._buffer[end] in self._SENTENCE_TERMINATORS
                ):
                    end += 1
                return end
        return None

    def _split_index(self) -> int:
        """Return a non-zero split point, preserving terminal punctuation groups."""
        if self._buffer[self._max_chars] in self._SENTENCE_TERMINATORS:
            group_start = self._max_chars
            while (
                group_start > 0
                and self._buffer[group_start - 1] in self._SENTENCE_TERMINATORS
            ):
                group_start -= 1

            if group_start == 1:
                group_end = self._max_chars + 1
                while (
                    group_end < len(self._buffer)
                    and self._buffer[group_end] in self._SENTENCE_TERMINATORS
                ):
                    group_end += 1
                return group_end
            if group_start > 1:
                return group_start - 1

        for index in range(self._max_chars - 1, -1, -1):
            if (
                self._buffer[index] in self._PREFERRED_SPLIT_CHARS
                and self._buffer[: index + 1].strip()
            ):
                return index + 1
        return self._max_chars

    def _take(self, end: int) -> str:
        chunk = self._buffer[:end]
        self._buffer = self._buffer[end:]
        return chunk
