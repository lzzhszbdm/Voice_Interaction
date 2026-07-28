from __future__ import annotations

import pytest

from voice_interaction.text import SentenceChunker


def test_push_emits_chinese_sentences_with_their_terminators() -> None:
    chunker = SentenceChunker(max_chars=48)

    chunks = chunker.push("第一句。第二句！第三句？")

    assert chunks == ["第一句。", "第二句！", "第三句？"]


def test_push_keeps_a_sentence_buffered_across_stream_deltas() -> None:
    chunker = SentenceChunker(max_chars=48)

    assert chunker.push("你好，世") == []
    assert chunker.push("界！再见") == ["你好，世界！"]
    assert chunker.flush() == ["再见"]


def test_push_emits_english_sentences_and_preserves_spacing() -> None:
    chunker = SentenceChunker(max_chars=48)

    chunks = chunker.push("Hello! How are you? Fine.")

    assert chunks == ["Hello!", " How are you?", " Fine."]


def test_push_splits_oversized_text_without_losing_characters() -> None:
    text = "alpha beta gamma"
    chunker = SentenceChunker(max_chars=12)

    chunks = chunker.push(text)

    assert chunks == ["alpha beta "]
    assert all(chunk and len(chunk) <= 12 for chunk in chunks)
    assert "".join([*chunks, *chunker.flush()]) == text


def test_flush_returns_an_unterminated_remainder_once() -> None:
    chunker = SentenceChunker(max_chars=48)

    assert chunker.push("still waiting") == []
    assert chunker.flush() == ["still waiting"]
    assert chunker.flush() == []


@pytest.mark.parametrize("terminator", ".。！？!?")
def test_push_keeps_a_boundary_terminator_with_text(terminator: str) -> None:
    text = f"abcdefghijkl{terminator}"
    chunker = SentenceChunker(max_chars=12)

    chunks = chunker.push(text)

    assert chunks == ["abcdefghijk", f"l{terminator}"]
    assert all(chunk.strip(".。！？!?") for chunk in chunks)
    assert all(len(chunk) <= 12 for chunk in chunks)
    assert "".join(chunks) == text


@pytest.mark.parametrize("terminator_group", ["?!", "？！", "。\n", "!\n?"])
def test_push_keeps_terminal_punctuation_groups_with_text(
    terminator_group: str,
) -> None:
    text = f"abcdefghijk{terminator_group}"
    chunker = SentenceChunker(max_chars=12)

    chunks = chunker.push(text)

    assert chunks == ["abcdefghij", f"k{terminator_group}"]
    assert all(chunk and len(chunk) <= 12 for chunk in chunks)
    assert "".join(chunks) == text


def test_push_keeps_an_extreme_terminal_punctuation_group_with_its_text() -> None:
    text = "a" + "!" * 12
    chunker = SentenceChunker(max_chars=12)

    chunks = chunker.push(text)

    assert chunks == [text]
    assert all(chunk.strip("!") for chunk in chunks)
    assert "".join([*chunks, *chunker.flush()]) == text


def test_push_does_not_emit_leading_whitespace_as_a_chunk() -> None:
    text = "  abcdefghijklmn"
    chunker = SentenceChunker(max_chars=12)

    chunks = [*chunker.push(text), *chunker.flush()]

    assert chunks == ["  abcdefghij", "klmn"]
    assert all(chunk.strip() for chunk in chunks)
    assert all(len(chunk) <= 12 for chunk in chunks)
    assert "".join(chunks) == text


@pytest.mark.parametrize("max_chars", [True, False, 48.0, "48", None])
def test_init_rejects_boolean_and_non_integer_max_chars(max_chars: object) -> None:
    with pytest.raises(ValueError, match="max_chars must be between 12 and 120"):
        SentenceChunker(max_chars=max_chars)  # type: ignore[arg-type]
