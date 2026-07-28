from __future__ import annotations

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
