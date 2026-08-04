from __future__ import annotations

import pytest

from voice_interaction.conversation import ConversationContext


def test_messages_preserve_submitted_user_assistant_order() -> None:
    context = ConversationContext(conversation_id="conversation-test")
    context.commit("I am Li", "Hello, Li")

    assert context.messages() == [
        {"role": "user", "content": "I am Li"},
        {"role": "assistant", "content": "Hello, Li"},
    ]
    assert context.conversation_id == "conversation-test"


def test_speaker_label_is_stored_on_user_history_messages() -> None:
    context = ConversationContext(conversation_id="conversation-group")
    context.commit(
        "I am in Shanghai",
        "I remember",
        speaker_id="speaker-0",
        speaker_label="Speaker A",
    )

    assert context.messages() == [
        {"role": "user", "content": "[Speaker A] I am in Shanghai"},
        {"role": "assistant", "content": "I remember"},
    ]


def test_context_keeps_only_the_latest_max_turns() -> None:
    context = ConversationContext(max_turns=2)
    for index in range(3):
        context.commit(f"question-{index}", f"answer-{index}")

    assert [message["content"] for message in context.messages()] == [
        "question-1",
        "answer-1",
        "question-2",
        "answer-2",
    ]


def test_context_removes_old_complete_turns_when_character_limit_is_exceeded() -> None:
    context = ConversationContext(max_turns=8, max_chars=10)
    context.commit("one", "1234")
    context.commit("two", "5678")

    assert context.messages() == [
        {"role": "user", "content": "two"},
        {"role": "assistant", "content": "5678"},
    ]


def test_clear_removes_history_and_context_can_be_reused() -> None:
    context = ConversationContext()
    context.commit("old", "reply")
    context.clear()
    context.commit("new", "reply")

    assert context.messages() == [
        {"role": "user", "content": "new"},
        {"role": "assistant", "content": "reply"},
    ]


def test_each_context_gets_a_different_generated_conversation_id() -> None:
    first = ConversationContext()
    second = ConversationContext()

    assert first.conversation_id.startswith("conversation-")
    assert first.conversation_id != second.conversation_id


@pytest.mark.parametrize("max_turns", [0, -1, True])
def test_context_rejects_invalid_max_turns(max_turns: object) -> None:
    with pytest.raises(ValueError, match="max_turns"):
        ConversationContext(max_turns=max_turns)  # type: ignore[arg-type]


@pytest.mark.parametrize("max_chars", [0, -1, True])
def test_context_rejects_invalid_max_chars(max_chars: object) -> None:
    with pytest.raises(ValueError, match="max_chars"):
        ConversationContext(max_chars=max_chars)  # type: ignore[arg-type]
