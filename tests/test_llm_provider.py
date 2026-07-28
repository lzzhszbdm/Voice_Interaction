from __future__ import annotations

from types import SimpleNamespace

import pytest


class FakeStream:
    def __init__(self, contents: list[str | None]) -> None:
        self._items = iter(
            [
                SimpleNamespace(choices=[]),
                *[
                    SimpleNamespace(
                        choices=[
                            SimpleNamespace(delta=SimpleNamespace(content=content))
                        ]
                    )
                    for content in contents
                ],
            ]
        )

    def __aiter__(self) -> FakeStream:
        return self

    async def __anext__(self) -> object:
        try:
            return next(self._items)
        except StopIteration as error:
            raise StopAsyncIteration from error


class FakeCompletions:
    def __init__(self, stream: FakeStream) -> None:
        self._stream = stream
        self.calls: list[dict[str, object]] = []

    async def create(self, **kwargs: object) -> FakeStream:
        self.calls.append(kwargs)
        return self._stream


class FakeAsyncOpenAI:
    constructed: list[dict[str, object]] = []
    completions: FakeCompletions

    def __init__(self, **kwargs: object) -> None:
        self.constructed.append(kwargs)
        self.chat = SimpleNamespace(completions=self.completions)


async def test_stream_reply_skips_empty_choices_and_yields_timed_text_deltas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_interaction.llm import openai_compatible

    FakeAsyncOpenAI.constructed.clear()
    FakeAsyncOpenAI.completions = FakeCompletions(
        FakeStream(["你", None, "", "好"])
    )
    monkeypatch.setattr(openai_compatible, "AsyncOpenAI", FakeAsyncOpenAI)
    provider = openai_compatible.OpenAICompatibleLLM(
        model="fast-model",
        system_prompt="Reply briefly.",
        api_key="test-key",
        base_url="https://llm.example.test/v1",
        timeout_seconds=12.5,
        clock=iter([100, 200]).__next__,
    )

    deltas = [
        delta async for delta in provider.stream_reply("turn-42", "Hello there")
    ]

    assert FakeAsyncOpenAI.constructed == [
        {
            "api_key": "test-key",
            "base_url": "https://llm.example.test/v1",
            "timeout": 12.5,
            "max_retries": 1,
        }
    ]
    assert FakeAsyncOpenAI.completions.calls == [
        {
            "model": "fast-model",
            "messages": [
                {"role": "system", "content": "Reply briefly."},
                {"role": "user", "content": "Hello there"},
            ],
            "stream": True,
            "temperature": 0.3,
        }
    ]
    assert [(delta.turn_id, delta.text, delta.received_ns) for delta in deltas] == [
        ("turn-42", "你", 100),
        ("turn-42", "好", 200),
    ]
    assert "".join(delta.text for delta in deltas) == "你好"
