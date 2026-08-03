from __future__ import annotations

from types import SimpleNamespace

import pytest


async def test_aclose_closes_the_client_created_by_the_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_interaction.llm import openai_compatible

    FakeAsyncOpenAI.constructed.clear()
    FakeAsyncOpenAI.instances.clear()
    FakeAsyncOpenAI.completions = FakeCompletions(FakeStream([]))
    monkeypatch.setattr(openai_compatible, "AsyncOpenAI", FakeAsyncOpenAI)
    provider = openai_compatible.OpenAICompatibleLLM(
        model="fast-model",
        system_prompt="Reply briefly.",
    )

    await provider.aclose()

    assert FakeAsyncOpenAI.instances[0].close_calls == 1


async def test_aclose_does_not_close_an_injected_client() -> None:
    from voice_interaction.llm.openai_compatible import OpenAICompatibleLLM

    injected_client = SimpleNamespace(close_calls=0)
    provider = OpenAICompatibleLLM(
        model="fast-model",
        system_prompt="Reply briefly.",
        client=injected_client,
    )

    await provider.aclose()

    assert injected_client.close_calls == 0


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
    instances: list[FakeAsyncOpenAI] = []
    completions: FakeCompletions

    def __init__(self, **kwargs: object) -> None:
        self.constructed.append(kwargs)
        self.instances.append(self)
        self.close_calls = 0
        self.chat = SimpleNamespace(completions=self.completions)

    async def close(self) -> None:
        self.close_calls += 1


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


async def test_stream_reply_removes_invalid_unicode_surrogates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_interaction.llm import openai_compatible

    FakeAsyncOpenAI.constructed.clear()
    FakeAsyncOpenAI.completions = FakeCompletions(FakeStream(["好\udc81嘞！"]))
    monkeypatch.setattr(openai_compatible, "AsyncOpenAI", FakeAsyncOpenAI)
    provider = openai_compatible.OpenAICompatibleLLM(
        model="fast-model",
        system_prompt="Reply briefly.",
        clock=iter([100]).__next__,
    )

    deltas = [delta async for delta in provider.stream_reply("turn-42", "Hello")]

    assert [(delta.text, delta.received_ns) for delta in deltas] == [("好嘞！", 100)]


async def test_stream_reply_adds_no_think_only_when_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_interaction.llm import openai_compatible

    FakeAsyncOpenAI.constructed.clear()
    FakeAsyncOpenAI.completions = FakeCompletions(FakeStream(["ok"]))
    monkeypatch.setattr(openai_compatible, "AsyncOpenAI", FakeAsyncOpenAI)
    provider = openai_compatible.OpenAICompatibleLLM(
        model="qwen3:8b",
        system_prompt="Reply briefly.",
        disable_thinking=True,
    )

    [delta async for delta in provider.stream_reply("turn-42", "Hello there")]

    assert FakeAsyncOpenAI.completions.calls[0]["messages"][-1] == {
        "role": "user",
        "content": "/no_think\nHello there",
    }
    assert FakeAsyncOpenAI.completions.calls[0]["extra_body"] == {
        "enable_thinking": False,
    }


async def test_stream_reply_inserts_history_before_current_user_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_interaction.llm import openai_compatible

    FakeAsyncOpenAI.completions = FakeCompletions(FakeStream(["ok"]))
    monkeypatch.setattr(openai_compatible, "AsyncOpenAI", FakeAsyncOpenAI)
    provider = openai_compatible.OpenAICompatibleLLM(
        model="fast-model",
        system_prompt="Reply briefly.",
        disable_thinking=True,
    )

    [
        delta
        async for delta in provider.stream_reply(
            "turn-2",
            "What is my name?",
            history=[
                {"role": "user", "content": "My name is Li."},
                {"role": "assistant", "content": "Hello, Li."},
            ],
        )
    ]

    assert FakeAsyncOpenAI.completions.calls[0]["messages"] == [
        {"role": "system", "content": "Reply briefly."},
        {"role": "user", "content": "My name is Li."},
        {"role": "assistant", "content": "Hello, Li."},
        {"role": "user", "content": "/no_think\nWhat is my name?"},
    ]
    assert FakeAsyncOpenAI.completions.calls[0]["extra_body"] == {
        "enable_thinking": False,
    }
