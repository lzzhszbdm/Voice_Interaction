"""Streaming OpenAI-compatible cloud language-model provider."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from time import monotonic_ns
from typing import Any

from openai import AsyncOpenAI

from voice_interaction.events import TextDelta


def _without_unicode_surrogates(text: str) -> str:
    """Drop malformed surrogate code points from an upstream text stream."""
    return "".join(
        character
        for character in text
        if not 0xD800 <= ord(character) <= 0xDFFF
    )


class OpenAICompatibleLLM:
    """Adapt OpenAI-compatible streaming chat completions to ``TextDelta`` events."""

    def __init__(
        self,
        model: str,
        system_prompt: str,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = 15.0,
        disable_thinking: bool = False,
        client: Any | None = None,
        clock: Callable[[], int] = monotonic_ns,
    ) -> None:
        self._model = model
        self._system_prompt = system_prompt
        self._disable_thinking = disable_thinking
        self._clock = clock
        self._owns_client = client is None
        self._client = client if client is not None else AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=1,
        )

    async def aclose(self) -> None:
        """Close the OpenAI client when this provider created it."""
        if self._owns_client:
            await self._client.close()

    async def stream_reply(
        self,
        turn_id: str,
        user_text: str,
        *,
        history: Sequence[Mapping[str, str]] | None = None,
    ) -> AsyncIterator[TextDelta]:
        """Yield nonempty text deltas from one streamed chat completion."""
        prompt_text = user_text
        if self._disable_thinking:
            prompt_text = f"/no_think\n{user_text}"
        request_kwargs: dict[str, object] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": self._system_prompt},
                *(dict(message) for message in (history or ())),
                {"role": "user", "content": prompt_text},
            ],
            "stream": True,
            "temperature": 0.3,
        }
        if self._disable_thinking:
            request_kwargs["extra_body"] = {"enable_thinking": False}
        stream = await self._client.chat.completions.create(**request_kwargs)
        async for chunk in stream:
            if not chunk.choices:
                continue
            content = chunk.choices[0].delta.content
            if content:
                content = _without_unicode_surrogates(content)
            if content:
                yield TextDelta(
                    turn_id=turn_id,
                    text=content,
                    received_ns=self._clock(),
                )
