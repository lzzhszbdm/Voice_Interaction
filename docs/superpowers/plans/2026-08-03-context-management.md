# Single-Process Conversation Context Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an in-memory, single-process conversation context to `voice-mvp` so successful turns share the most recent eight complete user/assistant exchanges and interrupted or failed turns are never committed.

**Architecture:** `ConversationContext` owns a generated `conversation_id` and complete `ConversationTurn` records. `VoicePipeline` owns one context instance, snapshots its committed history before each LLM request, and commits only after LLM streaming, TTS, playback, and metrics completion succeed. LLM providers remain stateless: `stream_reply()` receives history explicitly and the OpenAI-compatible provider assembles system prompt, history, and current user message.

**Tech Stack:** Python 3.12, `dataclasses`, `collections.abc` typing, Pydantic Settings, pytest, pytest-asyncio, OpenAI-compatible streaming chat completions.

---

### Task 1: Add the in-memory conversation context

**Files:**
- Create: `src/voice_interaction/conversation.py`
- Create: `tests/test_conversation.py`

- [ ] **Step 1: Write the failing tests**

Add tests for the public API and both trimming rules:

```python
from voice_interaction.conversation import ConversationContext


def test_messages_preserve_submitted_user_assistant_order() -> None:
    context = ConversationContext(conversation_id="conversation-test")
    context.commit("I am Li", "Hello, Li")

    assert context.messages() == [
        {"role": "user", "content": "I am Li"},
        {"role": "assistant", "content": "Hello, Li"},
    ]
    assert context.conversation_id == "conversation-test"


def test_context_keeps_only_the_latest_max_turns() -> None:
    context = ConversationContext(max_turns=2)
    for index in range(3):
        context.commit(f"question-{index}", f"answer-{index}")

    assert [message["content"] for message in context.messages()] == [
        "question-1", "answer-1", "question-2", "answer-2"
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
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run: `\.venv\Scripts\python.exe -m pytest -q tests/test_conversation.py --basetemp=.pytest-temp-context-red`

Expected: collection fails because `voice_interaction.conversation` does not exist.

- [ ] **Step 3: Implement the minimal context**

Use a `ConversationTurn` dataclass and store complete turns only. `messages()` must return fresh dictionaries. Trim oldest complete turns first after every commit:

```python
from dataclasses import dataclass
from uuid import uuid4


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    user_text: str
    assistant_text: str


class ConversationContext:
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
        return [
            {"role": role, "content": content}
            for turn in self._turns
            for role, content in (
                ("user", turn.user_text),
                ("assistant", turn.assistant_text),
            )
        ]

    def commit(self, user_text: str, assistant_text: str) -> None:
        if not isinstance(user_text, str) or not user_text.strip():
            raise ValueError("user_text must be a nonblank string")
        if not isinstance(assistant_text, str) or not assistant_text.strip():
            raise ValueError("assistant_text must be a nonblank string")
        self._turns.append(ConversationTurn(user_text, assistant_text))
        self._turns = self._turns[-self._max_turns :]
        while self._turns and self._history_chars() > self._max_chars:
            self._turns.pop(0)

    def clear(self) -> None:
        self._turns.clear()

    def _history_chars(self) -> int:
        return sum(len(turn.user_text) + len(turn.assistant_text) for turn in self._turns)
```

- [ ] **Step 4: Run the focused tests and verify GREEN**

Run: `\.venv\Scripts\python.exe -m pytest -q tests/test_conversation.py --basetemp=.pytest-temp-context-green`

Expected: all context tests pass.

### Task 2: Add validated history settings

**Files:**
- Modify: `src/voice_interaction/config.py:43-48`
- Modify: `.env.example`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write failing settings tests**

Add assertions for defaults, environment loading, and lower-bound failures:

```python
def test_settings_uses_default_llm_history_limits() -> None:
    settings = Settings(_env_file=None, llm_api_key="secret")

    assert settings.llm_history_turns == 8
    assert settings.llm_history_max_chars == 8_000


def test_settings_reads_llm_history_limits_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("VOICE_LLM_HISTORY_TURNS", "3")
    monkeypatch.setenv("VOICE_LLM_HISTORY_MAX_CHARS", "1200")

    settings = Settings(llm_api_key="secret")

    assert settings.llm_history_turns == 3
    assert settings.llm_history_max_chars == 1200


@pytest.mark.parametrize(
    ("field", "value"),
    [("llm_history_turns", 0), ("llm_history_turns", -1),
     ("llm_history_max_chars", 0), ("llm_history_max_chars", -1)],
)
def test_settings_rejects_nonpositive_llm_history_limits(field: str, value: int) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_api_key="secret", **{field: value})
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run: `\.venv\Scripts\python.exe -m pytest -q tests/test_config.py --basetemp=.pytest-temp-config-red`

Expected: the new attributes are missing or the default assertions fail.

- [ ] **Step 3: Implement settings**

Add:

```python
llm_history_turns: int = Field(default=8, ge=1)
llm_history_max_chars: int = Field(default=8_000, ge=1)
```

Add to `.env.example`:

```dotenv
VOICE_LLM_HISTORY_TURNS=8
VOICE_LLM_HISTORY_MAX_CHARS=8000
```

- [ ] **Step 4: Run the focused tests and verify GREEN**

Run: `\.venv\Scripts\python.exe -m pytest -q tests/test_config.py --basetemp=.pytest-temp-config-green`

Expected: all configuration tests pass.

### Task 3: Make LLM history explicit

**Files:**
- Modify: `src/voice_interaction/llm/base.py:3-16`
- Modify: `src/voice_interaction/llm/openai_compatible.py:54-86`
- Modify: `tests/test_llm_provider.py`
- Modify: `tests/test_pipeline.py` fake LLM signatures

- [ ] **Step 1: Write failing provider tests**

Add one request-shape test. It must prove the request shape without relying on provider-side state and must preserve `disable_thinking`:

```python
async def test_stream_reply_inserts_history_before_current_user_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voice_interaction.llm import openai_compatible

    FakeAsyncOpenAI.completions = FakeCompletions(FakeStream(["ok"]))
    monkeypatch.setattr(openai_compatible, "AsyncOpenAI", FakeAsyncOpenAI)
    provider = openai_compatible.OpenAICompatibleLLM(
        model="fast-model", system_prompt="Reply briefly.", disable_thinking=True
    )

    [delta async for delta in provider.stream_reply(
        "turn-2",
        "What is my name?",
        history=[
            {"role": "user", "content": "My name is Li."},
            {"role": "assistant", "content": "Hello, Li."},
        ],
    )]

    assert FakeAsyncOpenAI.completions.calls[0]["messages"] == [
        {"role": "system", "content": "Reply briefly."},
        {"role": "user", "content": "My name is Li."},
        {"role": "assistant", "content": "Hello, Li."},
        {"role": "user", "content": "/no_think\nWhat is my name?"},
    ]
    assert FakeAsyncOpenAI.completions.calls[0]["extra_body"] == {
        "enable_thinking": False
    }
```

- [ ] **Step 2: Run the focused provider tests and verify RED**

Run: `\.venv\Scripts\python.exe -m pytest -q tests/test_llm_provider.py --basetemp=.pytest-temp-llm-red`

Expected: the new call fails because `stream_reply()` has no `history` parameter.

- [ ] **Step 3: Implement the explicit history argument**

Use `Sequence[Mapping[str, str]] | None = None` in the protocol and provider. Build request messages as `[system, *(history or ()), current_user]`. Keep `stream=True`, `temperature=0.3`, `/no_think\n` and `extra_body={"enable_thinking": False}` unchanged. Update every test fake's `stream_reply` signature to accept `history` and record it.

- [ ] **Step 4: Run provider and existing pipeline tests**

Run: `\.venv\Scripts\python.exe -m pytest -q tests/test_llm_provider.py tests/test_pipeline.py --basetemp=.pytest-temp-llm-green`

Expected: all selected tests pass.

### Task 4: Commit history only after a successful pipeline turn

**Files:**
- Modify: `src/voice_interaction/orchestration/pipeline.py:25-266`
- Modify: `tests/test_pipeline.py`

- [ ] **Step 1: Write failing pipeline tests**

Extend the fake LLM to record `(turn_id, user_text, history)` and add tests for two successful turns, cancellation, TTS failure, empty assistant output, and the same conversation ID:

```python
async def test_successful_turns_send_previous_history_and_commit_it(tmp_path: Path) -> None:
    context = ConversationContext(conversation_id="conversation-test")
    llm = FakeLlm([TextDelta("turn-1", "Hello, Li.", 0)])
    pipeline = VoicePipeline(
        asr=FakeAsr(Transcript("turn-1", "I am Li.", "en", 1.0, 80)),
        llm=llm, tts=FakeTts(), playback=FakePlayback(),
        metrics_sink=JsonlMetricsSink(tmp_path / "turns.jsonl"), context=context,
    )

    await pipeline.process_turn(_speech())
    pipeline._asr.transcript = Transcript("turn-1", "What is my name?", "en", 1.0, 80)
    llm.deltas = [TextDelta("turn-1", "You are Li.", 0)]
    await pipeline.process_turn(_speech())

    assert llm.calls[0][2] == []
    assert llm.calls[1][2] == [
        {"role": "user", "content": "I am Li."},
        {"role": "assistant", "content": "Hello, Li."},
    ]
    assert context.messages()[-2:] == [
        {"role": "user", "content": "What is my name?"},
        {"role": "assistant", "content": "You are Li."},
    ]
```

Use separate tests with a blocking LLM and failing TTS to assert `context.messages() == []`, and a successful pipeline test to assert `metrics.metadata["conversation_id"] == context.conversation_id`.

- [ ] **Step 2: Run the focused pipeline tests and verify RED**

Run: `\.venv\Scripts\python.exe -m pytest -q tests/test_pipeline.py --basetemp=.pytest-temp-pipeline-red`

Expected: new tests fail because the pipeline neither accepts context nor forwards history or commits turns.

- [ ] **Step 3: Implement pipeline ownership and transactional commit**

Add `context: ConversationContext | None = None` to `VoicePipeline.__init__`; create one when omitted for compatibility with existing callers. Copy metadata and set `conversation_id` from that context. Before calling the LLM, take `history = self._context.messages()`. Call `stream_reply(speech.turn_id, transcript.text, history=history)`. After the complete LLM/TTS/playback path, reject `metrics.reply_text.strip() == ""` with `RuntimeError("LLM returned empty reply")`. Write successful metrics, then call `self._context.commit(metrics.transcript, metrics.reply_text)` before returning. Do not call `commit` in any exception or cancellation handler.

- [ ] **Step 4: Run the focused tests and verify GREEN**

Run: `\.venv\Scripts\python.exe -m pytest -q tests/test_pipeline.py --basetemp=.pytest-temp-pipeline-green`

Expected: all pipeline tests pass, including existing streaming and barge-in cancellation coverage.

### Task 5: Create one configured context per process and expose its ID in metrics

**Files:**
- Modify: `src/voice_interaction/cli.py:213-324`
- Modify: `tests/test_cli.py`
- Modify: `tests/test_metrics.py` only if a metadata assertion needs a focused serialization test

- [ ] **Step 1: Write failing CLI construction tests**

Mock the existing ASR, LLM, TTS, playback, and capture constructors, call `build_pipeline()` twice with the same settings, and assert that each returned pipeline has a context ID, the IDs differ, and the pipeline metadata carries its own ID:

```python
def test_build_pipeline_creates_a_fresh_context_and_metrics_id(monkeypatch, tmp_path: Path) -> None:
    # Patch provider constructors with the existing lightweight fakes in test_cli.py.
    first = cli.build_pipeline(settings)
    second = cli.build_pipeline(settings)

    assert first[1].conversation_id != second[1].conversation_id
    assert first[1].conversation_id.startswith("conversation-")
    assert first[1]._metadata["conversation_id"] == first[1].conversation_id
```

Update existing `build_pipeline` test fakes to accept the new `context` keyword if they inspect constructor kwargs.

- [ ] **Step 2: Run the focused CLI tests and verify RED**

Run: `\.venv\Scripts\python.exe -m pytest -q tests/test_cli.py --basetemp=.pytest-temp-cli-red`

Expected: the new test fails because `VoicePipeline` has no public conversation ID and `build_pipeline()` does not construct/configure a context.

- [ ] **Step 3: Wire context construction**

In `build_pipeline()`, construct:

```python
context = ConversationContext(
    max_turns=settings.llm_history_turns,
    max_chars=settings.llm_history_max_chars,
)
```

Pass `context=context` to `VoicePipeline`. Add a read-only `conversation_id` property on `VoicePipeline` returning the owned context ID. Let the pipeline inject the ID into its metadata so every `TurnMetrics.as_record()` contains:

```json
{"metadata": {"conversation_id": "conversation-..."}}
```

No ASR, VAD, TTS, playback, or barge-in protocol changes are needed.

- [ ] **Step 4: Run the CLI and metrics tests**

Run: `\.venv\Scripts\python.exe -m pytest -q tests/test_cli.py tests/test_metrics.py --basetemp=.pytest-temp-cli-green`

Expected: all selected tests pass.

### Task 6: Full regression and requirement verification

**Files:**
- Modify: `README.md` only if the project documents supported environment variables and needs the two new settings listed

- [ ] **Step 1: Run the complete test suite**

Run: `\.venv\Scripts\python.exe -m pytest -q --basetemp=.pytest-temp-context-full`

Expected: exit code 0 and all tests pass.

- [ ] **Step 2: Inspect the final diff and verify requirements**

Run:

```powershell
git diff --check
git status --short --branch
git diff --stat
```

Verify manually from the diff and tests that: two contexts get distinct IDs; only complete committed turns are in `messages()`; history is capped by complete turn and character count; system prompt is outside the cap; current user text is sent but not precommitted; cancellation, ASR/LLM/TTS/playback errors, empty ASR, and empty assistant output do not commit; successful metrics include `conversation_id`; and the existing `disable_thinking` request shape remains intact.

- [ ] **Step 3: Commit the context feature**

Run:

```powershell
git add .env.example src/voice_interaction/conversation.py src/voice_interaction/config.py src/voice_interaction/llm/base.py src/voice_interaction/llm/openai_compatible.py src/voice_interaction/orchestration/pipeline.py src/voice_interaction/cli.py tests/test_conversation.py tests/test_config.py tests/test_llm_provider.py tests/test_pipeline.py tests/test_cli.py
git commit -m "feat: add in-memory conversation context"
```
