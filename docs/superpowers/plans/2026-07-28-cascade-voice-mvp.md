# Cascade Voice MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 Windows 开发机上构建一个可连续运行和分阶段测量的“麦克风 → VAD → 本地 ASR → 云端流式 LLM → 本地 TTS → 扬声器”级联语音 MVP。

**Architecture:** 使用 Python 3.12 和小型、可替换的 Provider 接口。音频、VAD、ASR、LLM、TTS、播放和指标记录互相解耦；首版使用 WebRTC VAD、faster-whisper、OpenAI-compatible 云端 LLM 和 Piper 中文 TTS。第一阶段一次只处理一个 turn，但 LLM 文本以流式方式进入分句器，TTS 和播放通过有界队列连接，为下一阶段的全双工、barge-in 和真正流式 ASR/TTS 保留边界。

**Tech Stack:** Python 3.12、asyncio、NumPy、sounddevice、soundfile、webrtcvad-wheels、faster-whisper、OpenAI Python SDK、Piper CLI、Pydantic Settings、pytest、pytest-asyncio。

---

## Scope

本计划只覆盖 `Agent.md` 的阶段 0 和阶段 1，并加入最低限度的 LLM 流式分句。完成后应得到一个真实可说话的串行 MVP 和一份可计算 P50/P95 的 JSONL 日志。

本计划不实现：完整 streaming Zipformer、流式 Piper/CosyVoice、声纹、diarization、受话对象判断、AEC、barge-in、ROS 2、视觉融合或端到端 Speech-to-Speech。它们应在本计划验收后各自进入独立计划。

## Event Contract Amendment

在 Task 3 的代码质量审查中，发现初始事件样板无法满足 `Agent.md` 的跨轮取消与可观测性约束。以下契约覆盖本计划中所有较早的事件代码片段和后续 Provider/Pipeline 调用：

- `AudioFrame` 是尚未归属轮次的原始采集记录，必须含 `captured_ns`，不要求 `turn_id`。
- `SpeechSegment` 必须含 `turn_id`；它是每轮交互的第一个逻辑事件。
- `Transcript` 必须含 `turn_id` 和 `completed_ns`。
- `TextDelta` 必须含 `turn_id` 和 `received_ns`。
- `AudioBuffer` 必须含 `turn_id` 和 `generated_ns`。
- 以上时间均由生产者以单调纳秒时钟传入；数据类绝不自行读取时间。
- 所有音频数组必须是有限、一维单声道 `numpy.float32` 数组，采样率必须大于零；事件发布后禁止修改数组底层数据，但事件层不得为深冻结而复制音频。
- 任何 ASR、LLM、TTS Provider 的结果构造和 Pipeline 测试都必须按此修订后的字段传递 `turn_id` 和时间戳。

## File Map

```text
F:\Voice Interaction\
├─ Agent.md
├─ .env.example
├─ .gitignore
├─ README.md
├─ pyproject.toml
├─ models\
│  └─ piper\
│     └─ .gitkeep
├─ scripts\
│  ├─ download_piper_zh.ps1
│  ├─ summarize_metrics.py
│  └─ write_baseline.py
├─ src\
│  └─ voice_interaction\
│     ├─ __init__.py
│     ├─ cli.py
│     ├─ config.py
│     ├─ events.py
│     ├─ metrics.py
│     ├─ audio\
│     │  ├─ __init__.py
│     │  ├─ capture.py
│     │  ├─ devices.py
│     │  └─ playback.py
│     ├─ vad\
│     │  ├─ __init__.py
│     │  └─ webrtc_endpoint.py
│     ├─ asr\
│     │  ├─ __init__.py
│     │  ├─ base.py
│     │  └─ faster_whisper_provider.py
│     ├─ llm\
│     │  ├─ __init__.py
│     │  ├─ base.py
│     │  └─ openai_compatible.py
│     ├─ text\
│     │  ├─ __init__.py
│     │  └─ sentence_chunker.py
│     ├─ tts\
│     │  ├─ __init__.py
│     │  ├─ base.py
│     │  └─ piper_provider.py
│     └─ orchestration\
│        ├─ __init__.py
│        └─ pipeline.py
└─ tests\
   ├─ test_config.py
   ├─ test_events.py
   ├─ test_metrics.py
   ├─ test_vad_endpoint.py
   ├─ test_asr_provider.py
   ├─ test_llm_provider.py
   ├─ test_sentence_chunker.py
   ├─ test_tts_provider.py
   ├─ test_playback.py
   └─ test_pipeline.py
```

---

### Task 1: Initialize the Python Project

**Files:**
- Create: `.gitignore`
- Create: `.env.example`
- Create: `pyproject.toml`
- Create: `README.md`
- Create: `src/voice_interaction/__init__.py`
- Create: package `__init__.py` files shown in the file map
- Create: `models/piper/.gitkeep`

- [ ] **Step 1: Initialize Git and create directories**

Run from `F:\Voice Interaction`:

```powershell
git init
New-Item -ItemType Directory -Force docs\superpowers\plans, models\piper, scripts, src\voice_interaction\audio, src\voice_interaction\vad, src\voice_interaction\asr, src\voice_interaction\llm, src\voice_interaction\text, src\voice_interaction\tts, src\voice_interaction\orchestration, tests | Out-Null
```

Expected: Git reports an initialized repository and every listed directory exists.

- [ ] **Step 2: Create `pyproject.toml`**

```toml
[build-system]
requires = ["setuptools>=75", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "voice-interaction-mvp"
version = "0.1.0"
description = "Measurable cascaded voice interaction MVP for robot research"
readme = "README.md"
requires-python = ">=3.12,<3.13"
dependencies = [
  "faster-whisper==1.2.1",
  "numpy==2.5.1",
  "openai==2.49.0",
  "piper-tts==1.6.0",
  "pydantic-settings==2.14.2",
  "sounddevice==0.5.5",
  "soundfile==0.14.0",
  "webrtcvad-wheels==2.0.14",
]

[project.optional-dependencies]
dev = [
  "pytest==9.1.1",
  "pytest-asyncio==1.4.0",
]

[project.scripts]
voice-mvp = "voice_interaction.cli:main"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
asyncio_mode = "auto"
addopts = "-ra"
```

- [ ] **Step 3: Create `.gitignore` and `.env.example`**

`.gitignore`:

```gitignore
.env
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
*.egg-info/
dist/
build/
logs/
models/piper/*.onnx
models/piper/*.onnx.json
```

`.env.example`:

```dotenv
VOICE_LLM_API_KEY=
VOICE_LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
VOICE_LLM_MODEL=qwen-flash
VOICE_LLM_SYSTEM_PROMPT=你是机器人语音助手。回答应直接、口语化，通常不超过三句话。
VOICE_INPUT_DEVICE=
VOICE_OUTPUT_DEVICE=
VOICE_ASR_MODEL=base
VOICE_ASR_DEVICE=cpu
VOICE_ASR_COMPUTE_TYPE=int8
VOICE_PIPER_MODEL=models/piper/zh_CN-huayan-medium.onnx
VOICE_PIPER_CONFIG=models/piper/zh_CN-huayan-medium.onnx.json
VOICE_METRICS_PATH=logs/turns.jsonl
```

- [ ] **Step 4: Create package markers and README**

Each `__init__.py` contains:

```python
"""Voice interaction MVP package."""
```

`README.md`:

```markdown
# Voice Interaction MVP

本项目实现一个可测量的级联语音基线：麦克风 → VAD → 本地 ASR → 云端流式 LLM → 本地 TTS → 扬声器。

## Environment

使用 Windows 上已安装的 Python 3.12，不使用默认 Python 3.14：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

复制 `.env.example` 为 `.env`，填写云端 LLM API Key，然后运行 `scripts/download_piper_zh.ps1`。
```

- [ ] **Step 5: Create and install the Python 3.12 environment**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
python --version
```

Expected: `Python 3.12.x`; installation completes without using the system Python 3.14 interpreter.

- [ ] **Step 6: Commit the scaffold**

```powershell
git add .gitignore .env.example pyproject.toml README.md Agent.md docs src models
git commit -m "chore: scaffold cascaded voice MVP"
```

---

### Task 2: Add Typed Configuration

**Files:**
- Create: `src/voice_interaction/config.py`
- Create: `tests/test_config.py`

- [ ] **Step 1: Write the failing configuration tests**

```python
from pathlib import Path

import pytest
from pydantic import ValidationError

from voice_interaction.config import Settings


def test_settings_use_robot_friendly_audio_defaults(tmp_path: Path) -> None:
    settings = Settings(
        llm_api_key="secret",
        metrics_path=tmp_path / "turns.jsonl",
    )
    assert settings.sample_rate == 16_000
    assert settings.frame_ms == 20
    assert settings.vad_end_silence_ms == 300
    assert settings.asr_device == "cpu"
    assert settings.asr_compute_type == "int8"


def test_settings_require_llm_key() -> None:
    with pytest.raises(ValidationError):
        Settings(llm_api_key="")


def test_blank_device_uses_default_and_numeric_device_becomes_index() -> None:
    settings = Settings(
        llm_api_key="secret",
        input_device="",
        output_device="4",
    )
    assert settings.input_device is None
    assert settings.output_device == 4
```

- [ ] **Step 2: Run the tests and verify failure**

```powershell
pytest tests/test_config.py -v
```

Expected: collection fails because `voice_interaction.config` does not exist.

- [ ] **Step 3: Implement `Settings`**

```python
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="VOICE_",
        extra="ignore",
    )

    sample_rate: int = 16_000
    frame_ms: int = 20
    input_device: int | str | None = None
    output_device: int | str | None = None

    vad_aggressiveness: int = Field(default=2, ge=0, le=3)
    vad_start_frames: int = Field(default=3, ge=1)
    vad_end_silence_ms: int = Field(default=300, ge=100, le=1500)
    vad_pre_roll_ms: int = Field(default=200, ge=0, le=1000)

    asr_model: str = "base"
    asr_device: str = "cpu"
    asr_compute_type: str = "int8"
    asr_language: str | None = "zh"

    llm_api_key: str
    llm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_model: str = "qwen-flash"
    llm_system_prompt: str = (
        "你是机器人语音助手。回答应直接、口语化，通常不超过三句话。"
    )
    llm_timeout_seconds: float = Field(default=15.0, gt=0)

    piper_model: Path = Path("models/piper/zh_CN-huayan-medium.onnx")
    piper_config: Path = Path("models/piper/zh_CN-huayan-medium.onnx.json")
    piper_executable: str = "piper"

    metrics_path: Path = Path("logs/turns.jsonl")
    max_reply_chunk_chars: int = Field(default=48, ge=12, le=120)

    @field_validator("llm_api_key")
    @classmethod
    def key_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("VOICE_LLM_API_KEY must not be blank")
        return value

    @field_validator("input_device", "output_device", mode="before")
    @classmethod
    def blank_device_means_default(cls, value):
        if value == "":
            return None
        if isinstance(value, str) and value.strip().isdigit():
            return int(value)
        return value

    @property
    def frame_samples(self) -> int:
        return self.sample_rate * self.frame_ms // 1000
```

- [ ] **Step 4: Run the tests**

```powershell
pytest tests/test_config.py -v
```

Expected: 3 tests pass.

- [ ] **Step 5: Commit**

```powershell
git add src/voice_interaction/config.py tests/test_config.py
git commit -m "feat: add typed runtime configuration"
```

---

### Task 3: Define Events, Turn Identity, and Monotonic Time

**Files:**
- Create: `src/voice_interaction/events.py`
- Create: `tests/test_events.py`

- [ ] **Step 1: Write failing event tests**

```python
import numpy as np

from voice_interaction.events import AudioBuffer, AudioFrame, SpeechSegment, new_turn_id


def test_audio_frame_is_mono_float32() -> None:
    frame = AudioFrame(
        samples=np.zeros(320, dtype=np.float32),
        sample_rate=16_000,
        captured_ns=100,
        sequence=3,
    )
    assert frame.duration_ms == 20.0


def test_turn_ids_are_unique() -> None:
    assert new_turn_id() != new_turn_id()


def test_audio_buffer_keeps_turn_id() -> None:
    audio = AudioBuffer(
        turn_id="turn-a",
        samples=np.zeros(100, dtype=np.float32),
        sample_rate=22_050,
    )
    assert audio.turn_id == "turn-a"
```

- [ ] **Step 2: Run tests and verify failure**

```powershell
pytest tests/test_events.py -v
```

Expected: module import fails.

- [ ] **Step 3: Implement the event types**

```python
from dataclasses import dataclass
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

FloatAudio = NDArray[np.float32]


def new_turn_id() -> str:
    return f"turn-{uuid4().hex}"


@dataclass(slots=True, frozen=True)
class AudioFrame:
    samples: FloatAudio
    sample_rate: int
    captured_ns: int
    sequence: int

    @property
    def duration_ms(self) -> float:
        return len(self.samples) * 1000.0 / self.sample_rate


@dataclass(slots=True, frozen=True)
class SpeechSegment:
    samples: FloatAudio
    sample_rate: int
    speech_started_ns: int
    last_voice_ns: int
    endpoint_detected_ns: int


@dataclass(slots=True, frozen=True)
class Transcript:
    text: str
    language: str | None
    language_probability: float | None


@dataclass(slots=True, frozen=True)
class TextDelta:
    turn_id: str
    text: str


@dataclass(slots=True, frozen=True)
class AudioBuffer:
    turn_id: str
    samples: FloatAudio
    sample_rate: int
```

- [ ] **Step 4: Run tests**

```powershell
pytest tests/test_events.py -v
```

Expected: 3 tests pass.

- [ ] **Step 5: Commit**

```powershell
git add src/voice_interaction/events.py tests/test_events.py
git commit -m "feat: define timestamped voice events"
```

---

### Task 4: Add Per-Turn Metrics and JSONL Logging

**Files:**
- Create: `src/voice_interaction/metrics.py`
- Create: `tests/test_metrics.py`
- Create: `scripts/summarize_metrics.py`

- [ ] **Step 1: Write failing metrics tests**

```python
import json
from pathlib import Path

from voice_interaction.metrics import JsonlMetricsSink, TurnMetrics


def test_eou_to_first_audio_uses_last_voice_frame(tmp_path: Path) -> None:
    metrics = TurnMetrics(turn_id="turn-1")
    metrics.mark("last_voice_ns", 1_000_000_000)
    metrics.mark("playback_started_ns", 1_835_000_000)
    assert metrics.eou_to_first_audio_ms == 835.0

    path = tmp_path / "turns.jsonl"
    JsonlMetricsSink(path).write(metrics)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["eou_to_first_audio_ms"] == 835.0
```

- [ ] **Step 2: Run and verify failure**

```powershell
pytest tests/test_metrics.py -v
```

Expected: module import fails.

- [ ] **Step 3: Implement metrics**

```python
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(slots=True)
class TurnMetrics:
    turn_id: str
    timestamps_ns: dict[str, int] = field(default_factory=dict)
    transcript: str = ""
    reply_text: str = ""
    error: str | None = None

    def mark(self, name: str, timestamp_ns: int) -> None:
        self.timestamps_ns[name] = timestamp_ns

    def elapsed_ms(self, start: str, end: str) -> float | None:
        if start not in self.timestamps_ns or end not in self.timestamps_ns:
            return None
        return round((self.timestamps_ns[end] - self.timestamps_ns[start]) / 1_000_000, 3)

    @property
    def eou_to_first_audio_ms(self) -> float | None:
        return self.elapsed_ms("last_voice_ns", "playback_started_ns")

    def as_record(self) -> dict[str, object]:
        record = asdict(self)
        record["eou_to_first_audio_ms"] = self.eou_to_first_audio_ms
        return record


class JsonlMetricsSink:
    def __init__(self, path: Path) -> None:
        self.path = path

    def write(self, metrics: TurnMetrics) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metrics.as_record(), ensure_ascii=False) + "\n")
```

- [ ] **Step 4: Create the summary script**

```python
import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    args = parser.parse_args()

    records = [
        json.loads(line)
        for line in args.path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    values = [
        row["eou_to_first_audio_ms"]
        for row in records
        if row.get("eou_to_first_audio_ms") is not None and row.get("error") is None
    ]
    if not values:
        raise SystemExit("No successful EOU-to-first-audio samples found")

    print(f"samples={len(values)}")
    print(f"p50_ms={np.percentile(values, 50):.1f}")
    print(f"p95_ms={np.percentile(values, 95):.1f}")
    print(f"max_ms={max(values):.1f}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run tests**

```powershell
pytest tests/test_metrics.py -v
```

Expected: 1 test passes.

- [ ] **Step 6: Commit**

```powershell
git add src/voice_interaction/metrics.py tests/test_metrics.py scripts/summarize_metrics.py
git commit -m "feat: record per-turn latency metrics"
```

---

### Task 5: Implement Audio Device Listing, Capture, and Playback

**Files:**
- Create: `src/voice_interaction/audio/devices.py`
- Create: `src/voice_interaction/audio/capture.py`
- Create: `src/voice_interaction/audio/playback.py`
- Create: `tests/test_playback.py`

- [ ] **Step 1: Write a failing playback test with a fake backend**

```python
import numpy as np
import pytest

from voice_interaction.audio.playback import Playback
from voice_interaction.events import AudioBuffer


class FakeSoundDevice:
    def __init__(self) -> None:
        self.calls: list[tuple[np.ndarray, int, bool, object]] = []

    def play(self, samples, samplerate, blocking, device) -> None:
        self.calls.append((samples, samplerate, blocking, device))

    def stop(self) -> None:
        pass


@pytest.mark.asyncio
async def test_playback_uses_buffer_sample_rate() -> None:
    backend = FakeSoundDevice()
    playback = Playback(output_device=4, backend=backend)
    audio = AudioBuffer("turn-1", np.zeros(100, dtype=np.float32), 22_050)
    await playback.play(audio)
    assert backend.calls[0][1:] == (22_050, True, 4)
```

- [ ] **Step 2: Run and verify failure**

```powershell
pytest tests/test_playback.py -v
```

Expected: module import fails.

- [ ] **Step 3: Implement device listing**

```python
import sounddevice as sd


def list_devices() -> list[dict[str, object]]:
    devices = sd.query_devices()
    return [
        {
            "index": index,
            "name": device["name"],
            "inputs": device["max_input_channels"],
            "outputs": device["max_output_channels"],
            "default_sample_rate": device["default_samplerate"],
        }
        for index, device in enumerate(devices)
    ]
```

- [ ] **Step 4: Implement microphone capture**

```python
import asyncio
import time
from collections.abc import AsyncIterator

import numpy as np
import sounddevice as sd

from voice_interaction.events import AudioFrame


class MicrophoneCapture:
    def __init__(
        self,
        sample_rate: int,
        frame_samples: int,
        input_device: int | str | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self.input_device = input_device

    async def frames(self) -> AsyncIterator[AudioFrame]:
        sequence = 0
        with sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.frame_samples,
            device=self.input_device,
        ) as stream:
            while True:
                data, overflowed = await asyncio.to_thread(
                    stream.read,
                    self.frame_samples,
                )
                if overflowed:
                    raise RuntimeError("microphone input overflow")
                yield AudioFrame(
                    samples=np.asarray(data[:, 0], dtype=np.float32).copy(),
                    sample_rate=self.sample_rate,
                    captured_ns=time.monotonic_ns(),
                    sequence=sequence,
                )
                sequence += 1
```

- [ ] **Step 5: Implement playback**

```python
import asyncio
from typing import Protocol

import sounddevice as sd

from voice_interaction.events import AudioBuffer


class SoundDeviceBackend(Protocol):
    def play(self, samples, samplerate, blocking, device) -> None: ...
    def stop(self) -> None: ...


class Playback:
    def __init__(
        self,
        output_device: int | str | None = None,
        backend: SoundDeviceBackend = sd,
    ) -> None:
        self.output_device = output_device
        self.backend = backend

    async def play(self, audio: AudioBuffer) -> None:
        await asyncio.to_thread(
            self.backend.play,
            audio.samples,
            samplerate=audio.sample_rate,
            blocking=True,
            device=self.output_device,
        )

    def stop(self) -> None:
        self.backend.stop()
```

- [ ] **Step 6: Run tests and manually list devices**

```powershell
pytest tests/test_playback.py -v
python -c "from voice_interaction.audio.devices import list_devices; [print(d) for d in list_devices()]"
```

Expected: test passes and the command prints at least one input-capable and one output-capable device. Record the chosen indexes in local `.env`, not `.env.example`.

- [ ] **Step 7: Commit**

```powershell
git add src/voice_interaction/audio tests/test_playback.py
git commit -m "feat: add microphone capture and speaker playback"
```

---

### Task 6: Implement WebRTC VAD Endpointing

**Files:**
- Create: `src/voice_interaction/vad/webrtc_endpoint.py`
- Create: `tests/test_vad_endpoint.py`

- [ ] **Step 1: Write endpoint tests using a deterministic detector**

```python
import numpy as np

from voice_interaction.events import AudioFrame
from voice_interaction.vad.webrtc_endpoint import EndpointDetector


class SequenceVad:
    def __init__(self, decisions: list[bool]) -> None:
        self.decisions = iter(decisions)

    def is_speech(self, pcm: bytes, sample_rate: int) -> bool:
        return next(self.decisions)


def frame(sequence: int) -> AudioFrame:
    return AudioFrame(
        samples=np.full(320, 0.1, dtype=np.float32),
        sample_rate=16_000,
        captured_ns=sequence * 20_000_000,
        sequence=sequence,
    )


def test_endpoint_returns_last_actual_voice_timestamp() -> None:
    vad = SequenceVad([False, True, True, True, False, False, False])
    detector = EndpointDetector(
        vad=vad,
        start_frames=2,
        end_silence_frames=3,
        pre_roll_frames=3,
    )
    result = None
    for index in range(7):
        result = detector.push(frame(index)) or result

    assert result is not None
    assert result.last_voice_ns == 60_000_000
    assert result.endpoint_detected_ns == 120_000_000
    assert len(result.samples) == 7 * 320
```

- [ ] **Step 2: Run and verify failure**

```powershell
pytest tests/test_vad_endpoint.py -v
```

Expected: module import fails.

- [ ] **Step 3: Implement the VAD adapter and endpoint detector**

```python
from collections import deque
from typing import Protocol

import numpy as np
import webrtcvad

from voice_interaction.events import AudioFrame, SpeechSegment


class VoiceActivityDetector(Protocol):
    def is_speech(self, pcm: bytes, sample_rate: int) -> bool: ...


class WebRtcVad:
    def __init__(self, aggressiveness: int) -> None:
        self._vad = webrtcvad.Vad(aggressiveness)

    def is_speech(self, pcm: bytes, sample_rate: int) -> bool:
        return self._vad.is_speech(pcm, sample_rate)


def float32_to_pcm16(samples: np.ndarray) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


class EndpointDetector:
    def __init__(
        self,
        vad: VoiceActivityDetector,
        start_frames: int,
        end_silence_frames: int,
        pre_roll_frames: int,
    ) -> None:
        self.vad = vad
        self.start_frames = start_frames
        self.end_silence_frames = end_silence_frames
        self.pre_roll = deque(maxlen=pre_roll_frames)
        self._active = False
        self._voice_run = 0
        self._silence_run = 0
        self._frames: list[AudioFrame] = []
        self._speech_started_ns = 0
        self._last_voice_ns = 0

    def push(self, frame: AudioFrame) -> SpeechSegment | None:
        speech = self.vad.is_speech(float32_to_pcm16(frame.samples), frame.sample_rate)
        if not self._active:
            self.pre_roll.append(frame)
            self._voice_run = self._voice_run + 1 if speech else 0
            if self._voice_run >= self.start_frames:
                self._active = True
                self._frames = list(self.pre_roll)
                self._speech_started_ns = self._frames[0].captured_ns
                self._last_voice_ns = frame.captured_ns
            return None

        self._frames.append(frame)
        if speech:
            self._last_voice_ns = frame.captured_ns
            self._silence_run = 0
            return None

        self._silence_run += 1
        if self._silence_run < self.end_silence_frames:
            return None

        result = SpeechSegment(
            samples=np.concatenate([item.samples for item in self._frames]),
            sample_rate=frame.sample_rate,
            speech_started_ns=self._speech_started_ns,
            last_voice_ns=self._last_voice_ns,
            endpoint_detected_ns=frame.captured_ns,
        )
        self.reset()
        return result

    def reset(self) -> None:
        self.pre_roll.clear()
        self._active = False
        self._voice_run = 0
        self._silence_run = 0
        self._frames = []
        self._speech_started_ns = 0
        self._last_voice_ns = 0
```

- [ ] **Step 4: Run tests**

```powershell
pytest tests/test_vad_endpoint.py -v
```

Expected: 1 test passes.

- [ ] **Step 5: Commit**

```powershell
git add src/voice_interaction/vad tests/test_vad_endpoint.py
git commit -m "feat: detect speech endpoints with WebRTC VAD"
```

---

### Task 7: Add the Local faster-whisper ASR Provider

**Files:**
- Create: `src/voice_interaction/asr/base.py`
- Create: `src/voice_interaction/asr/faster_whisper_provider.py`
- Create: `tests/test_asr_provider.py`

- [ ] **Step 1: Write a failing test with a fake model**

```python
import numpy as np
import pytest

from voice_interaction.asr.faster_whisper_provider import FasterWhisperAsr
from voice_interaction.events import SpeechSegment


class Segment:
    text = " 你好，机器人。 "


class Info:
    language = "zh"
    language_probability = 0.98


class FakeModel:
    def transcribe(self, samples, **kwargs):
        return iter([Segment()]), Info()


@pytest.mark.asyncio
async def test_transcribe_returns_clean_text() -> None:
    provider = FasterWhisperAsr(model=FakeModel(), language="zh")
    speech = SpeechSegment(
        np.zeros(16_000, dtype=np.float32),
        16_000,
        1,
        2,
        3,
    )
    result = await provider.transcribe(speech)
    assert result.text == "你好，机器人。"
    assert result.language == "zh"
```

- [ ] **Step 2: Run and verify failure**

```powershell
pytest tests/test_asr_provider.py -v
```

Expected: module import fails.

- [ ] **Step 3: Define the provider protocol**

```python
from typing import Protocol

from voice_interaction.events import SpeechSegment, Transcript


class AsrProvider(Protocol):
    async def transcribe(self, speech: SpeechSegment) -> Transcript: ...
```

- [ ] **Step 4: Implement faster-whisper**

```python
import asyncio

from faster_whisper import WhisperModel

from voice_interaction.events import SpeechSegment, Transcript


class FasterWhisperAsr:
    def __init__(
        self,
        model_name: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str | None = "zh",
        model=None,
    ) -> None:
        self.language = language
        self.model = model or WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
        )

    async def transcribe(self, speech: SpeechSegment) -> Transcript:
        return await asyncio.to_thread(self._transcribe_sync, speech)

    def _transcribe_sync(self, speech: SpeechSegment) -> Transcript:
        segments, info = self.model.transcribe(
            speech.samples,
            language=self.language,
            beam_size=1,
            best_of=1,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        text = "".join(segment.text for segment in segments).strip()
        return Transcript(
            text=text,
            language=getattr(info, "language", self.language),
            language_probability=getattr(info, "language_probability", None),
        )
```

- [ ] **Step 5: Run tests**

```powershell
pytest tests/test_asr_provider.py -v
```

Expected: 1 test passes.

- [ ] **Step 6: Perform a model-load smoke check**

```powershell
python -c "from voice_interaction.asr.faster_whisper_provider import FasterWhisperAsr; FasterWhisperAsr(); print('ASR_READY')"
```

Expected: first run downloads the `base` model, then prints `ASR_READY`. Record download size and model cache location in the implementation notes.

- [ ] **Step 7: Commit**

```powershell
git add src/voice_interaction/asr tests/test_asr_provider.py
git commit -m "feat: add local faster-whisper ASR"
```

---

### Task 8: Add the OpenAI-Compatible Streaming LLM Provider

**Files:**
- Create: `src/voice_interaction/llm/base.py`
- Create: `src/voice_interaction/llm/openai_compatible.py`
- Create: `tests/test_llm_provider.py`

- [ ] **Step 1: Write a failing async streaming test**

```python
import pytest

from voice_interaction.llm.openai_compatible import OpenAICompatibleLLM


class Delta:
    def __init__(self, content):
        self.content = content


class Choice:
    def __init__(self, content):
        self.delta = Delta(content)


class Chunk:
    def __init__(self, content):
        self.choices = [Choice(content)]


class Stream:
    def __init__(self):
        self.items = iter([Chunk("你好"), Chunk(None), Chunk("。")])

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self.items)
        except StopIteration:
            raise StopAsyncIteration


class Completions:
    async def create(self, **kwargs):
        assert kwargs["stream"] is True
        return Stream()


class FakeClient:
    def __init__(self):
        self.chat = type("Chat", (), {"completions": Completions()})()


@pytest.mark.asyncio
async def test_stream_reply_skips_empty_deltas() -> None:
    provider = OpenAICompatibleLLM(
        model="fast-model",
        system_prompt="short",
        client=FakeClient(),
    )
    chunks = [chunk async for chunk in provider.stream_reply("turn-1", "你好")]
    assert [chunk.text for chunk in chunks] == ["你好", "。"]
```

- [ ] **Step 2: Run and verify failure**

```powershell
pytest tests/test_llm_provider.py -v
```

Expected: module import fails.

- [ ] **Step 3: Define the LLM protocol**

```python
from collections.abc import AsyncIterator
from typing import Protocol

from voice_interaction.events import TextDelta


class LlmProvider(Protocol):
    def stream_reply(self, turn_id: str, user_text: str) -> AsyncIterator[TextDelta]: ...
```

- [ ] **Step 4: Implement the OpenAI-compatible adapter**

```python
from collections.abc import AsyncIterator

from openai import AsyncOpenAI

from voice_interaction.events import TextDelta


class OpenAICompatibleLLM:
    def __init__(
        self,
        model: str,
        system_prompt: str,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = 15.0,
        client=None,
    ) -> None:
        self.model = model
        self.system_prompt = system_prompt
        self.client = client or AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=1,
        )

    async def stream_reply(
        self,
        turn_id: str,
        user_text: str,
    ) -> AsyncIterator[TextDelta]:
        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_text},
            ],
            stream=True,
            temperature=0.3,
        )
        async for chunk in stream:
            content = chunk.choices[0].delta.content
            if content:
                yield TextDelta(turn_id=turn_id, text=content)
```

- [ ] **Step 5: Run tests**

```powershell
pytest tests/test_llm_provider.py -v
```

Expected: 1 test passes.

- [ ] **Step 6: Run a real connectivity smoke test**

After copying `.env.example` to `.env` and setting the key:

```powershell
@'
import asyncio

from voice_interaction.config import Settings
from voice_interaction.llm.openai_compatible import OpenAICompatibleLLM


async def run() -> None:
    settings = Settings()
    provider = OpenAICompatibleLLM(
        settings.llm_model,
        settings.llm_system_prompt,
        settings.llm_api_key,
        settings.llm_base_url,
        settings.llm_timeout_seconds,
    )
    parts = [
        chunk.text
        async for chunk in provider.stream_reply("smoke", "只回复：连接成功")
    ]
    print("".join(parts))


asyncio.run(run())
'@ | python -
```

Expected output contains `连接成功`. Do not print the API key.

- [ ] **Step 7: Commit**

```powershell
git add src/voice_interaction/llm tests/test_llm_provider.py
git commit -m "feat: stream replies from cloud LLM"
```

---

### Task 9: Add Incremental Sentence Chunking

**Files:**
- Create: `src/voice_interaction/text/sentence_chunker.py`
- Create: `tests/test_sentence_chunker.py`

- [ ] **Step 1: Write failing Chinese and English chunking tests**

```python
from voice_interaction.text.sentence_chunker import SentenceChunker


def test_emits_on_chinese_sentence_boundary() -> None:
    chunker = SentenceChunker(max_chars=20)
    assert chunker.push("你好") == []
    assert chunker.push("，我是机器人。下一句") == ["你好，我是机器人。"]
    assert chunker.flush() == ["下一句"]


def test_forces_chunk_when_text_is_too_long() -> None:
    chunker = SentenceChunker(max_chars=6)
    assert chunker.push("1234567") == ["123456"]
    assert chunker.flush() == ["7"]
```

- [ ] **Step 2: Run and verify failure**

```powershell
pytest tests/test_sentence_chunker.py -v
```

Expected: module import fails.

- [ ] **Step 3: Implement the chunker**

```python
import re


class SentenceChunker:
    _boundary = re.compile(r"^(.+?[。！？!?；;\n])")

    def __init__(self, max_chars: int = 48) -> None:
        self.max_chars = max_chars
        self.buffer = ""

    def push(self, delta: str) -> list[str]:
        self.buffer += delta
        ready: list[str] = []
        while self.buffer:
            match = self._boundary.match(self.buffer)
            if match:
                sentence = match.group(1).strip()
                self.buffer = self.buffer[len(match.group(1)) :]
                if sentence:
                    ready.append(sentence)
                continue
            if len(self.buffer) > self.max_chars:
                sentence = self.buffer[: self.max_chars].strip()
                self.buffer = self.buffer[self.max_chars :]
                if sentence:
                    ready.append(sentence)
                continue
            break
        return ready

    def flush(self) -> list[str]:
        remaining = self.buffer.strip()
        self.buffer = ""
        return [remaining] if remaining else []
```

- [ ] **Step 4: Run tests**

```powershell
pytest tests/test_sentence_chunker.py -v
```

Expected: 2 tests pass.

- [ ] **Step 5: Commit**

```powershell
git add src/voice_interaction/text tests/test_sentence_chunker.py
git commit -m "feat: split streaming text into speakable chunks"
```

---

### Task 10: Download and Integrate Local Piper TTS

**Files:**
- Create: `scripts/download_piper_zh.ps1`
- Create: `src/voice_interaction/tts/base.py`
- Create: `src/voice_interaction/tts/piper_provider.py`
- Create: `tests/test_tts_provider.py`

- [ ] **Step 1: Create the verified download script**

```powershell
$ErrorActionPreference = 'Stop'
$target = Join-Path $PSScriptRoot '..\models\piper'
$target = [System.IO.Path]::GetFullPath($target)
New-Item -ItemType Directory -Force -Path $target | Out-Null

$modelUrl = 'https://huggingface.co/rhasspy/piper-voices/resolve/main/zh/zh_CN/huayan/medium/zh_CN-huayan-medium.onnx'
$configUrl = 'https://huggingface.co/rhasspy/piper-voices/resolve/main/zh/zh_CN/huayan/medium/zh_CN-huayan-medium.onnx.json'
$modelPath = Join-Path $target 'zh_CN-huayan-medium.onnx'
$configPath = Join-Path $target 'zh_CN-huayan-medium.onnx.json'

Invoke-WebRequest -Uri $modelUrl -OutFile $modelPath
Invoke-WebRequest -Uri $configUrl -OutFile $configPath

if ((Get-Item -LiteralPath $modelPath).Length -lt 60000000) {
    throw 'Downloaded Piper model is unexpectedly small'
}
if ((Get-Item -LiteralPath $configPath).Length -lt 1000) {
    throw 'Downloaded Piper config is unexpectedly small'
}
Write-Output "Piper model ready: $modelPath"
```

- [ ] **Step 2: Write a failing provider test with a fake process runner**

```python
from pathlib import Path

import numpy as np
import pytest

from voice_interaction.tts.piper_provider import PiperTts


class FakeRunner:
    def __call__(self, command, *, input, text, check, capture_output):
        output_path = Path(command[command.index("--output_file") + 1])
        import soundfile as sf

        sf.write(output_path, np.zeros(2205, dtype=np.float32), 22_050)


@pytest.mark.asyncio
async def test_synthesize_reads_generated_wave(tmp_path: Path) -> None:
    model = tmp_path / "voice.onnx"
    config = tmp_path / "voice.onnx.json"
    model.write_bytes(b"model")
    config.write_text("{}", encoding="utf-8")
    provider = PiperTts(model, config, runner=FakeRunner())
    audio = await provider.synthesize("turn-1", "你好")
    assert audio.turn_id == "turn-1"
    assert audio.sample_rate == 22_050
    assert audio.samples.dtype == np.float32
```

- [ ] **Step 3: Run and verify failure**

```powershell
pytest tests/test_tts_provider.py -v
```

Expected: module import fails.

- [ ] **Step 4: Define the TTS protocol**

```python
from typing import Protocol

from voice_interaction.events import AudioBuffer


class TtsProvider(Protocol):
    async def synthesize(self, turn_id: str, text: str) -> AudioBuffer: ...
```

- [ ] **Step 5: Implement the Piper CLI adapter**

```python
import asyncio
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from voice_interaction.events import AudioBuffer


class PiperTts:
    def __init__(
        self,
        model_path: Path,
        config_path: Path,
        executable: str = "piper",
        runner=subprocess.run,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(model_path)
        if not config_path.exists():
            raise FileNotFoundError(config_path)
        self.model_path = model_path
        self.config_path = config_path
        self.executable = executable
        self.runner = runner

    async def synthesize(self, turn_id: str, text: str) -> AudioBuffer:
        return await asyncio.to_thread(self._synthesize_sync, turn_id, text)

    def _synthesize_sync(self, turn_id: str, text: str) -> AudioBuffer:
        with tempfile.TemporaryDirectory(prefix="voice-mvp-") as temp_dir:
            output_path = Path(temp_dir) / "speech.wav"
            command = [
                self.executable,
                "--model",
                str(self.model_path),
                "--config",
                str(self.config_path),
                "--output_file",
                str(output_path),
            ]
            self.runner(
                command,
                input=text,
                text=True,
                check=True,
                capture_output=True,
            )
            samples, sample_rate = sf.read(output_path, dtype="float32")
            if samples.ndim == 2:
                samples = samples.mean(axis=1)
            return AudioBuffer(
                turn_id=turn_id,
                samples=np.asarray(samples, dtype=np.float32),
                sample_rate=int(sample_rate),
            )
```

- [ ] **Step 6: Run tests and real TTS smoke test**

```powershell
.\scripts\download_piper_zh.ps1
pytest tests/test_tts_provider.py -v
"你好，这是本地语音合成测试。" | piper --model models\piper\zh_CN-huayan-medium.onnx --config models\piper\zh_CN-huayan-medium.onnx.json --output_file logs\piper-smoke.wav
```

Expected: test passes and `logs/piper-smoke.wav` is created and can be played locally.

- [ ] **Step 7: Commit**

```powershell
git add scripts/download_piper_zh.ps1 src/voice_interaction/tts tests/test_tts_provider.py models/piper/.gitkeep
git commit -m "feat: synthesize Chinese speech with local Piper"
```

---

### Task 11: Build the Turn Pipeline with Bounded Queues

**Files:**
- Create: `src/voice_interaction/orchestration/pipeline.py`
- Create: `tests/test_pipeline.py`

- [ ] **Step 1: Write a failing end-to-end pipeline test using fakes**

```python
import numpy as np
import pytest

from voice_interaction.events import AudioBuffer, SpeechSegment, TextDelta, Transcript
from voice_interaction.metrics import TurnMetrics
from voice_interaction.orchestration.pipeline import VoicePipeline


class FakeAsr:
    async def transcribe(self, speech):
        return Transcript("你好", "zh", 0.99)


class FakeLlm:
    async def stream_reply(self, turn_id, user_text):
        yield TextDelta(turn_id, "你好。")
        yield TextDelta(turn_id, "很高兴见到你。")


class FakeTts:
    async def synthesize(self, turn_id, text):
        return AudioBuffer(turn_id, np.zeros(100, dtype=np.float32), 16_000)


class FakePlayback:
    def __init__(self):
        self.buffers = []

    async def play(self, audio):
        self.buffers.append(audio)


class MemorySink:
    def __init__(self):
        self.metrics = []

    def write(self, metrics):
        self.metrics.append(metrics)


@pytest.mark.asyncio
async def test_pipeline_transcribes_streams_synthesizes_and_plays() -> None:
    playback = FakePlayback()
    sink = MemorySink()
    pipeline = VoicePipeline(
        asr=FakeAsr(),
        llm=FakeLlm(),
        tts=FakeTts(),
        playback=playback,
        metrics_sink=sink,
        max_reply_chunk_chars=48,
        clock=lambda: 2_000_000_000,
    )
    speech = SpeechSegment(
        np.zeros(1600, dtype=np.float32),
        16_000,
        1_000_000_000,
        1_500_000_000,
        1_800_000_000,
    )
    metrics = await pipeline.run_turn(speech, turn_id="turn-1")
    assert metrics.transcript == "你好"
    assert metrics.reply_text == "你好。很高兴见到你。"
    assert len(playback.buffers) == 2
    assert sink.metrics == [metrics]
```

- [ ] **Step 2: Run and verify failure**

```powershell
pytest tests/test_pipeline.py -v
```

Expected: module import fails.

- [ ] **Step 3: Implement the pipeline**

```python
import asyncio
import time
from collections.abc import Callable

from voice_interaction.events import SpeechSegment
from voice_interaction.metrics import JsonlMetricsSink, TurnMetrics
from voice_interaction.text.sentence_chunker import SentenceChunker


class VoicePipeline:
    def __init__(
        self,
        asr,
        llm,
        tts,
        playback,
        metrics_sink: JsonlMetricsSink,
        max_reply_chunk_chars: int,
        clock: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self.asr = asr
        self.llm = llm
        self.tts = tts
        self.playback = playback
        self.metrics_sink = metrics_sink
        self.max_reply_chunk_chars = max_reply_chunk_chars
        self.clock = clock

    async def run_turn(self, speech: SpeechSegment, turn_id: str) -> TurnMetrics:
        metrics = TurnMetrics(turn_id=turn_id)
        metrics.mark("speech_started_ns", speech.speech_started_ns)
        metrics.mark("last_voice_ns", speech.last_voice_ns)
        metrics.mark("endpoint_detected_ns", speech.endpoint_detected_ns)
        text_queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=4)
        audio_queue = asyncio.Queue(maxsize=2)

        try:
            transcript = await self.asr.transcribe(speech)
            metrics.mark("asr_final_ns", self.clock())
            metrics.transcript = transcript.text
            if not transcript.text:
                raise RuntimeError("ASR returned an empty transcript")

            async def produce_text() -> None:
                chunker = SentenceChunker(self.max_reply_chunk_chars)
                reply_parts: list[str] = []
                metrics.mark("llm_request_ns", self.clock())
                first_delta = True
                async for delta in self.llm.stream_reply(turn_id, transcript.text):
                    if first_delta:
                        metrics.mark("llm_first_token_ns", self.clock())
                        first_delta = False
                    reply_parts.append(delta.text)
                    for sentence in chunker.push(delta.text):
                        await text_queue.put(sentence)
                for sentence in chunker.flush():
                    await text_queue.put(sentence)
                metrics.reply_text = "".join(reply_parts)
                await text_queue.put(None)

            async def synthesize_text() -> None:
                first_audio = True
                while True:
                    sentence = await text_queue.get()
                    if sentence is None:
                        await audio_queue.put(None)
                        return
                    audio = await self.tts.synthesize(turn_id, sentence)
                    if first_audio:
                        metrics.mark("tts_first_chunk_ns", self.clock())
                        first_audio = False
                    await audio_queue.put(audio)

            async def play_audio() -> None:
                first_playback = True
                while True:
                    audio = await audio_queue.get()
                    if audio is None:
                        return
                    if audio.turn_id != turn_id:
                        continue
                    if first_playback:
                        metrics.mark("playback_started_ns", self.clock())
                        first_playback = False
                    await self.playback.play(audio)

            async with asyncio.TaskGroup() as group:
                group.create_task(produce_text())
                group.create_task(synthesize_text())
                group.create_task(play_audio())
        except Exception as exc:
            metrics.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.metrics_sink.write(metrics)

        return metrics
```

- [ ] **Step 4: Run the test**

```powershell
pytest tests/test_pipeline.py -v
```

Expected: 1 test passes. The bounded queues prove text generation, synthesis, and playback are connected without unbounded accumulation.

- [ ] **Step 5: Commit**

```powershell
git add src/voice_interaction/orchestration tests/test_pipeline.py
git commit -m "feat: orchestrate ASR LLM TTS and playback"
```

---

### Task 12: Add the CLI and Real Microphone Loop

**Files:**
- Create: `src/voice_interaction/cli.py`
- Modify: `README.md`

- [ ] **Step 1: Implement CLI argument parsing and provider construction**

```python
import argparse
import asyncio
import json

from voice_interaction.asr.faster_whisper_provider import FasterWhisperAsr
from voice_interaction.audio.capture import MicrophoneCapture
from voice_interaction.audio.devices import list_devices
from voice_interaction.audio.playback import Playback
from voice_interaction.config import Settings
from voice_interaction.events import new_turn_id
from voice_interaction.llm.openai_compatible import OpenAICompatibleLLM
from voice_interaction.metrics import JsonlMetricsSink
from voice_interaction.orchestration.pipeline import VoicePipeline
from voice_interaction.tts.piper_provider import PiperTts
from voice_interaction.vad.webrtc_endpoint import EndpointDetector, WebRtcVad


async def listen_for_segment(capture, detector):
    async for frame in capture.frames():
        segment = detector.push(frame)
        if segment is not None:
            return segment
    raise RuntimeError("microphone stream ended")


async def run_voice_loop(settings: Settings, turns: int | None) -> None:
    asr = FasterWhisperAsr(
        model_name=settings.asr_model,
        device=settings.asr_device,
        compute_type=settings.asr_compute_type,
        language=settings.asr_language,
    )
    llm = OpenAICompatibleLLM(
        model=settings.llm_model,
        system_prompt=settings.llm_system_prompt,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        timeout_seconds=settings.llm_timeout_seconds,
    )
    tts = PiperTts(
        settings.piper_model,
        settings.piper_config,
        settings.piper_executable,
    )
    playback = Playback(settings.output_device)
    pipeline = VoicePipeline(
        asr=asr,
        llm=llm,
        tts=tts,
        playback=playback,
        metrics_sink=JsonlMetricsSink(settings.metrics_path),
        max_reply_chunk_chars=settings.max_reply_chunk_chars,
    )
    capture = MicrophoneCapture(
        settings.sample_rate,
        settings.frame_samples,
        settings.input_device,
    )
    detector = EndpointDetector(
        WebRtcVad(settings.vad_aggressiveness),
        start_frames=settings.vad_start_frames,
        end_silence_frames=settings.vad_end_silence_ms // settings.frame_ms,
        pre_roll_frames=settings.vad_pre_roll_ms // settings.frame_ms,
    )

    completed = 0
    while turns is None or completed < turns:
        print("请说话……")
        speech = await listen_for_segment(capture, detector)
        print("识别和回答中……")
        try:
            metrics = await pipeline.run_turn(speech, new_turn_id())
            print(f"ASR: {metrics.transcript}")
            print(f"LLM: {metrics.reply_text}")
            print(f"EOU→First Audio: {metrics.eou_to_first_audio_ms} ms")
        except Exception as exc:
            print(f"本轮失败: {type(exc).__name__}: {exc}")
        completed += 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--turns", type=int, default=None)
    args = parser.parse_args()

    if args.list_devices:
        print(json.dumps(list_devices(), ensure_ascii=False, indent=2))
        return

    settings = Settings()
    try:
        asyncio.run(run_voice_loop(settings, args.turns))
    except KeyboardInterrupt:
        print("\n已停止。")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Add run instructions to README**

Append:

```markdown
## Run

```powershell
Copy-Item .env.example .env
notepad .env
.\scripts\download_piper_zh.ps1
voice-mvp --list-devices
voice-mvp --turns 1
```

把正确的输入和输出设备 index 写入 `.env`。第一次 ASR 会下载 faster-whisper `base` 模型，因此不计入热启动延迟。

## Twenty-turn baseline

```powershell
voice-mvp --turns 20
python scripts\summarize_metrics.py logs\turns.jsonl
```
```

- [ ] **Step 3: Run all automated tests**

```powershell
pytest -q
```

Expected: all tests pass with no microphone, model, network, or API key required by unit tests.

- [ ] **Step 4: Run a one-turn real smoke test**

```powershell
voice-mvp --list-devices
voice-mvp --turns 1
```

Say: `你好，请用一句话介绍你自己。`

Expected:

- VAD detects the utterance.
- ASR prints a recognizable transcript.
- Cloud LLM returns streamed text.
- Piper creates local Chinese speech.
- The selected speaker plays the response.
- `logs/turns.jsonl` contains one record.
- The record contains `last_voice_ns`, `asr_final_ns`, `llm_first_token_ns`, `tts_first_chunk_ns`, `playback_started_ns`, and `eou_to_first_audio_ms`.

- [ ] **Step 5: Commit**

```powershell
git add src/voice_interaction/cli.py README.md tests
git commit -m "feat: run the cascaded voice MVP from microphone"
```

---

### Task 13: Validate Twenty Consecutive Turns and Produce the Baseline Report

**Files:**
- Create: `scripts/write_baseline.py`
- Create: `docs/baselines/cascade-mvp-baseline.md`
- Use: `logs/turns.jsonl` as an untracked runtime artifact

- [ ] **Step 1: Remove old runtime measurements without deleting project data**

Resolve the exact log path first:

```powershell
$metricsPath = [System.IO.Path]::GetFullPath('logs\turns.jsonl')
Write-Output $metricsPath
if (Test-Path -LiteralPath $metricsPath) {
    Remove-Item -LiteralPath $metricsPath
}
```

Expected: only `F:\Voice Interaction\logs\turns.jsonl` is removed if it exists.

- [ ] **Step 2: Warm the models and connection with one discarded turn**

```powershell
voice-mvp --turns 1
```

Expected: ASR model, Piper process, audio devices, and cloud connection are exercised once. Remove this single-turn log with the exact-path command from Step 1 before the measured run.

- [ ] **Step 3: Run twenty measured turns**

```powershell
voice-mvp --turns 20
```

Use a mix of short Mandarin utterances of roughly 1–8 seconds. At least five should contain dates, numbers or English words. Do not change the model or `.env` settings during the run.

Expected: 20 JSONL records, no device deadlock, and no reply from an earlier turn playing during a later turn.

- [ ] **Step 4: Calculate P50 and P95**

```powershell
python scripts\summarize_metrics.py logs\turns.jsonl
```

Expected: the first line is `samples=20`; the following lines contain numeric values for `p50_ms`, `p95_ms`, and `max_ms`.

Stage 1 is accepted even if it does not yet meet 800/1200ms. The purpose is to establish an honest baseline and identify the largest component.

- [ ] **Step 5: Create an automatic baseline report writer**

Create `scripts/write_baseline.py`:

```python
import json
import platform
import socket
import statistics
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import sounddevice as sd

from voice_interaction.config import Settings


def elapsed_ms(row: dict, start: str, end: str) -> float | None:
    stamps = row.get("timestamps_ns", {})
    if start not in stamps or end not in stamps:
        return None
    return (stamps[end] - stamps[start]) / 1_000_000


def percentile(rows: list[dict], start: str, end: str, q: int) -> float:
    values = [elapsed_ms(row, start, end) for row in rows]
    clean = [value for value in values if value is not None]
    return float(np.percentile(clean, q)) if clean else float("nan")


def tcp_connect_median_ms(url: str) -> float:
    parsed = urlparse(url)
    host = parsed.hostname
    if host is None:
        return float("nan")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    samples = []
    for _ in range(5):
        started = time.perf_counter()
        with socket.create_connection((host, port), timeout=5):
            pass
        samples.append((time.perf_counter() - started) * 1000)
    return statistics.median(samples)


def device_name(value, direction: int) -> str:
    index = value
    if index is None:
        index = sd.default.device[direction]
    info = sd.query_devices(index)
    return f"{info['name']} (index {index})"


def main() -> None:
    settings = Settings()
    metrics_path = settings.metrics_path
    rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    successful = [row for row in rows if row.get("error") is None]
    failures = [row.get("error") for row in rows if row.get("error")]
    eou_values = [
        row["eou_to_first_audio_ms"]
        for row in successful
        if row.get("eou_to_first_audio_ms") is not None
    ]
    components = {
        "Endpointing": percentile(successful, "last_voice_ns", "endpoint_detected_ns", 95),
        "ASR finalization": percentile(successful, "endpoint_detected_ns", "asr_final_ns", 95),
        "Cloud LLM first token": percentile(successful, "llm_request_ns", "llm_first_token_ns", 95),
        "First TTS chunk": percentile(successful, "llm_first_token_ns", "tts_first_chunk_ns", 95),
        "Playback handoff": percentile(successful, "tts_first_chunk_ns", "playback_started_ns", 95),
    }
    largest = max(components, key=lambda name: components[name])
    interventions = {
        "Endpointing": "tune VAD endpointing with a recorded speech/silence corpus",
        "ASR finalization": "replace final-result faster-whisper with streaming sherpa-onnx ASR",
        "Cloud LLM first token": "select a lower-latency cloud model or closer inference region",
        "First TTS chunk": "replace per-sentence Piper CLI with persistent streaming TTS",
        "Playback handoff": "profile and reduce playback device buffering",
    }
    component_lines = "\n".join(
        f"- {name} P95: {value:.1f} ms" for name, value in components.items()
    )
    failure_text = "; ".join(str(item) for item in failures) if failures else "none"
    report = f"""# Cascade Voice MVP Baseline

## Environment

- Date: 2026-07-28
- OS: {platform.platform()}
- CPU: Intel Core i9-14900HX
- RAM: 32GB
- GPU: RTX 4060 Laptop 8GB
- Python: {platform.python_version()}
- Audio input device: {device_name(settings.input_device, 0)}
- Audio output device: {device_name(settings.output_device, 1)}
- ASR: faster-whisper {settings.asr_model}, {settings.asr_device} {settings.asr_compute_type}
- LLM base URL/model: {settings.llm_base_url} / {settings.llm_model}
- TTS: Piper zh_CN-huayan-medium
- Median TCP connection time to LLM host: {tcp_connect_median_ms(settings.llm_base_url):.1f} ms

## Measurement Definition

EOU-to-First-Audio is measured from the last VAD-positive audio frame to the first call that starts speaker playback.

## Results

- Successful turns: {len(successful)}/{len(rows)}
- P50 EOU-to-First-Audio: {np.percentile(eou_values, 50):.1f} ms
- P95 EOU-to-First-Audio: {np.percentile(eou_values, 95):.1f} ms
- Maximum: {max(eou_values):.1f} ms
- Failures: {failure_text}

## Component Findings

{component_lines}

## Next Optimization Decision

The largest measured P95 component is {largest}. The next intervention is to {interventions[largest]}.
"""
    output = Path("docs/baselines/cascade-mvp-baseline.md")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Generate and inspect the report**

```powershell
python scripts\write_baseline.py
Get-Content -Encoding UTF8 docs\baselines\cascade-mvp-baseline.md
```

Expected: the report contains measured numeric P50/P95 values, actual device names, model configuration, network connection time, component P95 values, and one automatically selected next intervention.

- [ ] **Step 7: Final automated verification**

```powershell
pytest -q
git status --short
```

Expected: all tests pass. Git status shows only the intended baseline report or no unexpected files; `.env`, downloaded model files, and runtime logs remain untracked/ignored.

- [ ] **Step 8: Commit the baseline report**

```powershell
git add scripts/write_baseline.py docs/baselines/cascade-mvp-baseline.md
git commit -m "docs: record cascaded voice MVP baseline"
```

---

## Completion Criteria

The implementation is complete only when all of the following are true:

- Python 3.12 environment installs from `pyproject.toml`.
- Unit tests pass without requiring live devices, model downloads, network access, or API credentials.
- `voice-mvp --list-devices` enumerates real audio devices.
- A real Mandarin utterance passes through VAD, local ASR, cloud LLM, local TTS, and speaker playback.
- The LLM adapter streams text and is not tied to one vendor's business logic.
- Every turn uses a unique `turn_id`.
- EOU is measured from the last actual voice frame.
- JSONL contains the required stage timestamps.
- Twenty consecutive turns complete without audio-device deadlock or cross-turn playback.
- A baseline report records P50, P95, environment, model names, network condition and failures.
- No API key, raw voice recording, Piper model or `.env` file is committed.

## Follow-up Plans After This MVP

Create separate plans, in this order:

1. Replace final-result faster-whisper with streaming sherpa-onnx ASR and partial transcripts.
2. Replace per-sentence Piper CLI synthesis with persistent or truly streaming local TTS.
3. Add explicit wake word, local speaker enrollment and per-user session routing.
4. Add full-duplex capture, AEC, cancellation propagation and barge-in.
5. Add microphone-array DOA, online diarization and addressee confidence fusion.
6. Add multilingual routing and end-to-end Speech-to-Speech comparison.
