# 语音交互链路组件选型与实施计划

## 架构

```
麦克风 ──→ VAD ──→ 阿里云 Fun-ASR realtime API ──→ 云端 LLM ──→ 本地 Sherpa-ONNX TTS ──→ 扬声器
  ↑          ↑              ↑                      ↑               ↑
 保持      保持调参       DashScope SDK       OpenAI 兼容 API     sherpa-onnx
```

| 组件 | 位置 | 技术 |
|---|---|---|
| 麦克风 / 扬声器 | 本地 | sounddevice |
| VAD | 本地 | WebRTC VAD（调 `end_silence_ms` 300→200） |
| ASR | 云端 | 阿里云 DashScope Fun-ASR realtime (`fun-asr-realtime`) |
| LLM | 云端 | OpenAI 兼容 API（已有，不改） |
| TTS | 本地 | Sherpa-ONNX VITS INT8（22MB） |

---

## 一、目标延迟

```
时间线：
    0ms   VAD endpoint
  200ms   DashScope Recognition 请求完成
  400ms   Fun-ASR realtime 最终句子返回
  750ms   云端 LLM 首 token 到达
  800ms   首个文本 chunk（16 chars）到达本地
 1000ms   本地 TTS 首音频产出 → 播放  ← 用户听到声音
```

| 阶段 | 目标 | 说明 |
|---|---|---|
| VAD endpoint | 200ms | `end_silence_ms` 从 300→200 |
| Recognition + ASR | 200ms | DashScope Recognition，避免文件上传和批处理轮询 |
| LLM 首 token | 350ms | 选合适的小模型 |
| 文本到达本地 | 50ms | 几十 bytes，可忽略 |
| 本地 TTS 首音频 | 200ms | Sherpa-ONNX VITS INT8 |
| **总计** | **~1000ms** | 目标 1200ms，余量 200ms |

---

## 二、组件详设

### 2.1 VAD：保持，调参数

不改代码结构，只改默认值。

`src/voice_interaction/config.py`：
```python
vad_end_silence_ms: int = Field(default=200, ge=100, le=1_500)  # 300 → 200
```

### 2.2 ASR：DashScope Fun-ASR realtime（新文件）

**依赖**：`dashscope` Python SDK（PyPI: `dashscope`）。

**接口**：实现现有 `AsrProvider` 协议。

当前低延迟实现使用 DashScope `Recognition` 的同步文件入口。它仍然把 ASR 放在云端，但不使用批处理文件上传和 `Transcription.wait()` 轮询：

```
VAD 完成 → 写入临时 WAV → Recognition.call() → 获取最终句子
```

旧的 `Files.upload → Transcription.async_call → Transcription.wait` 流程只保留在下方的历史设计示例中，不是当前运行路径；它会因批处理任务轮询间隔让短语音 ASR 增加约 3-6 秒。

**新文件：`src/voice_interaction/asr/dashscope_asr_provider.py`**

```python
import time
from typing import Optional

import numpy as np
import soundfile as sf
import tempfile
import os
from pathlib import Path

import dashscope
from dashscope.common.constants import FilePurpose
from http import HTTPStatus

from voice_interaction.events import SpeechSegment, Transcript


class DashScopeAsrProvider:
    """ASR via Alibaba Cloud DashScope Fun-ASR realtime API."""

    def __init__(
        self,
        api_key: str,
        model: str = "fun-asr-realtime",
        language_hints: Optional[list[str]] = None,
    ):
        self._api_key = api_key
        self._model = model
        self._language_hints = language_hints or ["zh", "en"]

    async def transcribe(self, speech: SpeechSegment) -> Transcript:
        import asyncio

        # 1. 将 float32 numpy 音频写入临时 WAV 文件
        # DashScope Files.upload 需要文件路径，不支持裸 bytes
        with tempfile.NamedTemporaryFile(
            suffix=".wav", delete=False
        ) as tmp:
            wav_path = tmp.name
            sf.write(wav_path, speech.samples, speech.sample_rate)

        try:
            # 2. 上传到 DashScope 文件服务
            result = await asyncio.to_thread(
                dashscope.Files.upload,
                file_path=wav_path,
                purpose=FilePurpose.assistants,
            )
            if result.status_code != HTTPStatus.OK:
                raise RuntimeError(
                    f"DashScope file upload failed: {result.message}"
                )
            file_id = result.output["uploaded_files"][0]["file_id"]

            # 3. 获取文件 URL
            file_res = await asyncio.to_thread(
                dashscope.Files.get, file_id
            )
            if file_res.status_code != HTTPStatus.OK:
                raise RuntimeError(
                    f"DashScope file get failed: {file_res.message}"
                )
            file_url = file_res.output["url"]

            # 4. 提交异步识别任务
            task_response = await asyncio.to_thread(
                dashscope.audio.asr.Transcription.async_call,
                model=self._model,
                file_urls=[file_url],
                language_hints=self._language_hints,
            )
            if task_response.status_code != HTTPStatus.OK:
                raise RuntimeError(
                    f"DashScope ASR task failed: {task_response.message}"
                )

            # 5. 等待识别完成
            transcribe_response = await asyncio.to_thread(
                dashscope.audio.asr.Transcription.wait,
                task=task_response.output.task_id,
            )
            if transcribe_response.status_code != HTTPStatus.OK:
                raise RuntimeError(
                    f"DashScope ASR wait failed: {transcribe_response.message}"
                )

            # 6. 获取识别文本
            import httpx
            transcription_url = transcribe_response.output["results"][0][
                "transcription_url"
            ]
            async with httpx.AsyncClient() as client:
                resp = await client.get(transcription_url)
                resp.raise_for_status()
                data = resp.json()

            text = data["transcripts"][0]["text"].strip()

        finally:
            os.unlink(wav_path)

        return Transcript(
            turn_id=speech.turn_id,
            text=text,
            language="zh",
            language_probability=None,
            completed_ns=time.monotonic_ns(),
        )
```

**提醒**：
- `dashscope.Files.upload()` 需要文件路径，所以必须先把 numpy 写入临时 WAV 文件。用 `tempfile.NamedTemporaryFile`，处理完清理
- `dashscope` SDK 的调用是同步阻塞的，全部用 `asyncio.to_thread()` 卸载
- API key 通过 `dashscope.api_key` 或参数传入，建议在 `__init__` 中 `dashscope.api_key = api_key`
- 延迟大头在 `Transcription.wait()`（轮询等待），预计 100-300ms

**`src/voice_interaction/asr/__init__.py`**：导出 `DashScopeAsrProvider`，保留 `FasterWhisperAsr` 作为本地离线 fallback。

**`src/voice_interaction/config.py`**：

```python
# ASR
asr_provider: str = "dashscope"        # "dashscope" | "faster_whisper"
asr_dashscope_api_key: str = ""        # DashScope API key，默认复用 llm_api_key
asr_dashscope_model: str = "fun-asr-realtime"
asr_language: str = "zh"

# 仅 faster_whisper 使用（保留）
asr_model: str = "base"
asr_device: str = "cpu"
asr_compute_type: str = "int8"
asr_download_root: Path = Path("models/faster-whisper")
hf_home: Path = Path("models/huggingface")
```

**`src/voice_interaction/cli.py` — `build_pipeline()`**：

```python
if settings.asr_provider == "dashscope":
    api_key = settings.asr_dashscope_api_key or settings.llm_api_key
    asr = DashScopeAsrProvider(
        api_key=api_key,
        model=settings.asr_dashscope_model,
    )
else:
    asr = FasterWhisperAsr(...)
```

`pyproject.toml` 新增依赖：

```toml
"dashscope>=1.22",
"httpx>=0.27",
```

---

### 2.3 TTS：Sherpa-ONNX VITS（新文件）

**依赖**：`sherpa-onnx`（PyPI: `sherpa-onnx>=1.10`）。

**模型**：官方 `vits-icefall-zh-aishell3` 中文 VITS 包；模型文件约 30MB，完整规则包约 215MB，运行时由 CPU 推理。

**新文件：`src/voice_interaction/tts/sherpa_onnx_provider.py`**

```python
import time
from typing import Optional

import numpy as np
import sherpa_onnx

from voice_interaction.events import AudioBuffer


class SherpaOnnxTts:
    """Local TTS using sherpa-onnx VITS model (~22MB INT8)."""

    def __init__(
        self,
        model_path: str,
        tokens_path: str,
        lexicon_path: str | None = None,
        data_dir: str = "",
        num_threads: int = 2,
        speed: float = 1.0,
    ):
        self._model_path = model_path
        self._tokens_path = tokens_path
        self._lexicon_path = lexicon_path or ""
        self._data_dir = data_dir
        self._num_threads = num_threads
        self._speed = speed
        self._tts: Optional[sherpa_onnx.OfflineTts] = None

    def _get_tts(self) -> sherpa_onnx.OfflineTts:
        if self._tts is None:
            config = sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(
                    vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                        model=self._model_path,
                        lexicon=self._lexicon_path,
                        tokens=self._tokens_path,
                        data_dir=self._data_dir,
                    ),
                    num_threads=self._num_threads,
                ),
                speed=self._speed,
            )
            self._tts = sherpa_onnx.OfflineTts(config)
        return self._tts

    async def synthesize(self, turn_id: str, text: str) -> AudioBuffer:
        if not text.strip():
            return AudioBuffer(
                turn_id=turn_id,
                samples=np.array([], dtype=np.float32),
                sample_rate=22050,
                generated_ns=time.monotonic_ns(),
            )

        import asyncio
        tts = await asyncio.to_thread(self._get_tts)
        result = await asyncio.to_thread(
            tts.generate,
            text,
            sid=self._speaker_id,
            speed=self._speed,
        )

        return AudioBuffer(
            turn_id=turn_id,
            samples=result.samples.astype(np.float32),
            sample_rate=result.sample_rate,
            generated_ns=time.monotonic_ns(),
        )
```

**`src/voice_interaction/config.py`**：

```python
# TTS
tts_provider: str = "sherpa_onnx"
tts_sherpa_model: Path = Path(
    "models/sherpa/vits-icefall-zh-aishell3/model.onnx"
)
tts_sherpa_tokens: Path = Path(
    "models/sherpa/vits-icefall-zh-aishell3/tokens.txt"
)
tts_sherpa_lexicon: Path = Path(
    "models/sherpa/vits-icefall-zh-aishell3/lexicon.txt"
)
tts_sherpa_data_dir: Path | None = None
tts_sherpa_num_threads: int = Field(default=2, ge=1, le=8)
tts_sherpa_speed: float = Field(default=1.0, ge=0.5, le=2.0)
tts_sherpa_speaker_id: int = Field(default=10, ge=0)
```

**`src/voice_interaction/cli.py` — `build_pipeline()`**：

```python
if settings.tts_provider == "sherpa_onnx":
    tts = SherpaOnnxTts(
        model_path=str(settings.tts_sherpa_model),
        tokens_path=str(settings.tts_sherpa_tokens),
        data_dir=str(settings.tts_sherpa_data_dir),
        num_threads=settings.tts_sherpa_num_threads,
        speed=settings.tts_sherpa_speed,
        speaker_id=settings.tts_sherpa_speaker_id,
    )
```

`pyproject.toml` 新增依赖：

```toml
"sherpa-onnx>=1.10",
```

---

### 2.4 LLM：保持不变

`OpenAICompatibleLLM` 已经是云端 OpenAI 兼容 API。`LlmProvider` 协议不变。不作任何改动。

---

## 三、Pipeline 调参

`src/voice_interaction/config.py`：

```python
max_reply_chunk_chars: int = Field(default=16, ge=12, le=120)  # 48 → 16
```

`vad_end_silence_ms` 和 `max_reply_chunk_chars` 的两个数值改动是仅有的 pipeline 层变更。`orchestration/pipeline.py` 结构不变。

---

## 四、模型文件准备

`models/sherpa/vits-icefall-zh-aishell3/` 目录下放置官方中文 VITS 模型包：

```
models/sherpa/vits-icefall-zh-aishell3/
├── model.onnx        # VITS 中文模型
├── tokens.txt        # 音素映射
├── lexicon.txt       # 中文词典
├── date.fst           # 日期规则
├── number.fst         # 数字规则
├── phone.fst          # 音素规则
├── new_heteronym.fst
├── rule.far
└── speakers.txt
```

从 [Sherpa-ONNX tts-models release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models) 下载 `vits-icefall-zh-aishell3.tar.bz2`，解压到上述目录。当前 provider 使用 `lexicon.txt`，因此不需要旧模型包中的 `phontab`、`phondata` 等目录文件。

---

## 五、文件变更总览

### 新增

| 文件 | 内容 |
|---|---|
| `src/voice_interaction/asr/dashscope_asr_provider.py` | DashScope Fun-ASR realtime ASR |
| `src/voice_interaction/tts/sherpa_onnx_provider.py` | 本地 Sherpa-ONNX VITS TTS |

### 修改

| 文件 | 变更 |
|---|---|
| `src/voice_interaction/config.py` | `asr_provider`、`asr_dashscope_*`、`tts_provider`、`tts_sherpa_*`；`vad_end_silence_ms` 300→200；`max_reply_chunk_chars` 48→16 |
| `src/voice_interaction/asr/__init__.py` | 导出 `DashScopeAsrProvider` |
| `src/voice_interaction/tts/__init__.py` | 导出 `SherpaOnnxTts` |
| `src/voice_interaction/cli.py` | `build_pipeline()` 按 `asr_provider` / `tts_provider` 分支 |
| `pyproject.toml` | 新增 `dashscope>=1.22`、`sherpa-onnx>=1.10`、`httpx>=0.27` |
| `.env.example` | 新增配置项 |

### 不改

| 文件 | 原因 |
|---|---|
| `asr/base.py`、`tts/base.py` | 协议不变 |
| `events.py`、`metrics.py` | 数据结构不变 |
| `vad/webrtc_endpoint.py` | 只调参数 |
| `audio/capture.py`、`audio/playback.py` | 音频 I/O 不变 |
| `llm/openai_compatible.py` | 无需改动 |
| `orchestration/pipeline.py`、`text/sentence_chunker.py` | 只调默认参数 |

---

## 六、预期延迟

| 阶段 | 当前 | 目标 |
|---|---|---|
| VAD endpoint | 329ms | ~200ms |
| DashScope 文件上传 + ASR 识别 | 359ms（本地 faster-whisper） | ~200ms |
| LLM 首 token | 359ms | ~350ms |
| 文本到达 + TTS 首音频 | 2157ms（Piper 子进程） | ~200ms（VITS INT8） |
| **EOU→首声** | **3204ms** | **~950ms** |

---

## 七、风险

| 风险 | 缓解 |
|---|---|
| DashScope `Transcription.wait()` 轮询延迟不稳 | 测试几次取 p95，如果 >300ms 考虑自部署 SenseVoice 服务（FunASR + 简单 HTTP 封装，省掉文件上传和轮询） |
| Sherpa-ONNX 中文模型下载困难 | 预置到 `models/sherpa/` 目录 |
| 16 字符 chunk 影响断句自然度 | SentenceChunker 在标点处断，可按需调回 24 |

---

## 八、低延迟执行决策更新

实测 `Files.upload → Transcription.async_call → Transcription.wait` 会受到 DashScope 批量任务轮询间隔影响，短语音的 ASR 延迟可能达到 3-6 秒，不满足首声延迟目标。因此运行实现改用 DashScope `Recognition` 接口：

```text
VAD 完成 → 写入临时 WAV → Recognition.call → 解析最终句子
```

由于 `sensevoice-v1` 已于 2026-03-09 下线，当前最终实现使用官方推荐方向中的 `fun-asr-realtime`。该模型已通过当前 DashScope `Recognition` 接口实测可用；`fun-asr`、`fun-asr-mtl` 和 `qwen3-asr-flash` 这类不带 realtime 后缀的模型名不能直接用于本接口。实现仍然不在板端下载 ASR 模型，同时移除了文件上传和异步任务轮询的固定等待。当前 `AsrProvider` 协议保持不变；后续如果需要“用户还没说完就返回 partial transcript”，再把麦克风帧流接入 Recognition 的 `start/send_audio/stop` 接口。
