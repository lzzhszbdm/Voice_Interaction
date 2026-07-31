# 云端语音链路延迟优化实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 ASR、LLM、TTS 继续使用云端 API 的前提下，优化本地音频采集、连接管理、流式编排、TTS 首包播放和延迟观测，将“用户说完到真正首声”的 P50 从当前约 2860 ms 降到 1200～1600 ms，并明确每项优化的收益边界。

**Architecture:** 保留本地 WebRTC VAD、音频 I/O 和 Provider 抽象，把当前“ASR 完成后再启动 LLM、LLM 分句后等待整段 TTS 再播放”的串行链路改为带有界队列的流式管线。云端 ASR 负责实时或准实时识别，云端 LLM 继续返回文本流，云端 TTS 返回音频块后立即进入本地播放队列；每个 turn 使用 `turn_id`、取消信号和背压保证不会串音或无限积压。

**Tech Stack:** Python 3.12、`asyncio`、DashScope ASR/CosyVoice SDK、OpenAI-compatible LLM、`sounddevice`、NumPy、现有 `pytest`/`pytest-asyncio` 测试体系。

---

## 1. 当前基线与结论

当前一次测量为：

```text
VAD 收尾       203 ms
ASR          1079 ms
LLM 首 token   703 ms
首 TTS        875 ms
播放交接         0 ms
总计          2860 ms
```

四项耗时正好相加，说明当前关键路径基本是串行的：

```text
VAD endpoint
  -> 等待完整 ASR
  -> 等待 LLM 首 token
  -> 等待 TTS 方法返回
  -> 调用完整音频播放
```

### 1.1 现有代码造成的本地等待

| 位置 | 当前行为 | 影响 |
|---|---|---|
| `src/voice_interaction/asr/dashscope_asr_provider.py` | 将完整 `SpeechSegment` 写入临时 WAV，然后调用一次 `Recognition.call()` | 用户说完后才开始上传和识别；当前适配器不是实时 ASR 数据通道 |
| `src/voice_interaction/orchestration/pipeline.py` | `await self._asr.transcribe()` 完成后才创建 LLM 流 | ASR 与 LLM 无法重叠 |
| `src/voice_interaction/tts/dashscope_cosyvoice_provider.py` | 请求 `stream=True`，但把所有 `audio_data` 累积到 `bytearray` 后才返回 `AudioBuffer` | 云端已经产生的首个音频块没有被立即播放 |
| `src/voice_interaction/orchestration/pipeline.py` | 每个句子的 TTS 和完整播放都在 LLM `async for` 内顺序 `await` | TTS 和后续 LLM token、后续 TTS 无法并行 |
| `src/voice_interaction/metrics.py` / `pipeline.py` | `tts_first_chunk_ns` 在完整 `synthesize()` 返回后才记录；`playback_started_ns` 在调用播放前记录 | 当前“首 TTS”和“播放交接”不是实际网络首包、首 PCM 或扬声器首声 |

### 1.2 关键判断

云端 API 不等于本地没有优化空间。当前最有价值的本地优化不是把云端模型搬回本地，而是：

1. 不要在本地等待整段结果后才进入下一阶段。
2. 不要丢掉云端流式响应的首包。
3. 不要每轮重复创建可以复用的客户端、连接和线程资源。
4. 把“调用函数返回”与“首个可播放音频实际到达”分开测量。
5. 只有在流式 API、区域和连接都已经合理后，才评估本地 ASR/TTS 是否更快。

## 2. 本地优化空间与可能收益

以下收益是工程估算，不是云服务 SLA。实施时必须用同一批语音样本测 P50/P95，并同时记录识别准确率、回答完整率和音质。

| 优化项 | 是否依赖云端能力 | 预计收益 | 实施难度 | 优先级 |
|---|---|---:|---:|---:|
| 修正延迟测量口径 | 否 | 发现 100～500 ms 的隐藏等待 | 低 | P0 |
| CosyVoice 音频首块立即入播放队列 | 云端需要返回流式音频 | 300～700 ms | 中 | P0 |
| LLM 文本与 TTS 音频并行 | LLM、TTS 都需要流式 | 300～800 ms | 中高 | P0 |
| ASR 长连接和实时分片上传 | ASR 需要流式会话 | 300～900 ms | 高 | P0 |
| 去除临时 WAV、复用连接和客户端 | 否/部分依赖 SDK | 50～250 ms | 低中 | P1 |
| 音频分片、队列和线程调度优化 | 否 | 20～150 ms | 低中 | P1 |
| LLM Prompt、模型、请求配置优化 | 依赖云端模型 | 100～350 ms | 低中 | P1 |
| VAD endpoint 调优 | 否 | 30～100 ms | 低 | P2 |
| 本地 TTS fallback | 否 | 可能降低首声 200～700 ms | 中 | P2/A-B |
| 本地 ASR fallback | 否 | 高度依赖 GPU/CPU 和模型 | 中高 | P2/A-B |
| 本地 LLM | 否 | 不建议作为首轮优化 | 高 | P3 |

## 3. 目标和验收口径

### 3.1 延迟目标

第一阶段不要求一次达到理想值，按以下目标逐步验收：

| 阶段 | 目标 | 说明 |
|---|---:|---|
| 当前基线 | 2860 ms | 当前单次数据；正式基线需要重新采集样本集 |
| P0 观测修正 | 能准确得到真实首包/首声 | 不以旧的 `tts_first_chunk` 数值作为结论 |
| P1 流式 TTS | P50 低于 2000 ms | 先验证本地不再等待完整 TTS |
| P2 并行编排 | P50 1200～1600 ms | ASR、LLM、TTS 在关键路径上尽量重叠 |
| 优化上限探索 | P50 800～1200 ms | 需要云端实时 ASR、稳定 interim transcript 和低延迟 TTS |

### 3.2 正确性目标

- ASR 识别准确率相对当前基线下降不超过 1 个百分点。
- LLM 回复内容与当前模型、Prompt 的离线回归结果一致。
- TTS 不出现截断、重复、乱序、跨 turn 串音。
- 用户打断或取消时，当前播放在 150 ms 内停止，不继续播放旧回答。
- 任何云端超时或断流都能写入完整错误指标，不阻塞下一轮对话。
- 单轮内存不会随回答长度无限增长；音频队列必须有界。

## 4. 实施原则

### 4.1 先测量，再改变服务配置

每次实验只改变一个主要变量，并记录：

```text
provider、model、voice、region、网络环境、样本 ID、turn_id、配置快照
```

至少采集 30 个短句、30 个普通句、10 个长句，分别计算 P50、P90、P95、最大值和失败率。单次 2860 ms 只能作为现象，不足以作为性能结论。

### 4.2 优先改关键路径，不追求所有阶段同时最优

VAD 只占约 7%，即使从 203 ms 降到 100 ms，也只能节省约 100 ms。ASR 和 TTS 合计占约 68%，应先处理 ASR 的结束等待和 TTS 的首块播放。

### 4.3 质量保护

降低 VAD 静音阈值、使用 ASR interim 结果和更短 TTS 文本块都会增加误切、修订和语音不自然的风险。所有延迟实验必须同时保存转写文本、最终文本和音频试听样本。

## 5. 文件变更地图

### 新增

- `tests/test_latency_pipeline.py`：验证首包时间戳、队列并发、取消和背压。
- `tests/test_streaming_tts.py`：验证 TTS 音频块按到达顺序交给播放。
- `tests/test_asr_session.py`：验证实时 ASR 会话发送音频帧、结束会话和 final transcript。
- `scripts/summarize_latency.py`：按 provider、配置和样本类型输出 P50/P90/P95。

### 修改

- `src/voice_interaction/events.py`：补充 ASR interim、TTS 音频块和播放状态所需事件字段。
- `src/voice_interaction/metrics.py`：增加真实阶段时间戳、失败阶段和服务元数据。
- `src/voice_interaction/asr/base.py`：保留一次性 `transcribe()` fallback，同时增加可选实时会话接口。
- `src/voice_interaction/asr/dashscope_asr_provider.py`：移除主路径的临时 WAV 等待，接入长连接/分片会话；若 SDK 不支持该模式，明确记录为能力限制。
- `src/voice_interaction/llm/openai_compatible.py`：复用客户端，补充请求开始、首 token、结束和取消的观测信息。
- `src/voice_interaction/tts/base.py`：增加流式音频块接口，保留完整 `synthesize()` 作为兼容 fallback。
- `src/voice_interaction/tts/dashscope_cosyvoice_provider.py`：按云端响应逐块解码并 yield，不再把整段音频累积后才返回。
- `src/voice_interaction/text/sentence_chunker.py`：增加首段低延迟策略和后续自然分句策略，避免每个 token 请求 TTS。
- `src/voice_interaction/audio/playback.py`：增加有界播放队列、持续输出流、停止和清空队列能力。
- `src/voice_interaction/orchestration/pipeline.py`：将 LLM、TTS 和播放拆成有界异步阶段，增加取消、背压和 turn 隔离。
- `src/voice_interaction/config.py`：增加分片大小、队列大小、连接复用、首段文本阈值和超时配置。
- `src/voice_interaction/cli.py`：展示新的阶段耗时，并在退出时关闭 ASR/TTS/LLM 客户端和播放设备。
- `tests/test_pipeline.py`、`tests/test_metrics.py`、`tests/test_sentence_chunker.py`、`tests/test_playback.py`：更新现有串行行为的测试契约。
- `.env.example`：记录新的低延迟配置项，但不写入真实密钥。

## 6. 分阶段实施任务

### Task 1: 建立真实延迟基线

**Files:**
- Modify: `src/voice_interaction/metrics.py`
- Modify: `src/voice_interaction/orchestration/pipeline.py`
- Modify: `src/voice_interaction/cli.py`
- Create: `scripts/summarize_latency.py`
- Create: `tests/test_latency_pipeline.py`

- [ ] **Step 1: 补充阶段时间戳**

至少记录以下事件：

```text
last_voice
endpoint_detected
asr_request_start
asr_first_interim
asr_final
llm_request_start
llm_first_token
tts_request_start
tts_first_byte
tts_first_audio_frame
playback_queue_first_write
playback_device_started
playback_stopped
turn_completed
```

所有时间使用同一个 `monotonic_ns` 来源。云端返回对象中的服务端时间只能作为附加字段，不能和本地单调时钟直接相减。

- [ ] **Step 2: 修正指标名称和计算**

将当前 `tts_first_chunk_ns` 改成真实含义明确的字段。若暂时无法取得云端首字节，记录 `tts_complete_ns`，不要把完整请求完成时间命名为首块时间。

将“首声”拆为两个指标：

```text
last_voice -> playback_queue_first_write
last_voice -> playback_device_started
```

前者衡量软件关键路径，后者衡量本地音频设备启动。当前 `playback_started_ns` 在调用播放前记录，不能继续作为真实播放启动的唯一指标。

- [ ] **Step 3: 添加离线 summary 脚本**

脚本读取 JSONL，按 `asr_provider`、`tts_provider`、模型和实验标签分组输出 P50/P90/P95、失败率和每个阶段的耗时。没有有效样本时以非零状态退出，避免把空结果误认为性能提升。

- [ ] **Step 4: 编写 Fake Provider 测试**

用可控异步迭代器产生带固定间隔的 ASR interim、LLM token 和 TTS 音频块，验证指标时间顺序和阶段差值。测试必须覆盖空文本、provider 异常、turn_id 不一致和中途取消。

- [ ] **Step 5: 采集当前基线**

运行同一批样本至少 70 个 turn，保存原始 JSONL、配置快照和 provider 信息。验收标准是能解释当前 2860 ms 中每一项的真实起止点，而不是只输出一个总数。

### Task 2: 先做不改变云端模型的本地低风险优化

**Files:**
- Modify: `src/voice_interaction/llm/openai_compatible.py`
- Modify: `src/voice_interaction/asr/dashscope_asr_provider.py`
- Modify: `src/voice_interaction/tts/dashscope_cosyvoice_provider.py`
- Modify: `src/voice_interaction/cli.py`
- Modify: `src/voice_interaction/config.py`
- Modify: `.env.example`
- Test: `tests/test_asr_provider.py`, `tests/test_llm_provider.py`, `tests/test_tts_provider.py`

- [ ] **Step 1: 复用长期客户端和连接**

LLM 客户端当前在 `build_pipeline()` 创建一次，应保持这个生命周期。ASR 和 TTS 也应在 pipeline 生命周期内创建可复用的客户端或会话；每轮只创建请求/stream，不重新初始化 SDK、HTTP 连接或线程池。

- [ ] **Step 2: 消除主路径的临时文件等待**

对 ASR 做 A/B：

```text
A: 当前完整 SpeechSegment -> 临时 WAV -> Recognition.call
B: 直接发送 PCM/厂商要求的内存数据，或进入实时 session
```

如果 SDK 的该接口必须接收文件，保留一次性 fallback，但把它标记为 `batch_asr`，不要把它误称为 realtime；同时把文件编码、写盘和请求时间分别记录。

- [ ] **Step 3: 固定音频格式并减少无意义转换**

采集端继续使用 16 kHz、单声道、20 ms 帧。ASR 需要 PCM 时，尽量只在边界处转换一次，避免每个阶段反复 float32、PCM16、WAV 编解码。验证采集线程没有 overflow，异步队列没有积压。

- [ ] **Step 4: 为每个云请求设置独立超时**

将连接超时、首字节超时、流中断超时和总请求超时分开记录。首声路径不能因为 TTS 无限等待而卡住下一轮；异常必须取消该 turn 的剩余任务并写入失败阶段。

- [ ] **Step 5: 验收低风险改动**

在不改变模型、Prompt、voice 和 VAD 参数的情况下，若 P50 没有下降，也要通过阶段指标说明是网络/云端能力限制还是本地等待。该任务不以“单次总耗时变小”作为唯一验收条件。

### Task 3: 改造云端 TTS 为首块即播

**Files:**
- Modify: `src/voice_interaction/tts/base.py`
- Modify: `src/voice_interaction/tts/dashscope_cosyvoice_provider.py`
- Modify: `src/voice_interaction/audio/playback.py`
- Modify: `src/voice_interaction/orchestration/pipeline.py`
- Modify: `src/voice_interaction/events.py`
- Create: `tests/test_streaming_tts.py`
- Modify: `tests/test_tts_provider.py`, `tests/test_playback.py`

- [ ] **Step 1: 定义流式音频块契约**

增加一个异步接口，语义为“收到一个可播放音频块就返回一个 `AudioBuffer`”，而不是等整段文本结束。每个块必须带 `turn_id`、采样率、序号或可验证的顺序信息和生成时间。

完整 `synthesize()` 保留为 fallback，供 Piper、Sherpa-ONNX、Edge TTS 或不支持流式的云接口使用。

- [ ] **Step 2: 保留 CosyVoice 流响应的边界**

在 `DashScopeCosyVoiceTts` 中逐个消费 `audio_data`，将 PCM16 字节转换为有限长度的 `float32` 音频块并 yield。不能等待 `audio_url` 或最终 SSE 事件；必须忽略重复完整音频的 final 事件，避免重复播放。

- [ ] **Step 3: 实现持续播放队列**

`Playback` 增加有界队列和持续输出流：

```text
TTS audio chunk -> queue(maxsize=N) -> sounddevice output callback
```

播放线程只消费队列，不为每个音频块调用一次 `sounddevice.play()`。队列首次收到有效音频时记录 `playback_queue_first_write_ns`，设备 callback 真正取到首帧时记录 `playback_device_started_ns`。

- [ ] **Step 4: 实现取消和清空**

当 turn 失败、用户打断或开始新 turn 时，取消 TTS stream、清空播放队列并停止旧音频。取消操作必须幂等，不能因为云端 stream 已结束而再次向队列写入音频。

- [ ] **Step 5: 编写顺序和首块测试**

测试使用三个固定音频块，验证：首块到达就触发播放、播放顺序为 1/2/3、队列满时产生背压、取消后不会播放剩余块、不同 `turn_id` 的音频会被拒绝。

### Task 4: 让 LLM、TTS 和播放形成并行流水线

**Files:**
- Modify: `src/voice_interaction/orchestration/pipeline.py`
- Modify: `src/voice_interaction/text/sentence_chunker.py`
- Modify: `src/voice_interaction/config.py`
- Modify: `.env.example`
- Modify: `tests/test_pipeline.py`, `tests/test_sentence_chunker.py`

- [ ] **Step 1: 拆分三个有界异步阶段**

使用明确的队列和任务生命周期：

```text
LLM text stream -> text_queue -> TTS worker -> audio_queue -> playback worker
```

队列必须有最大长度。LLM 不得无限制地产生文本，TTS 速度跟不上时通过队列背压控制内存和 API 请求速度。

- [ ] **Step 2: 设计中文首段分块策略**

首段优先在自然标点发送；没有标点时，在配置的最小字符数和最大等待时间满足其一时发送。后续块优先按句号、问号、感叹号和逗号分割。不要把每个 LLM token 单独发给 TTS，也不要等完整答案结束。

建议初始配置：

```dotenv
VOICE_FIRST_TTS_MIN_CHARS=8
VOICE_FIRST_TTS_MAX_CHARS=20
VOICE_FIRST_TTS_MAX_WAIT_MS=180
VOICE_MAX_REPLY_CHUNK_CHARS=24
VOICE_TTS_QUEUE_SIZE=3
VOICE_AUDIO_QUEUE_SIZE=8
```

实际名称以 `Settings` 字段为准，所有配置都必须有范围校验。

- [ ] **Step 3: 管理任务完成、异常和取消**

LLM 结束后关闭文本队列；TTS 结束后关闭音频队列；任意阶段异常时取消同一 turn 的其他任务并等待清理。必须使用 `try/finally` 关闭 async generator、HTTP stream 和播放资源。

- [ ] **Step 4: 防止回答顺序错乱**

第一版保持同一 turn 内的 TTS 文本块串行合成，允许 TTS 与 LLM 并行，但不同时发起多个 TTS 请求，除非云端接口和播放顺序有明确保证。这样能控制成本和乱序风险。

- [ ] **Step 5: 编写并发测试**

使用可控 Fake LLM、Fake TTS 和 Fake Playback，验证：LLM 产生第二段文本时第一段 TTS 已经在合成；首段音频到达时 LLM 仍可继续输出；慢 TTS 会触发背压；失败和取消不会遗留后台 task。

### Task 5: 将 ASR 从“完整段识别”升级为实时会话

**Files:**
- Modify: `src/voice_interaction/asr/base.py`
- Modify: `src/voice_interaction/asr/dashscope_asr_provider.py`
- Modify: `src/voice_interaction/events.py`
- Modify: `src/voice_interaction/orchestration/pipeline.py`
- Modify: `src/voice_interaction/cli.py`
- Modify: `src/voice_interaction/config.py`
- Create: `tests/test_asr_session.py`
- Modify: `tests/test_asr_provider.py`

- [ ] **Step 1: 定义可选实时 ASR 会话**

增加与厂商无关的会话生命周期：

```text
start_session(turn_id)
send_audio(frame)
receive interim/final transcript
finish_session()
cancel_session()
```

一次性 `transcribe(speech)` 继续存在，作为云端不支持实时会话时的 fallback。

- [ ] **Step 2: 在本地采集阶段持续发送音频**

VAD 继续决定 turn 的开始和结束，但 ASR session 在检测到 speech start 后就开始发送音频帧，不再等 `SpeechSegment` 拼接完成。最后一个语音帧和 endpoint 后的少量尾部帧必须按照云端协议发送完毕，再发送 finish。

- [ ] **Step 3: 记录 interim transcript 但保护稳定性**

记录 `asr_first_interim_ns`、最近稳定文本和 final 文本。第一版不要直接用任意 interim 文本触发 LLM；只有在云端标记为 stable、或文本在连续若干次结果中未改变时，才允许做提前准备。

- [ ] **Step 4: 处理文本修订**

如果 interim 文本发生修订，必须取消尚未真正开始播放的预取任务，并以 final transcript 重新发起 LLM。已经播放的音频不能回滚，因此过早触发 LLM 只适合低风险意图，不能默认应用于所有句子。

- [ ] **Step 5: 验收云端能力限制**

如果当前 DashScope SDK 或账号接口不提供可用的实时 session，就不要伪造实时指标。保留 batch fallback，并在实验报告中明确：ASR 的停止后等待是云端接口能力限制；此时继续优化连接复用、音频上传和本地 TTS/编排，不把时间浪费在 VAD 微调上。

### Task 6: 做云端区域、连接和模型配置 A/B

**Files:**
- Modify: `src/voice_interaction/config.py`
- Modify: `.env.example`
- Modify: `scripts/summarize_latency.py`
- Modify: `src/voice_interaction/cli.py`
- Modify: provider implementations as required by the selected SDK

- [ ] **Step 1: 为每个服务记录网络阶段**

分别记录 DNS、TCP/TLS、请求发送、首字节和流结束时间。优先使用长连接；如果 SDK 不允许查看底层连接阶段，至少记录请求总耗时和首字节耗时。

- [ ] **Step 2: 固定部署区域**

检查本机到编排进程、编排进程到 ASR/LLM/TTS 的区域和 RTT。尽量让调用方与云服务在同一区域；不要默认认为三个服务因为来自同一个厂商就一定共享同一个网络路径。

- [ ] **Step 3: A/B LLM 请求配置**

在不改变业务语义的情况下比较：低延迟模型、精简历史、短 system prompt、较低最大输出长度、Prompt 缓存和流式开关。必须保存回答质量结果，不能只按 TTFT 选择模型。

- [ ] **Step 4: A/B TTS 配置**

比较 flash/低延迟模型、音色、采样率和首段文本长度。采样率从 24 kHz 降低可能减少数据量，但会影响音质；只有在设备和听感测试通过后才采用。

- [ ] **Step 5: A/B ASR endpoint 配置**

测试 150、200、300 ms 的本地尾静音和云端 endpoint 行为，记录误切率、短暂停顿误触发率和识别准确率。不能仅以平均延迟作为结论。

### Task 7: 评估本地 ASR/TTS 作为 A-B 或 fallback

**Files:**
- Existing providers: `src/voice_interaction/asr/faster_whisper_provider.py`, `src/voice_interaction/tts/sherpa_onnx_provider.py`, `src/voice_interaction/tts/piper_provider.py`, `src/voice_interaction/tts/edge_tts_provider.py`
- Modify: `src/voice_interaction/cli.py`, `src/voice_interaction/config.py`, `.env.example`
- Create: `scripts/benchmark_local_fallbacks.py`

- [ ] **Step 1: 预热后再测本地模型**

本地 ASR/TTS 必须在模型加载完成后测首声，单独记录冷启动时间。冷启动不能和 steady-state 延迟混在一起。

- [ ] **Step 2: 记录实时率和首块延迟**

对本地 ASR 记录音频时长与处理时长的比值；对本地 TTS 记录首个音频块耗时和持续生成速率。只有当生成速率持续快于播放速率并且首块更快时，本地 TTS 才有意义。

- [ ] **Step 3: 设计 fallback 条件**

可按网络错误、云端首字节超时或服务不可用切换本地 TTS/ASR。切换必须是 turn 级别的，不能在已经输出一部分回答后无序混用两个 TTS 音色。

- [ ] **Step 4: 保持云端为默认基线**

本地 ASR/TTS 是否更快取决于 CPU/GPU、模型大小和驱动。当前项目已经有 `faster-whisper`、Sherpa-ONNX、Piper 和 Edge TTS 选项，但不能因为“本地没有网络”就假设它们一定比云端快。

### Task 8: 端到端回归、灰度和最终报告

**Files:**
- Modify: `README.md`
- Modify: `docs/component-selection-plan.md` if provider decisions change
- Use: `scripts/summarize_latency.py`, `scripts/benchmark_local_fallbacks.py`
- Test: all tests under `tests/`

- [ ] **Step 1: 执行自动化测试**

```powershell
pytest -q
```

预期：现有单元测试和新增流式/并发/取消测试全部通过。

- [ ] **Step 2: 执行固定语音样本回归**

分别测试短句、长句、标点少的句子、带数字的句子、中文夹英文和用户中途停顿。每组至少 30 个 turn，并保存原始 JSONL。

- [ ] **Step 3: 比较四条链路**

至少比较：

```text
A: 当前云端 batch ASR + 当前串行 TTS
B: 云端 ASR + 流式 TTS
C: 云端实时 ASR + 流式 LLM/TTS
D: 本地 ASR/TTS fallback + 流式编排
```

- [ ] **Step 4: 以 P95 和失败率做上线判断**

建议上线门槛：P50 首声不超过 1500 ms、P95 不超过 2500 ms、失败率不高于当前基线、没有可复现的串音或截断。若只改善 P50 但 P95 变差，应先处理超时、连接和队列背压。

- [ ] **Step 5: 更新 README 和实验记录**

写清楚默认 provider、是否需要实时 ASR、流式 TTS 是否启用、各配置项的质量代价，以及本地 fallback 的硬件要求。

## 7. 不能仅靠本地解决的问题

以下情况即使本地代码写得很好，也不能完全消除：

1. 云端 ASR 只提供完整音频识别，不提供稳定 interim 或实时 session。停止说话后的最终识别等待仍然由云端服务决定。
2. 云端 TTS 只在完整文本提交后返回音频，无法获得真正的首块播放。
3. LLM 模型本身的排队、Prompt 处理和生成首 token 时间较高，本地只能减少网络和编排开销。
4. 云服务跨区域、拥塞或限流导致的 P95 抖动，本地只能通过区域选择、长连接、超时、重试和 fallback 缓解。
5. 用户实际听到的声音还受操作系统音频缓冲、声卡 callback 和设备驱动影响，程序调用 `play()` 的时间不等于扬声器出声时间。

## 8. 推荐执行顺序

```text
P0-1  修正指标，确认当前 875 ms 是否其实是完整 TTS
P0-2  CosyVoice 首块解码并进入持续播放队列
P0-3  LLM、TTS、播放改为带界限的异步流水线
P0-4  复用云端客户端和连接，移除不必要的临时文件等待
P1-1  检查 DashScope ASR 是否能真正使用 realtime session
P1-2  若支持，接入实时分片和稳定 interim transcript
P1-3  做区域、模型、Prompt、音色和分块大小 A/B
P2-1  调整 VAD endpoint 和中文首段缓冲
P2-2  测量本地 ASR/TTS 的 steady-state 与冷启动
P2-3  选择默认 provider 和 fallback 策略
```

## 9. Self-review

- **Spec coverage:** 已覆盖当前 2860 ms 基线、云端 API 前提、本地可优化空间、流式 ASR/LLM/TTS、连接复用、测量校准、本地 fallback、质量风险、测试和上线门槛。
- **Placeholder scan:** 未留下未完成标记或空泛的实施步骤；所有阶段都有目标文件、操作、指标或验收条件。
- **Type consistency:** 计划保留现有 `transcribe()` 和 `synthesize()` fallback，同时新增流式接口；`turn_id`、`AudioBuffer`、`TextDelta` 和 `TurnMetrics` 作为跨阶段契约继续使用。
- **Important assumption:** 计划假设当前本地代码版本与工作树中的 `pipeline.py`、DashScope ASR/TTS provider 和指标实现一致；如果云 SDK 实际暴露的 realtime API 名称不同，只替换 provider 内部适配，不改变上层队列和事件契约。

## 10. 预期交付结果

完成后应得到：

- 一份能区分 endpoint、ASR final、LLM 首 token、TTS 首字节、TTS 首 PCM、播放设备首帧的 JSONL 指标。
- 一个不会等待完整 TTS 音频才开始播放的流式本地播放路径。
- 一个 LLM、TTS、播放相互并行但受有界队列控制的 turn pipeline。
- 一个支持实时 ASR 时可启用、不支持时能明确降级到 batch 的 ASR 接口。
- 一套固定语音样本和脚本，可以比较云端当前链路、云端流式链路和本地 fallback。
- 一份基于 P50/P95、识别质量、音质和失败率的 provider 选择结论。

**Plan complete and saved to `docs/superpowers/plans/2026-07-31-cloud-voice-latency-optimization.md`. Two execution options:**

**1. Subagent-Driven (recommended)** - Dispatch a fresh subagent per task, review between tasks, fast iteration

**2. Inline Execution** - Execute tasks in this session using executing-plans, batch execution with checkpoints for review
