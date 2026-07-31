# Voice Interaction MVP

这是一个可测量的级联式语音交互 MVP，目标链路为：

```text
麦克风 → 板端 VAD → 云端 Fun-ASR realtime → 云端流式 LLM → 云端 CosyVoice TTS → 扬声器
```

当前实现包含板端 WebRTC VAD、可切换的阿里云 DashScope Fun-ASR realtime / faster-whisper ASR、OpenAI-compatible 云端 LLM、可切换的阿里云 CosyVoice / Sherpa-ONNX / Edge TTS / Piper 中文 TTS 和真实音频设备 I/O。默认把较大的模型能力放在云端，把 VAD 和音频 I/O 放在板端；Sherpa-ONNX、faster-whisper 和 Piper 只作为可选回退。

## Windows 环境准备

请使用 Python 3.12 创建独立环境；不要用系统中其他版本的 Python 替代：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"       # 主机开发环境
```

机器人板端部署不需要开发依赖，使用 `pip install -e .`。默认安装包含板端 VAD、音频 I/O、云端 Fun-ASR realtime、CosyVoice、LLM 和 Edge TTS 客户端；不会安装 faster-whisper 和 Piper 的本地回退依赖。如果需要在主机上测试离线 ASR/TTS 回退，再安装本地可选依赖：

```powershell
pip install -e ".[dev,local]"
```

## 本地配置与模型准备

复制示例配置后，在 `.env` 中填写云端 LLM 的 API Key，以及需要时的音频设备编号：

```powershell
Copy-Item .env.example .env
notepad .env
```

默认配置使用阿里云 DashScope Fun-ASR realtime API，不会在本地下载 ASR 模型；默认 TTS 使用阿里云 CosyVoice `cosyvoice-v3-flash` 的 `longxiaochun_v3` 音色。需要本地 ASR 时可以切回 faster-whisper，需要本地 TTS 时可以切到 Sherpa-ONNX，或切到 Edge TTS / Piper：

```dotenv
VOICE_ASR_PROVIDER=faster_whisper
VOICE_ASR_MODEL=base
VOICE_TTS_PROVIDER=edge_tts
```

CosyVoice 的 key 选择顺序为 `VOICE_TTS_COSYVOICE_API_KEY`、`VOICE_ASR_DASHSCOPE_API_KEY`、`VOICE_LLM_API_KEY`。通常直接复用 DashScope ASR key；如需单独配置 TTS 密钥，可在 `.env` 中填写：

```dotenv
VOICE_TTS_PROVIDER=cosyvoice
VOICE_TTS_COSYVOICE_API_KEY=
VOICE_TTS_COSYVOICE_MODEL=cosyvoice-v3-flash
VOICE_TTS_COSYVOICE_VOICE=longxiaochun_v3
VOICE_TTS_COSYVOICE_SAMPLE_RATE=24000
VOICE_TTS_COSYVOICE_WORKSPACE=
```

默认板端已配置官方 Sherpa-ONNX 中文 VITS 模型包：

```text
models/sherpa/
└── vits-icefall-zh-aishell3/
    ├── model.onnx
    ├── tokens.txt
    ├── lexicon.txt
    ├── date.fst
    ├── number.fst
    ├── phone.fst
    ├── new_heteronym.fst
    ├── rule.far
    └── speakers.txt
```

这些文件来自官方 `vits-icefall-zh-aishell3.tar.bz2` 模型包，当前 `.env` 已指向其中的 `model.onnx`、`tokens.txt` 和 `lexicon.txt`。只有选择本地回退时才需要准备其它模型：Piper 中文模型放在 `models/piper`。faster-whisper 的模型下载到
`models/faster-whisper`；Hugging Face 元数据与缓存放在 `models/huggingface`。

当前 Sherpa 使用 `VOICE_TTS_SHERPA_SPEAKER_ID=10`，对应模型中的 `SSB0073` 说话人。这个模型是多说话人 8 kHz VITS，可以通过该变量切换 `speakers.txt` 中的其它说话人编号。

## Run the MVP

Copy the example environment file, then set `VOICE_LLM_API_KEY` in `.env`.
The default DashScope Fun-ASR realtime provider sends completed speech to Alibaba Cloud over the Recognition endpoint and does not download an ASR model locally. `sensevoice-v1` was retired by Alibaba Cloud; the low-latency Recognition-compatible replacement used here is `fun-asr-realtime`. The default CosyVoice provider uses Alibaba Cloud's `cosyvoice-v3-flash` streaming PCM API. Sherpa-ONNX remains available as a local fallback with `VOICE_TTS_PROVIDER=sherpa_onnx`.
For the optional faster-whisper fallback, the model is downloaded on first use and stored in
`models/faster-whisper`; Hugging Face metadata and cache files are stored in
`models/huggingface`. Both paths can be changed with
`VOICE_ASR_DOWNLOAD_ROOT` and `VOICE_HF_HOME`. If `HF_HOME` is already set in
the shell, the application preserves that explicit setting.

```powershell
Copy-Item .env.example .env
notepad .env
voice-mvp --list-devices
voice-mvp
```

`voice-mvp --list-devices` prints the available input/output devices as JSON
and does not require an LLM key. `voice-mvp` starts a continuous dialogue and
only stops after `Ctrl+C`. Use `voice-mvp --turns 1` for a single-turn smoke
test. Each turn listens until WebRTC VAD finds one completed speech segment,
then runs ASR, LLM, TTS, and playback.

模型文件、`.env`、日志和虚拟环境均为本地运行产物，不应提交到版本控制中。
