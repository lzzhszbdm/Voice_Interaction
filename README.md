# Voice Interaction MVP

这是一个可测量的级联式语音交互 MVP，目标链路为：

```text
麦克风 → VAD → 本地 ASR → 云端流式 LLM → 本地 TTS → 扬声器
```

当前实现包含 WebRTC VAD、faster-whisper 本地 ASR、OpenAI-compatible 云端 LLM、Piper 中文 TTS 和真实音频设备 I/O。

## Windows 环境准备

请使用 Python 3.12 创建独立环境；不要用系统中其他版本的 Python 替代：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## 本地配置与模型准备

复制示例配置后，在 `.env` 中填写云端 LLM 的 API Key，以及需要时的音频设备编号：

```powershell
Copy-Item .env.example .env
notepad .env
```

Piper 中文模型放在 `models/piper`。faster-whisper 会在首次 ASR 时将模型下载到
`models/faster-whisper`；Hugging Face 元数据与缓存放在 `models/huggingface`。

## Run the MVP

Copy the example environment file, then set `VOICE_LLM_API_KEY` in `.env`.
On the first turn, faster-whisper downloads the configured ASR model to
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
