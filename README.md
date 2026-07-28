# Voice Interaction MVP

这是一个可测量的级联式语音交互 MVP，目标链路为：

```text
麦克风 → VAD → 本地 ASR → 云端流式 LLM → 本地 TTS → 扬声器
```

当前仓库处于项目骨架阶段：这里的配置和说明为后续组件接入预留接口，**不表示 Piper 模型或下载脚本已经实现或已经下载**。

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

当后续任务提供并实现下载脚本后，可使用下面的命令准备中文 Piper 模型：

```powershell
.\scripts\download_piper_zh.ps1
```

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
voice-mvp --turns 1
```

`voice-mvp --list-devices` prints the available input/output devices as JSON
and does not require an LLM key. `voice-mvp --turns 1` listens until WebRTC VAD
finds one completed speech segment, then runs ASR, LLM, TTS, and playback.

模型文件、`.env`、日志和虚拟环境均为本地运行产物，不应提交到版本控制中。
