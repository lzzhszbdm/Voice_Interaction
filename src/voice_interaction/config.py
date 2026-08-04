"""Typed runtime configuration for the voice interaction MVP."""

from pathlib import Path
from typing import Self

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration loaded from constructor values, environment variables, and ``.env``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="VOICE_",
        extra="ignore",
    )

    sample_rate: int = 16_000
    frame_ms: int = 20
    input_device: int | str | None = None
    output_device: int | str | None = None

    # WebRTC VAD settings
    vad_aggressiveness: int = Field(default=3, ge=0, le=3) # 灵敏程度
    vad_min_rms_db: float = Field(default=-40.0, ge=-80.0, le=0.0)
    vad_start_frames: int = Field(default=3, ge=1) # 连续多少帧被判断为语音后
    vad_end_silence_ms: int = Field(default=200, ge=100, le=1_500) # 连续多少毫秒被判断为静音后
    vad_pre_roll_ms: int = Field(default=200, ge=0, le=1_000) # 语音开始前的预留时间

    asr_provider: str = "dashscope"
    asr_realtime_enabled: bool = False
    asr_dashscope_api_key: str | None = None
    asr_dashscope_model: str = "fun-asr-realtime"
    asr_model: str = "base"
    asr_device: str = "cpu"
    asr_compute_type: str = "int8"
    asr_language: str | None = "zh"
    asr_workspace: str | None = None
    asr_download_root: Path = Path("models/faster-whisper")
    hf_home: Path = Path("models/huggingface")

    llm_api_key: str
    llm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_model: str = "qwen-flash"
    llm_system_prompt: str = "你是机器人语音助手。回答应直接、口语化，通常不超过三句话。"
    llm_disable_thinking: bool = False
    llm_history_turns: int = Field(default=8, ge=1)
    llm_history_max_chars: int = Field(default=8_000, ge=1)
    llm_timeout_seconds: float = Field(default=15, gt=0)

    speaker_enabled: bool = True
    speaker_max_speakers: int = Field(default=4, ge=1, le=4)
    speaker_match_threshold: float = Field(default=0.72, ge=0, le=1)
    speaker_new_speaker_confirmations: int = Field(default=2, ge=2, le=3)
    speaker_min_speech_ms: int = Field(default=800, ge=1)
    speaker_device: str = "cpu"
    speaker_model_source: str = "speechbrain/spkrec-ecapa-voxceleb"
    speaker_model_dir: Path = Path("models/speaker/ecapa-voxceleb")

    piper_model: Path = Path("models/piper/zh_CN-huayan-medium.onnx")
    piper_config: Path = Path("models/piper/zh_CN-huayan-medium.onnx.json")
    piper_executable: str = "piper"
    tts_provider: str = "cosyvoice"
    tts_cosyvoice_api_key: str | None = None
    tts_cosyvoice_model: str = "cosyvoice-v3-flash"
    tts_cosyvoice_voice: str = "longxiaochun_v3"
    tts_cosyvoice_sample_rate: int = Field(default=24_000, ge=8_000, le=48_000)
    tts_cosyvoice_workspace: str | None = None
    tts_cosyvoice_ws_enabled: bool = True
    tts_cosyvoice_prewarm_enabled: bool = True
    tts_cosyvoice_prewarm_text: str = "好的。"
    tts_sherpa_model: Path = Path(
        "models/sherpa/vits-icefall-zh-aishell3/model.onnx"
    )
    tts_sherpa_tokens: Path = Path(
        "models/sherpa/vits-icefall-zh-aishell3/tokens.txt"
    )
    tts_sherpa_lexicon: Path | None = Path(
        "models/sherpa/vits-icefall-zh-aishell3/lexicon.txt"
    )
    tts_sherpa_data_dir: Path | None = None
    tts_sherpa_num_threads: int = Field(default=2, ge=1, le=8)
    tts_sherpa_speed: float = Field(default=1.0, ge=0.5, le=2.0)
    tts_sherpa_speaker_id: int = Field(default=10, ge=0)
    tts_edge_voice: str = "zh-CN-XiaoxiaoNeural"
    tts_edge_speed: float = Field(default=1.0, ge=0.5, le=2.0)

    metrics_path: Path = Path("logs/turns.jsonl")
    experiment: str = "default"
    max_reply_chunk_chars: int = Field(default=16, ge=12, le=120)
    first_tts_max_wait_ms: int = Field(default=180, ge=20, le=2_000)

    @field_validator("llm_api_key")
    @classmethod
    def validate_llm_api_key(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("llm_api_key must not be empty")
        return value

    @field_validator("experiment")
    @classmethod
    def validate_experiment(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("experiment must not be empty")
        return value.strip()

    @field_validator("input_device", "output_device", mode="before")
    @classmethod
    def normalize_device(cls, value: object) -> object:
        if isinstance(value, str):
            stripped_value = value.strip()
            if not stripped_value:
                return None
            if stripped_value.isdigit():
                return int(stripped_value)
        return value

    @field_validator(
        "asr_workspace",
        "asr_dashscope_api_key",
        "tts_cosyvoice_api_key",
        "tts_cosyvoice_workspace",
        "tts_sherpa_lexicon",
        "tts_sherpa_data_dir",
        mode="before",
    )
    @classmethod
    def normalize_optional_text(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def validate_vad_audio_settings(self) -> Self:
        if self.sample_rate not in {8_000, 16_000, 32_000, 48_000}:
            raise ValueError(
                "sample_rate must be one of 8000, 16000, 32000, or 48000 for WebRTC VAD"
            )
        if self.frame_ms not in {10, 20, 30}:
            raise ValueError("frame_ms must be one of 10, 20, or 30 for WebRTC VAD")
        if self.sample_rate * self.frame_ms % 1_000:
            raise ValueError("sample_rate * frame_ms must be divisible by 1000")
        return self

    @property
    def frame_samples(self) -> int:
        """Return the number of PCM samples in a single audio frame."""
        return self.sample_rate * self.frame_ms // 1_000
