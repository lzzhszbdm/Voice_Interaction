"""Typed runtime configuration for the voice interaction MVP."""

from pathlib import Path

from pydantic import Field, field_validator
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

    vad_aggressiveness: int = Field(default=2, ge=0, le=3)
    vad_start_frames: int = Field(default=3, ge=1)
    vad_end_silence_ms: int = Field(default=300, ge=100, le=1_500)
    vad_pre_roll_ms: int = Field(default=200, ge=0, le=1_000)

    asr_model: str = "base"
    asr_device: str = "cpu"
    asr_compute_type: str = "int8"
    asr_language: str | None = "zh"

    llm_api_key: str
    llm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_model: str = "qwen-flash"
    llm_system_prompt: str = "你是机器人语音助手。回答应直接、口语化，通常不超过三句话。"
    llm_timeout_seconds: float = Field(default=15, gt=0)

    piper_model: Path = Path("models/piper/zh_CN-huayan-medium.onnx")
    piper_config: Path = Path("models/piper/zh_CN-huayan-medium.onnx.json")
    piper_executable: str = "piper"

    metrics_path: Path = Path("logs/turns.jsonl")
    max_reply_chunk_chars: int = Field(default=48, ge=12, le=120)

    @field_validator("llm_api_key")
    @classmethod
    def validate_llm_api_key(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("llm_api_key must not be empty")
        return value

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

    @property
    def frame_samples(self) -> int:
        """Return the number of PCM samples in a single audio frame."""
        return self.sample_rate * self.frame_ms // 1_000
