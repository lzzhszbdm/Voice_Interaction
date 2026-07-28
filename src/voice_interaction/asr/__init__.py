"""Automatic speech recognition providers for the voice interaction MVP."""

from voice_interaction.asr.base import AsrProvider
from voice_interaction.asr.faster_whisper_provider import FasterWhisperAsr

__all__ = ["AsrProvider", "FasterWhisperAsr"]
