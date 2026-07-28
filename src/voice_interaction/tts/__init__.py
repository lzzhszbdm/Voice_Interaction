"""Text-to-speech providers for the voice interaction MVP."""

from voice_interaction.tts.base import TtsProvider
from voice_interaction.tts.piper_provider import PiperTts

__all__ = ["PiperTts", "TtsProvider"]
