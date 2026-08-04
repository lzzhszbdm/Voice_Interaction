"""Text-to-speech providers for the voice interaction MVP."""

from voice_interaction.tts.base import TtsProvider
from voice_interaction.tts.dashscope_cosyvoice_provider import DashScopeCosyVoiceTts
from voice_interaction.tts.dashscope_cosyvoice_ws_provider import DashScopeCosyVoiceWsTts
from voice_interaction.tts.edge_tts_provider import EdgeTts
from voice_interaction.tts.piper_provider import PiperTts
from voice_interaction.tts.sherpa_onnx_provider import SherpaOnnxTts

__all__ = [
    "DashScopeCosyVoiceTts",
    "DashScopeCosyVoiceWsTts",
    "EdgeTts",
    "PiperTts",
    "SherpaOnnxTts",
    "TtsProvider",
]
