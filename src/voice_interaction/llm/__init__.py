"""Language-model providers for the voice interaction MVP."""

from voice_interaction.llm.base import LlmProvider
from voice_interaction.llm.openai_compatible import OpenAICompatibleLLM

__all__ = ["LlmProvider", "OpenAICompatibleLLM"]
