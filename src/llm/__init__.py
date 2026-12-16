"""Local LLM integration (OpenAI-compatible HTTP, no cloud SDKs)."""

from src.llm.client import LLMClient, LLMError, LLMUnavailableError, extract_json

__all__ = ["LLMClient", "LLMError", "LLMUnavailableError", "extract_json"]
