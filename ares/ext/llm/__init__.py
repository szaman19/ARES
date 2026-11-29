"""Optional LLM adapter package for ARES."""

from typing import Any

from ares.ext.llm.base import (
    ContextLengthExceededError,
    LLMClient,
    LLMMessage,
    LLMResponse,
    LLMUsage,
)
from ares.ext.llm.tracing import TracedLLMClient

__all__ = [
    "ContextLengthExceededError",
    "LLMClient",
    "LLMMessage",
    "LLMResponse",
    "LLMUsage",
    "OpenAICompatClient",
    "TracedLLMClient",
]


def __getattr__(name: str) -> Any:
    if name == "OpenAICompatClient":
        from ares.ext.llm.openai_compat import OpenAICompatClient

        return OpenAICompatClient
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
