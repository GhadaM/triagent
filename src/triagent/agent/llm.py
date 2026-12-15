"""LLM client: Groq through the OpenAI SDK, traced by Langfuse when keys are configured."""

import os
import time
from dataclasses import dataclass
from typing import Any, Protocol

from openai import OpenAI

from triagent.config import Settings

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


@dataclass(frozen=True)
class Completion:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float


class Chat(Protocol):
    def complete(self, system: str, user: str) -> Completion: ...


def configure_langfuse(public_key: str, secret_key: str, host: str) -> None:
    """The Langfuse SDK reads its settings from the environment."""
    os.environ.setdefault("LANGFUSE_PUBLIC_KEY", public_key)
    os.environ.setdefault("LANGFUSE_SECRET_KEY", secret_key)
    os.environ.setdefault("LANGFUSE_HOST", host)


def groq_client(settings: Settings, timeout: float = 20.0) -> Any | None:
    """OpenAI-compatible Groq client, traced by Langfuse if its keys are set. None without a key."""
    key = settings.groq_api_key.get_secret_value() if settings.groq_api_key else ""
    if not key:
        return None
    public, secret = settings.langfuse_public_key, settings.langfuse_secret_key
    if public is not None and secret is not None:
        configure_langfuse(
            public.get_secret_value(), secret.get_secret_value(), settings.langfuse_host
        )
        from langfuse.openai import OpenAI as TracedOpenAI  # type: ignore[attr-defined]

        return TracedOpenAI(api_key=key, base_url=GROQ_BASE_URL, timeout=timeout, max_retries=1)
    return OpenAI(api_key=key, base_url=GROQ_BASE_URL, timeout=timeout, max_retries=1)


def flush_traces() -> None:
    """Short-lived scripts must send buffered Langfuse traces before exiting."""
    if os.environ.get("LANGFUSE_PUBLIC_KEY"):
        from langfuse import get_client

        get_client().flush()


class GroqChat:
    def __init__(self, client: Any, model: str):
        self._client = client
        self.model = model

    def complete(self, system: str, user: str) -> Completion:
        start = time.perf_counter()
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.2,
            max_completion_tokens=1024,
            reasoning_effort="low",
        )
        usage = response.usage
        return Completion(
            text=response.choices[0].message.content or "",
            model=self.model,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            seconds=time.perf_counter() - start,
        )
