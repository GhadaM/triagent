"""LLM client: Groq through the OpenAI SDK, traced by Langfuse when keys are configured."""

import os
import time
from dataclasses import dataclass
from typing import Any, Protocol

from openai import OpenAI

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


class GroqChat:
    def __init__(self, api_key: str, model: str, traced: bool = False, timeout: float = 20.0):
        self.model = model
        self._client: Any
        if traced:
            from langfuse.openai import OpenAI as TracedOpenAI  # type: ignore[attr-defined]

            self._client = TracedOpenAI(
                api_key=api_key, base_url=GROQ_BASE_URL, timeout=timeout, max_retries=1
            )
        else:
            self._client = OpenAI(
                api_key=api_key, base_url=GROQ_BASE_URL, timeout=timeout, max_retries=1
            )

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


def configure_langfuse(public_key: str, secret_key: str, host: str) -> None:
    """The Langfuse SDK reads its settings from the environment."""
    os.environ.setdefault("LANGFUSE_PUBLIC_KEY", public_key)
    os.environ.setdefault("LANGFUSE_SECRET_KEY", secret_key)
    os.environ.setdefault("LANGFUSE_HOST", host)
