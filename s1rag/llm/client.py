"""LiteLLM wrapper: complete; retries; tokens, cost and latency of each call."""

from __future__ import annotations

import time
from dataclasses import dataclass

import litellm

from s1rag.config import ModelSpec, Settings


@dataclass(frozen=True)
class Completion:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float


def complete(settings: Settings, spec: ModelSpec, messages: list[dict[str, str]]) -> Completion:
    """One chat call at the model's configured temperature. Latency includes any retries."""
    defaults = settings.models.defaults
    started = time.perf_counter()
    response = litellm.completion(
        model=f"{spec.provider}/{spec.model}",
        messages=messages,
        temperature=defaults.temperature if spec.temperature is None else spec.temperature,
        timeout=defaults.timeout_s,
        # max_retries goes to the provider SDK, which retries only transient failures.
        # num_retries would also retry a rejected request, and it needs tenacity.
        max_retries=defaults.max_retries,
        api_key=settings.api_key(spec.provider),
    )
    latency_s = time.perf_counter() - started
    text = response.choices[0].message.content
    if not text:
        raise RuntimeError(f"{spec.model} returned no text")
    return Completion(
        text=text,
        model=spec.model,
        input_tokens=response.usage.prompt_tokens,
        output_tokens=response.usage.completion_tokens,
        cost_usd=litellm.completion_cost(completion_response=response),
        latency_s=latency_s,
    )
