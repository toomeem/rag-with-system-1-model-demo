"""LiteLLM wrapper: complete, complete_structured; retries; tokens, cost and latency of each call."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, TypeVar

import litellm
from pydantic import BaseModel

from s1rag.config import ModelSpec, Settings

_Schema = TypeVar("_Schema", bound=BaseModel)


@dataclass(frozen=True)
class Completion:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float
    # True when the reply was replayed from the cache. Cost and latency are then the first call's.
    cached: bool = False


def complete(settings: Settings, spec: ModelSpec, messages: list[dict[str, str]]) -> Completion:
    """One chat call at the model's configured temperature. Latency includes any retries."""
    return _request_completion(settings, spec, messages, {})


def complete_structured(
    settings: Settings,
    spec: ModelSpec,
    messages: list[dict[str, str]],
    schema: type[_Schema],
        timeout_s: float | None = None,
) -> tuple[_Schema, Completion]:
    """One chat call whose reply is JSON for the schema. A reply that does not fit raises.

    timeout_s replaces models.defaults.timeout_s for a batch job that sends far more than a query does.
    """
    extra: dict[str, Any] = {"response_format": schema}
    if timeout_s is not None:
        extra["timeout"] = timeout_s
    completion = _request_completion(settings, spec, messages, extra)
    return schema.model_validate_json(completion.text), completion


def temperature_for(settings: Settings, spec: ModelSpec) -> float:
    """The temperature a call to this model is sent with."""
    return settings.models.defaults.temperature if spec.temperature is None else spec.temperature


def input_cost_usd(spec: ModelSpec, tokens: int) -> float:
    """What sending this many input tokens costs, from LiteLLM's price table. For estimates before a run."""
    prompt_cost, _completion_cost = litellm.cost_per_token(
        model=f"{spec.provider}/{spec.model}", prompt_tokens=tokens, completion_tokens=0
    )
    return prompt_cost


def _request_completion(
    settings: Settings,
    spec: ModelSpec,
    messages: list[dict[str, str]],
    extra: dict[str, Any],
) -> Completion:
    defaults = settings.models.defaults
    if spec.reasoning_effort is not None:
        extra = {**extra, "reasoning_effort": spec.reasoning_effort}
    extra = {"timeout": defaults.timeout_s, **extra}
    started = time.perf_counter()
    response = litellm.completion(
        model=f"{spec.provider}/{spec.model}",
        messages=messages,
        temperature=temperature_for(settings, spec),
        # max_retries goes to the provider SDK, which retries only transient failures.
        # num_retries would also retry a rejected request, and it needs tenacity.
        max_retries=defaults.max_retries,
        api_key=settings.api_key(spec.provider),
        **extra,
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
