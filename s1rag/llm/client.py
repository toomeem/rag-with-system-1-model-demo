"""LiteLLM wrapper: complete, complete_structured, decide; retries; tokens, cost and latency of each call."""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any, Self, TypeVar

import litellm
from litellm.litellm_core_utils.core_helpers import RESPONSE_COST_HEADER
from litellm.types.decisions import OpenAIChoiceAnswer, OpenAIDecisionResponse, OpenAIPredicateAnswer
from pydantic import BaseModel, ConfigDict

from s1rag.config import ModelSpec, Settings
from s1rag.llm.retry import retry_with_backoff

_Schema = TypeVar("_Schema", bound=BaseModel)
# A yes/no answer from S1 counts as yes at this probability or above. One threshold for every task, not tuned.
YES_PROBABILITY = 0.5
# The most questions one decision call takes. The API refuses a call with more.
MAX_DECISION_QUESTIONS = 16
_RETRY_BASE_S = 1.0
# The decisions call has no provider SDK under it to retry these, so decide retries them itself.
_TRANSIENT_ERRORS = (
    litellm.RateLimitError,
    litellm.InternalServerError,
    litellm.ServiceUnavailableError,
    litellm.APIConnectionError,
    litellm.Timeout,
)


class Usage(BaseModel):
    """What one paid call cost. Trace steps carry the same fields."""

    model_config = ConfigDict(frozen=True)

    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    # Includes any retries.
    latency_s: float = 0.0
    # True when the result was replayed from the cache. Cost and latency are then the first call's, so an arm's
    # numbers do not depend on run order or cache state.
    cached: bool = False


class Billed(BaseModel):
    """A call's result and what the call cost. The cache stores and replays these whole."""

    model_config = ConfigDict(frozen=True)

    usage: Usage

    def replayed(self) -> Self:
        return self.model_copy(update={"usage": self.usage.model_copy(update={"cached": True})})


class Completion(Billed):
    text: str


class Choice(BaseModel):
    choice: str
    probabilities: dict[str, float]


class DecisionAnswers(BaseModel):
    """A decision model's answers, by question name."""

    # Yes/no questions: the probability the answer is yes.
    predicates: dict[str, float] = {}
    # Choice questions: the option picked and the probability of each option.
    choices: dict[str, Choice] = {}


class Decision(Billed):
    answers: DecisionAnswers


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
    if response.usage is None:
        raise RuntimeError(f"{spec.model} returned no usage")
    usage = Usage(
        model=spec.model,
        input_tokens=response.usage.prompt_tokens,
        output_tokens=response.usage.completion_tokens,
        cost_usd=litellm.completion_cost(completion_response=response),
        latency_s=latency_s,
    )
    return Completion(text=text, usage=usage)


def decide(
        settings: Settings,
        spec: ModelSpec,
        input_text: str,
        questions: list[dict[str, object]],
) -> Decision:
    """One call to a decision model, which answers each question about the text. Latency includes any retries."""
    started = time.perf_counter()
    response = _request_decision(settings, spec, input_text, questions)
    latency_s = time.perf_counter() - started
    if response.usage is None:
        raise RuntimeError(f"{spec.model} returned no usage")
    usage = Usage(
        model=spec.model,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        cost_usd=reported_cost_usd(response),
        latency_s=latency_s,
    )
    return Decision(answers=read_decision_answers(response), usage=usage)


def read_decision_answers(response: OpenAIDecisionResponse) -> DecisionAnswers:
    """The answers by question name. A refusal, or a kind of answer S1 is never asked for, raises."""
    answers = DecisionAnswers()
    for answer in response.answers:
        if answer.name is None:
            raise RuntimeError(f"{response.model} returned an answer without its question's name")
        if isinstance(answer, OpenAIPredicateAnswer):
            answers.predicates[answer.name] = answer.probability
        elif isinstance(answer, OpenAIChoiceAnswer):
            probabilities = {str(option.value): option.probability for option in answer.probabilities}
            answers.choices[answer.name] = Choice(choice=str(answer.choice), probabilities=probabilities)
        else:
            raise RuntimeError(f"{response.model} gave a {answer.type} answer to {answer.name}")
    return answers


def reported_cost_usd(response: OpenAIDecisionResponse) -> float:
    """The cost the provider reported for the call.

    LiteLLM's price table has no entry for a decision model served through OpenRouter, so this is the only price.
    """
    headers = response.hidden_params.get("additional_headers") or {}
    cost = headers.get(RESPONSE_COST_HEADER) if isinstance(headers, Mapping) else None
    if not isinstance(cost, (int, float)):
        raise RuntimeError(f"{response.model}: the provider reported no cost for the call")
    return float(cost)


def _request_decision(
        settings: Settings,
        spec: ModelSpec,
        input_text: str,
        questions: list[dict[str, object]],
) -> OpenAIDecisionResponse:
    defaults = settings.models.defaults

    def call() -> OpenAIDecisionResponse:
        response = litellm.decisions(
            model=f"{spec.provider}/{spec.model}",
            input=input_text,
            questions=questions,
            api_key=settings.api_key(spec.provider),
            timeout=defaults.timeout_s,
        )
        if not isinstance(response, OpenAIDecisionResponse):
            raise RuntimeError(f"{spec.model} answered in the System One format, not the one asked for")
        return response

    return retry_with_backoff(
        call,
        max_retries=defaults.max_retries,
        base_delay_s=_RETRY_BASE_S,
        should_retry=lambda exc: isinstance(exc, _TRANSIENT_ERRORS),
        sleep=time.sleep,
    )
