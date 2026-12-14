import sys
import unittest
from unittest.mock import patch

import litellm
from litellm.litellm_core_utils.core_helpers import RESPONSE_COST_HEADER
from litellm.types.decisions import (
    DecisionsIRChoiceAnswer,
    DecisionsIRChoiceProbability,
    DecisionsIRPredicateAnswer,
    DecisionsIRResponse,
    DecisionsIRUsage,
    OpenAIChoiceAnswer,
    OpenAIChoiceProbability,
    OpenAIDecisionResponse,
    OpenAIDecisionUsage,
    OpenAIPredicateAnswer,
    OpenAIRefusalAnswer,
)
from pydantic import ValidationError

from s1rag.config import ModelSpec
from s1rag.llm.client import Choice, DecisionAnswers, complete, complete_structured, decide
from s1rag.prompts import load_decision_prompt
from s1rag.schemas import JudgeChunkVerdict, JudgeVerdict
from tests.support import settings_with_fake_keys

_MESSAGES = [{"role": "user", "content": "hello"}]
_CHAT = ModelSpec(provider="openai", model="gpt-6.2-astra")
_QUESTIONS: list[dict[str, object]] = [{"type": "predicate", "name": "passage_1", "instructions": "Give it?"}]


def _response(content: str | None, model: str = "gpt-6.2-astra") -> litellm.ModelResponse:
    return litellm.ModelResponse(
        model=model,
        choices=[{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
        usage={"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100},
    )


class CompleteTests(unittest.TestCase):
    def test_sends_the_configured_model_and_defaults(self) -> None:
        settings = settings_with_fake_keys()
        spec = ModelSpec(provider="openai", model="gpt-6.2-astra")
        with patch("s1rag.llm.client.litellm.completion", return_value=_response("hi")) as completion:
            complete(settings, spec, _MESSAGES)
        completion.assert_called_once_with(
            model="openai/gpt-6.2-astra",
            messages=_MESSAGES,
            temperature=0,
            timeout=30,
            max_retries=2,
            api_key="openai-test-key",
        )

    def test_a_call_with_its_own_timeout_overrides_the_default(self) -> None:
        settings = settings_with_fake_keys()
        reply = _response('{"relevant": true, "reason": "On topic."}')
        with patch("s1rag.llm.client.litellm.completion", return_value=reply) as completion:
            complete_structured(settings, _CHAT, _MESSAGES, JudgeChunkVerdict, timeout_s=300)
        self.assertEqual(completion.call_args.kwargs["timeout"], 300)

    def test_a_model_with_its_own_temperature_overrides_the_default(self) -> None:
        settings = settings_with_fake_keys()
        spec = ModelSpec(provider="openai", model="gpt-6.2-astra", temperature=1)
        with patch("s1rag.llm.client.litellm.completion", return_value=_response("hi")) as completion:
            complete(settings, spec, _MESSAGES)
        self.assertEqual(completion.call_args.kwargs["temperature"], 1)

    def test_configured_generators_pass_the_provider_parameter_check(self) -> None:
        settings = settings_with_fake_keys()
        for spec in (settings.models.gen_small, settings.models.gen_large):
            with self.subTest(model=spec.model):
                params = litellm.get_optional_params(
                    model=spec.model, custom_llm_provider=spec.provider, temperature=spec.temperature
                )
                self.assertEqual(params["temperature"], 1)

    def test_reports_text_tokens_and_list_price_cost(self) -> None:
        settings = settings_with_fake_keys()
        reply = _response("hi", model=settings.models.gen_large.model)
        with patch("s1rag.llm.client.litellm.completion", return_value=reply):
            completion = complete(settings, settings.models.gen_large, _MESSAGES)
        self.assertEqual(completion.text, "hi")
        self.assertEqual(completion.model, "gpt-6.1-terra")
        self.assertEqual(completion.input_tokens, 1000)
        self.assertEqual(completion.output_tokens, 100)
        # 1,000 input tokens at $1 per million plus 100 output tokens at $5 per million.
        self.assertAlmostEqual(completion.cost_usd, 0.0015)
        self.assertGreaterEqual(completion.latency_s, 0.0)

    def test_empty_reply_raises(self) -> None:
        settings = settings_with_fake_keys()
        with patch("s1rag.llm.client.litellm.completion", return_value=_response(None)):
            with self.assertRaisesRegex(RuntimeError, "returned no text"):
                complete(settings, settings.models.gen_large, _MESSAGES)

    def test_reasoning_effort_is_sent_for_a_model_that_sets_it(self) -> None:
        settings = settings_with_fake_keys()
        spec = ModelSpec(provider="openai", model="gpt-6-luna", reasoning_effort="none")
        with patch("s1rag.llm.client.litellm.completion", return_value=_response("hi")) as completion:
            complete(settings, spec, _MESSAGES)
        self.assertEqual(completion.call_args.kwargs["reasoning_effort"], "none")
        self.assertEqual(completion.call_args.kwargs["temperature"], 0)


class CompleteStructuredTests(unittest.TestCase):
    def test_asks_for_the_schema_and_parses_the_reply(self) -> None:
        settings = settings_with_fake_keys()
        reply = _response('{"relevant": false, "reason": "About GTA V."}')
        with patch("s1rag.llm.client.litellm.completion", return_value=reply) as completion:
            verdict, usage = complete_structured(settings, _CHAT, _MESSAGES, JudgeChunkVerdict)
        self.assertEqual(verdict, JudgeChunkVerdict(relevant=False, reason="About GTA V."))
        self.assertIs(completion.call_args.kwargs["response_format"], JudgeChunkVerdict)
        self.assertEqual((usage.input_tokens, usage.output_tokens), (1000, 100))
        self.assertEqual(usage.model, _CHAT.model)

    def test_a_reply_that_does_not_fit_the_schema_raises(self) -> None:
        settings = settings_with_fake_keys()
        reply = _response('{"score": "trivial", "reason": "Close."}')
        with patch("s1rag.llm.client.litellm.completion", return_value=reply):
            with self.assertRaisesRegex(ValidationError, "score"):
                complete_structured(settings, _CHAT, _MESSAGES, JudgeVerdict)

    def test_missing_usage_in_completion_raises(self) -> None:
        settings = settings_with_fake_keys()
        reply = _response("Lucia.")
        reply.usage = None
        with patch("s1rag.llm.client.litellm.completion", return_value=reply):
            with self.assertRaisesRegex(RuntimeError, "returned no usage"):
                complete(settings, _CHAT, _MESSAGES)


def _decision_response(*answers, cost: float | None = 0.000004) -> OpenAIDecisionResponse:
    response = OpenAIDecisionResponse(
        model="nace-ai/drex-max",
        answers=answers,
        usage=OpenAIDecisionUsage(input_tokens=130, output_tokens=0, total_tokens=130),
    )
    if cost is not None:
        response.set_hidden_params({"additional_headers": {RESPONSE_COST_HEADER: cost}})
    return response


_PASSAGE_YES = OpenAIPredicateAnswer(name="passage_1", probability=0.8)


class DecideTests(unittest.TestCase):
    def test_sends_the_text_and_questions_to_the_configured_model(self) -> None:
        settings = settings_with_fake_keys()
        with patch("s1rag.llm.client.litellm.decisions", return_value=_decision_response(_PASSAGE_YES)) as call:
            decision = decide(settings, settings.models.s1, "Passages...", _QUESTIONS)
        call.assert_called_once_with(
            model="openrouter/nace-ai/drex-max",
            input="Passages...",
            questions=_QUESTIONS,
            api_key="openrouter-test-key",
            timeout=30,
        )
        self.assertEqual((decision.model, decision.input_tokens, decision.output_tokens), ("nace-ai/drex-max", 130, 0))
        self.assertEqual(decision.cost_usd, 0.000004)
        self.assertFalse(decision.cached)

    def test_answers_are_read_by_question_name(self) -> None:
        settings = settings_with_fake_keys()
        choice = OpenAIChoiceAnswer(
            name="complexity",
            choice="simple",
            probabilities=(OpenAIChoiceProbability(value="simple", probability=0.7),
                           OpenAIChoiceProbability(value="complex", probability=0.3)),
        )
        with patch("s1rag.llm.client.litellm.decisions", return_value=_decision_response(_PASSAGE_YES, choice)):
            decision = decide(settings, settings.models.s1, "text", _QUESTIONS)
        expected = DecisionAnswers(
            predicates={"passage_1": 0.8},
            choices={"complexity": Choice(choice="simple", probabilities={"simple": 0.7, "complex": 0.3})},
        )
        self.assertEqual(decision.answers, expected)

    def test_a_refusal_raises(self) -> None:
        settings = settings_with_fake_keys()
        refusal = _decision_response(OpenAIRefusalAnswer(name="passage_1"))
        with patch("s1rag.llm.client.litellm.decisions", return_value=refusal):
            with self.assertRaisesRegex(RuntimeError, "refusal answer to passage_1"):
                decide(settings, settings.models.s1, "text", _QUESTIONS)

    def test_a_reply_with_no_reported_cost_raises(self) -> None:
        settings = settings_with_fake_keys()
        with patch("s1rag.llm.client.litellm.decisions", return_value=_decision_response(_PASSAGE_YES, cost=None)):
            with self.assertRaisesRegex(RuntimeError, "reported no cost"):
                decide(settings, settings.models.s1, "text", _QUESTIONS)

    def test_missing_usage_in_decide_raises(self) -> None:
        settings = settings_with_fake_keys()
        reply = _decision_response(_PASSAGE_YES).model_copy(update={"usage": None})
        with patch("s1rag.llm.client.litellm.decisions", return_value=reply):
            with self.assertRaisesRegex(RuntimeError, "returned no usage"):
                decide(settings, settings.models.s1, "text", _QUESTIONS)

    def test_a_rate_limit_is_retried_and_a_rejected_request_is_not(self) -> None:
        settings = settings_with_fake_keys()
        limited = litellm.RateLimitError("slow down", llm_provider="openrouter", model="nace-ai/drex-max")
        rejected = litellm.BadRequestError("bad question", llm_provider="openrouter", model="nace-ai/drex-max")
        with patch("s1rag.llm.client.time.sleep"):
            with patch("s1rag.llm.client.litellm.decisions",
                       side_effect=[limited, _decision_response(_PASSAGE_YES)]) as call:
                decide(settings, settings.models.s1, "text", _QUESTIONS)
            self.assertEqual(call.call_count, 2)
            with patch("s1rag.llm.client.litellm.decisions", side_effect=rejected) as call:
                with self.assertRaises(litellm.BadRequestError):
                    decide(settings, settings.models.s1, "text", _QUESTIONS)
            self.assertEqual(call.call_count, 1)

    def test_the_s1_prompts_pass_litellms_request_check_for_the_configured_model(self) -> None:
        # Patches below LiteLLM's request building, so a prompt OpenRouter's decisions API would reject,
        # such as one with a system message, fails here without a paid call.
        settings = settings_with_fake_keys()
        handler = sys.modules["litellm.decisions.call"]._HANDLER
        for version, fields in (("filter_v2", {"question": "q", "passages": "[1] p"}), ("route_v2", {"question": "q"})):
            prompt = load_decision_prompt(version)
            questions = [template.question(number="1") for template in prompt.questions]
            answers = tuple(_ir_answer(question) for question in questions)
            reply = DecisionsIRResponse(model="nace-ai/drex-max", answers=answers,
                                        usage=DecisionsIRUsage(extra={"cost": 1e-6}))
            with self.subTest(prompt=version), patch.object(handler, "decisions", return_value=reply) as sent:
                decision = decide(settings, settings.models.s1, prompt.input_text(**fields), questions)
                self.assertEqual(sent.call_args.kwargs["api_base"], "https://openrouter.ai/api")
                self.assertEqual(decision.cost_usd, 1e-6)


def _ir_answer(question: dict[str, object]) -> DecisionsIRPredicateAnswer | DecisionsIRChoiceAnswer:
    if question["type"] == "predicate":
        return DecisionsIRPredicateAnswer(probability=0.9)
    first = question["choices"][0]["value"]  # type: ignore[index]
    return DecisionsIRChoiceAnswer(choice=first, confidence=1.0,
                                   probabilities=(DecisionsIRChoiceProbability(first, 1.0),))


if __name__ == "__main__":
    unittest.main()
