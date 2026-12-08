import unittest
from unittest.mock import patch

import litellm
from pydantic import ValidationError

from s1rag.config import ModelSpec
from s1rag.llm.client import complete, complete_structured
from s1rag.schemas import RelevanceVerdict, RouteDecision
from tests.support import settings_with_fake_keys

_MESSAGES = [{"role": "user", "content": "hello"}]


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
            complete_structured(settings, settings.models.s1, _MESSAGES, RelevanceVerdict, timeout_s=300)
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
            verdict, usage = complete_structured(settings, settings.models.s1, _MESSAGES, RelevanceVerdict)
        self.assertEqual(verdict, RelevanceVerdict(relevant=False, reason="About GTA V."))
        self.assertIs(completion.call_args.kwargs["response_format"], RelevanceVerdict)
        self.assertEqual((usage.input_tokens, usage.output_tokens), (1000, 100))
        self.assertEqual(usage.model, settings.models.s1.model)

    def test_a_reply_that_does_not_fit_the_schema_raises(self) -> None:
        settings = settings_with_fake_keys()
        reply = _response('{"complexity": "trivial", "task_type": "lookup", "reason": "One fact."}')
        with patch("s1rag.llm.client.litellm.completion", return_value=reply):
            with self.assertRaisesRegex(ValidationError, "complexity"):
                complete_structured(settings, settings.models.s1, _MESSAGES, RouteDecision)

    def test_configured_s1_passes_the_provider_parameter_check(self) -> None:
        settings = settings_with_fake_keys()
        spec = settings.models.s1
        for schema in (RelevanceVerdict, RouteDecision):
            with self.subTest(schema=schema.__name__):
                params = litellm.get_optional_params(
                    model=spec.model,
                    custom_llm_provider=spec.provider,
                    temperature=settings.models.defaults.temperature,
                    reasoning_effort=spec.reasoning_effort,
                    response_format=schema,
                )
                self.assertEqual(params["temperature"], 0)
                self.assertEqual(params["response_format"]["type"], "json_schema")


if __name__ == "__main__":
    unittest.main()
