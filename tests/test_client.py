import unittest
from unittest.mock import patch

import litellm

from s1rag.config import ModelSpec
from s1rag.llm.client import complete
from tests.support import settings_with_fake_keys

_MESSAGES = [{"role": "user", "content": "hello"}]


def _response(content: str | None) -> litellm.ModelResponse:
    return litellm.ModelResponse(
        model="gpt-6.2-astra",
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
        with patch("s1rag.llm.client.litellm.completion", return_value=_response("hi")):
            completion = complete(settings, settings.models.gen_large, _MESSAGES)
        self.assertEqual(completion.text, "hi")
        self.assertEqual(completion.model, "gpt-6.2-astra")
        self.assertEqual(completion.input_tokens, 1000)
        self.assertEqual(completion.output_tokens, 100)
        # 1,000 input tokens at $8 per million plus 100 output tokens at $40 per million.
        self.assertAlmostEqual(completion.cost_usd, 0.012)
        self.assertGreaterEqual(completion.latency_s, 0.0)

    def test_empty_reply_raises(self) -> None:
        settings = settings_with_fake_keys()
        with patch("s1rag.llm.client.litellm.completion", return_value=_response(None)):
            with self.assertRaisesRegex(RuntimeError, "returned no text"):
                complete(settings, settings.models.gen_large, _MESSAGES)


if __name__ == "__main__":
    unittest.main()
