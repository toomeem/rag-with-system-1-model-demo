import unittest

from s1rag.config import Settings


class ApiKeyTests(unittest.TestCase):
    def test_returns_the_secret_for_a_configured_provider(self) -> None:
        settings = Settings(openai_api_key="openai-test-key", openrouter_api_key="openrouter-test-key")
        self.assertEqual(settings.api_key("openai"), "openai-test-key")
        self.assertEqual(settings.api_key("openrouter"), "openrouter-test-key")

    def test_missing_key_names_the_env_variable(self) -> None:
        settings = Settings(openai_api_key="openai-test-key", openrouter_api_key=None)
        with self.assertRaisesRegex(RuntimeError, "OPENROUTER_API_KEY is not set"):
            settings.api_key("openrouter")

    def test_unknown_provider_is_rejected(self) -> None:
        settings = Settings(openai_api_key="openai-test-key", openrouter_api_key="openrouter-test-key")
        with self.assertRaisesRegex(RuntimeError, "cohere"):
            settings.api_key("cohere")


if __name__ == "__main__":
    unittest.main()
