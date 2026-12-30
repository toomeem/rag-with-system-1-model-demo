import unittest

from s1rag.config import ArmSettings, Settings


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


class ArmNameTests(unittest.TestCase):
    def test_each_arm_is_named_by_its_key(self) -> None:
        settings = Settings(openai_api_key="openai-test-key")
        self.assertTrue(settings.arms)
        self.assertEqual({key: arm.name for key, arm in settings.arms.items()}, {key: key for key in settings.arms})

    def test_an_arm_named_for_a_different_key_is_rejected(self) -> None:
        misnamed = {"closed_book_small": ArmSettings(name="closed_book_large", rag=False, routing="large")}
        with self.assertRaisesRegex(ValueError, "arm closed_book_small is named closed_book_large"):
            Settings(openai_api_key="openai-test-key", arms=misnamed)

    def test_a_study_naming_an_unknown_arm_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "not defined: no_such_arm"):
            Settings(openai_api_key="openai-test-key", studies={"s": ["all_s1", "no_such_arm"]})


if __name__ == "__main__":
    unittest.main()
