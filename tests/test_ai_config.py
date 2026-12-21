import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ai


class AiEnvironmentConfigurationTests(unittest.TestCase):
    def test_project_dotenv_load_respects_process_environment(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            env_file = Path(temp_dir) / ".env"
            env_file.write_text(
                "AI_PROVIDER=ollama\nGROQ_MODEL=dotenv-model\nGROQ_API_KEY=dotenv-test-secret\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {
                "AI_PROVIDER": "groq",
                "GROQ_API_KEY": "process-test-secret",
            }, clear=True):
                self.assertTrue(ai._load_project_environment(env_file))
                self.assertEqual(ai.get_ai_provider(), "groq")
                self.assertEqual(ai.get_ai_model("groq"), "dotenv-model")
                self.assertEqual(os.environ["GROQ_API_KEY"], "process-test-secret")

    def test_provider_and_model_defaults_and_environment_selection(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(ai.get_ai_provider(), "groq")
            self.assertEqual(ai.get_ai_model("groq"), ai.GROQ_DEFAULT_MODEL)
        with patch.dict(os.environ, {"AI_PROVIDER": "ollama", "GROQ_MODEL": "configured-groq-model"}, clear=True):
            self.assertEqual(ai.get_ai_provider(), "ollama")
            self.assertEqual(ai.get_ai_model("groq"), "configured-groq-model")

    def test_missing_key_diagnostic_does_not_expose_secret_material(self):
        secret = "offline-test-secret-material"
        with patch.dict(os.environ, {"AI_PROVIDER": "groq", "GROQ_API_KEY": secret}, clear=True):
            with self.assertLogs("ai", level="INFO") as logs:
                self.assertEqual(ai._get_groq_api_key(), secret)
            self.assertNotIn(secret, logs.output[0])
            self.assertIn("key_configured=True", logs.output[0])
            self.assertIn("key_nonempty=True", logs.output[0])

        with patch.dict(os.environ, {"AI_PROVIDER": "groq"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "GROQ_API_KEY is missing or empty"):
                ai._get_groq_api_key()


if __name__ == "__main__":
    unittest.main()
