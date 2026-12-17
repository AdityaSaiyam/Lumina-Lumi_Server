import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from BRAIN.TOOLS_ENGINE import ToolsEngine
from runtime_config import get_secret


class PodConfigTests(unittest.TestCase):
    def test_environment_takes_precedence(self):
        kaggle = Mock()
        with patch.dict(os.environ, {"EXAMPLE_KEY": "pod"}), patch.dict(
            sys.modules, {"kaggle_secrets": kaggle}
        ):
            self.assertEqual(get_secret("EXAMPLE_KEY"), "pod")
            kaggle.UserSecretsClient.assert_not_called()

    def test_optional_secret_without_kaggle(self):
        with patch.dict(os.environ, {}, clear=True), patch.dict(
            sys.modules, {"kaggle_secrets": None}
        ):
            self.assertEqual(get_secret("EXAMPLE_KEY"), "")

    def test_notebook_secret_fallback(self):
        kaggle = Mock()
        kaggle.UserSecretsClient.return_value.get_secret.return_value = "notebook"
        with patch.dict(os.environ, {}, clear=True), patch.dict(
            sys.modules, {"kaggle_secrets": kaggle}
        ):
            self.assertEqual(get_secret("EXAMPLE_KEY"), "notebook")

    def test_tools_load_with_pod_cache(self):
        with tempfile.TemporaryDirectory() as cache, patch.dict(os.environ, {"XDG_CACHE_HOME": cache}):
            engine = ToolsEngine().load()
            self.assertTrue(engine.records)
            self.assertTrue((Path(cache) / "lumi_tools_index").is_dir())
