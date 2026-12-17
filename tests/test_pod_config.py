import asyncio
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from BRAIN.TOOLS_ENGINE import ToolsEngine
from BRAIN.tools_router import ToolRouter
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


    def test_extra_tools_enter_context_only_after_discovery(self):
        with tempfile.TemporaryDirectory() as cache:
            engine = ToolsEngine(cache_dir=cache).load()
            query = "take a screenshot"
            def names(schemas):
                return {schema["function"]["name"] for schema in schemas}

            self.assertEqual(names(engine.llm_tools(query)), {"search", "search_tools"})
            discovered = engine.discovered_names_from_result(engine.search_tools(query))
            self.assertIn("take_screenshot", discovered)
            self.assertIn("take_screenshot", names(engine.llm_tools(include_names=discovered)))

    def test_unavailable_client_tool_returns_immediately(self):
        send = Mock()
        result = asyncio.run(ToolRouter(send).route_tool(
            tool_name="open_app", args={}, metadata={"route": "client"},
            turn_id=1, client_turn_id=None, sentence_id=1,
        ))
        self.assertFalse(result["ok"])
        self.assertIn("still building client-side tools", result["error"])
        send.assert_not_called()
