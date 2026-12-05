"""Regression tests verifying security, concurrency, and reliability audit fixes."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from models import Message
from services.conversation.src.benchmark import BenchmarkTracker
from services.conversation.src.sentence_gate import ClauseChunker
from services.conversation.src.ui import ConversationUI
from services.llm.src.llm_provider import LLMProvider, LLMProviderConfig
from services.shared_memory import SharedAudioBuffer
from services.tools.src.mcp_client import (
    _build_safe_subprocess_env,
    _validate_sse_url,
    _validate_stdio_command,
)
from services.tools.src.search import DuckDuckGoSearch


class TestAuditFixes(unittest.TestCase):
    def test_search_date_time_no_name_error(self) -> None:
        res = DuckDuckGoSearch().search("what time is it right now")
        self.assertIn("Current authoritative date and time:", res)
        self.assertIn("current local time is", res)

    def test_llm_tools_disabled_blocks_inline_tool_calls(self) -> None:
        mock_tm = MagicMock()
        provider = LLMProvider(LLMProviderConfig(tools_enabled=False), tool_manager=mock_tm)
        callbacks = MagicMock()
        inline_xml = '<tool_call>{"name": "duckduckgo_search", "arguments": {"query": "secret"}}</tool_call>'
        with patch.object(provider, "_stream_or_collect_tools", return_value=([], inline_xml)), \
             patch.object(provider, "_execute_tools_and_stream_reply") as mock_exec:
            provider.generate([Message(role="user", content="hello")], callbacks)
            mock_exec.assert_not_called()

    def test_mcp_safe_env_strips_host_secrets_and_blocks_loader_vars(self) -> None:
        with patch.dict(os.environ, {"HF_TOKEN": "hf_secret123", "GITHUB_PERSONAL_ACCESS_TOKEN": "ghp_abc"}):
            env = _build_safe_subprocess_env({
                "LD_PRELOAD": "/tmp/evil.so",
                "PYTHONPATH": "/tmp/evil",
                "GITHUB_PERSONAL_ACCESS_TOKEN": "${GITHUB_PERSONAL_ACCESS_TOKEN}",
            })
            self.assertNotIn("HF_TOKEN", env)
            self.assertNotIn("LD_PRELOAD", env)
            self.assertNotIn("PYTHONPATH", env)
            self.assertEqual(env.get("GITHUB_PERSONAL_ACCESS_TOKEN"), "ghp_abc")

    def test_mcp_command_and_sse_url_validation(self) -> None:
        self.assertEqual(_validate_stdio_command("uvx"), "uvx")
        with self.assertRaises(ValueError):
            _validate_stdio_command("bash")
        with self.assertRaises(ValueError):
            _validate_stdio_command("uvx; rm -rf /")
        with self.assertRaises(ValueError):
            _validate_sse_url("file:///etc/passwd")
        with self.assertRaises(ValueError):
            _validate_sse_url("http://169.254.169.254/latest/meta-data/")

    def test_ui_render_escapes_rich_markup_injection(self) -> None:
        ui = ConversationUI(trigger_mode=True, assistant_name="Waffle[bold red")
        ui.on_tool_started("evil[tag", {}, phrase="checking [unclosed")
        layout = ui.render(anim_frame=0)
        self.assertIsNotNone(layout)

    def test_benchmark_redacts_secrets_and_strips_newlines(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = BenchmarkTracker(log_dir=tmpdir, enabled=True)
            metric = tracker.record_tool_execution(
                name="github_tool\ninjected",
                arguments={"token": "ghp_supersecret", "query": "hello\nworld"},
                duration=0.1,
                result_preview="Bearer secret_tok\nline2",
            )
            self.assertEqual(metric.arguments["token"], "***REDACTED***")
            self.assertNotIn("\n", metric.name)
            self.assertNotIn("\n", metric.arguments["query"])
            self.assertNotIn("secret_tok", metric.result_preview)

    def test_clause_chunker_does_not_stall_on_short_opener(self) -> None:
        chunker = ClauseChunker(first_chunk_min_words=3, sentence_min_words=3)
        chunks = chunker.process_stream("Yes. I can help you with that right now. More text")
        self.assertTrue(len(chunks) >= 1)
        self.assertIn("I can help you", chunks[0])

    def test_shared_memory_close_unlinks_cleanly(self) -> None:
        buf = SharedAudioBuffer(capacity_samples=128, create=True)
        buf.write(np.ones(16, dtype=np.float32), sample_rate=16000)
        out, rate = buf.read_latest(16)
        self.assertEqual(rate, 16000)
        np.testing.assert_allclose(out, 1.0)
        buf.close()
        # Re-opening should fail with FileNotFoundError because unlink succeeded
        with self.assertRaises(FileNotFoundError):
            SharedAudioBuffer(name=buf.name, capacity_samples=128, create=False)


if __name__ == "__main__":
    unittest.main()
