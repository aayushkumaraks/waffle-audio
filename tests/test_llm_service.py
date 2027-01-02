"""Unit tests for services/llm/src/llm_service.py and services/llm/app.py."""
from __future__ import annotations

import unittest
from unittest.mock import MagicMock
from models import Message
from services.llm.src.llm_service import (
    LLMListener,
    LLMService,
    ServiceAlreadyStarted,
    ServiceNotStarted,
)


class TestLLMService(unittest.TestCase):
    def test_llm_service_lifecycle_and_errors(self) -> None:
        mock_provider = MagicMock()
        service = LLMService(mock_provider)

        # Not started operations raise ServiceNotStarted
        with self.assertRaises(ServiceNotStarted):
            service.generate([Message(role="user", content="Hi")])
        with self.assertRaises(ServiceNotStarted):
            service.stop()

        service.start()
        self.assertTrue(service._started)
        mock_provider.start.assert_called_once()

        # Double start raises ServiceAlreadyStarted
        with self.assertRaises(ServiceAlreadyStarted):
            service.start()

        # Stop service
        service.stop()
        self.assertFalse(service._started)
        mock_provider.stop.assert_called_once()

    def test_llm_service_listener_forwarding(self) -> None:
        mock_provider = MagicMock()
        service = LLMService(mock_provider)

        class DummyListener(LLMListener):
            def __init__(self) -> None:
                self.started = False
                self.updated_text = ""
                self.completed_text = ""
                self.tool_started_called = False
                self.tool_completed_called = False
                self.followup_recorded = False

            def on_generation_started(self) -> None:
                self.started = True

            def on_generation_updated(self, text: str) -> None:
                self.updated_text = text

            def on_generation_completed(self, text: str) -> None:
                self.completed_text = text

            def on_tool_started(
                self, tool_name: str, arguments: dict, phrase: str | None = None
            ) -> None:
                self.tool_started_called = True

            def on_tool_completed(
                self,
                tool_name: str,
                result: str,
                duration: float = 0.0,
                fallback: bool = False,
                server: str = "mcp",
            ) -> None:
                self.tool_completed_called = True

            def record_followup_llm(self, first_token_dur: float, full_dur: float) -> None:
                self.followup_recorded = True

        listener = DummyListener()
        service.add_listener(listener)
        self.assertIn(listener, service._listeners)

        # Trigger callbacks
        service.on_generation_started()
        self.assertTrue(listener.started)

        service.on_generation_updated("token chunk")
        self.assertEqual(listener.updated_text, "token chunk")

        service.on_generation_completed("final text")
        self.assertEqual(listener.completed_text, "final text")

        service.on_tool_started("test_tool", {"arg": "val"}, "searching...")
        self.assertTrue(listener.tool_started_called)

        service.on_tool_completed("test_tool", "result", duration=0.5, fallback=False, server="mcp")
        self.assertTrue(listener.tool_completed_called)

        service.record_followup_llm(0.2, 0.8)
        self.assertTrue(listener.followup_recorded)

        service.remove_listener(listener)
        self.assertNotIn(listener, service._listeners)

    def test_llm_service_interrupt(self) -> None:
        mock_provider = MagicMock()
        service = LLMService(mock_provider)
        service._generation_queue.put([Message(role="user", content="Pending")])

        service.interrupt()
        mock_provider.abort.assert_called_once()
        self.assertTrue(service._generation_queue.empty())

    def test_llm_app_console_listener(self) -> None:
        from services.llm.app import ConsoleListener
        listener = ConsoleListener()
        listener.on_generation_started()
        listener.on_generation_updated("chunk")
        listener.on_generation_completed("final")

    def test_llm_service_notifies_listeners_on_generation_error(self) -> None:
        import threading
        from services.llm.src.llm_provider import LLMProviderError

        mock_provider = MagicMock()
        mock_provider.generate.side_effect = LLMProviderError("timeout")
        service = LLMService(mock_provider)

        err_event = threading.Event()
        errors: list[str] = []

        class ErrorListener(LLMListener):
            def on_generation_started(self) -> None:
                pass

            def on_generation_updated(self, text: str) -> None:
                pass

            def on_generation_completed(self, text: str) -> None:
                pass

            def on_generation_error(self, error: str) -> None:
                errors.append(error)
                err_event.set()

        listener = ErrorListener()
        service.add_listener(listener)
        service.start()
        try:
            service.generate([Message(role="user", content="Hi")])
            self.assertTrue(err_event.wait(timeout=2.0))
        finally:
            service.stop()

        self.assertEqual(errors, ["timeout"])

    def test_on_tool_started_forwards_filler_category_and_emotion(self) -> None:
        service = LLMService(MagicMock())

        modern_calls: list[tuple] = []
        legacy_calls: list[tuple] = []

        class ModernListener(LLMListener):
            def on_generation_started(self) -> None:
                pass

            def on_generation_updated(self, text: str) -> None:
                pass

            def on_generation_completed(self, text: str) -> None:
                pass

            def on_tool_started(
                self,
                tool_name: str,
                arguments: dict,
                phrase: str | None = None,
                filler_category: str = "",
                filler_emotion: str = "",
            ) -> None:
                modern_calls.append((tool_name, arguments, phrase, filler_category, filler_emotion))

        class LegacyListener(LLMListener):
            def on_generation_started(self) -> None:
                pass

            def on_generation_updated(self, text: str) -> None:
                pass

            def on_generation_completed(self, text: str) -> None:
                pass

            def on_tool_started(
                self, tool_name: str, arguments: dict, phrase: str | None = None
            ) -> None:
                legacy_calls.append((tool_name, arguments, phrase))

        service.add_listener(ModernListener())
        service.add_listener(LegacyListener())
        service.on_tool_started(
            "duckduckgo_search",
            {"query": "weather"},
            "let me check.",
            filler_category="weather",
            filler_emotion="curious",
        )

        self.assertEqual(
            modern_calls,
            [("duckduckgo_search", {"query": "weather"}, "let me check.", "weather", "curious")],
        )
        self.assertEqual(
            legacy_calls,
            [("duckduckgo_search", {"query": "weather"}, "let me check.")],
        )


class TestLLMProviderTier1Optimizations(unittest.TestCase):
    def test_system_prompt_static_prefix_identical_across_minutes(self) -> None:
        from datetime import datetime
        from unittest.mock import patch
        from services.llm.src.llm_provider import LLMProvider

        with patch("services.llm.src.llm_provider.datetime") as mock_dt:
            mock_dt.now.return_value = datetime(2026, 12, 31, 10, 1, 0)
            prompt_m1 = LLMProvider._build_default_system_prompt(
                assistant_name="Waffle",
                user_name="Alex",
                user_location="New Delhi",
                user_timezone="UTC",
            )
            mock_dt.now.return_value = datetime(2026, 12, 31, 10, 2, 0)
            prompt_m2 = LLMProvider._build_default_system_prompt(
                assistant_name="Waffle",
                user_name="Alex",
                user_location="New Delhi",
                user_timezone="UTC",
            )

        self.assertEqual(prompt_m1, prompt_m2)
        self.assertNotIn("Current date and time:", prompt_m1)

    def test_default_tool_and_followup_prompts_share_static_prefix(self) -> None:
        from services.llm.src.llm_provider import LLMProvider

        kwargs = {
            "assistant_name": "Waffle",
            "user_name": "Alex",
            "user_location": "New Delhi",
            "user_timezone": "UTC",
        }
        prefix = LLMProvider._build_static_system_prefix(**kwargs)
        default_prompt = LLMProvider._build_default_system_prompt(**kwargs)
        tool_prompt = LLMProvider._build_tool_system_prompt(**kwargs)
        followup_prompt = LLMProvider._build_followup_system_prompt(**kwargs)

        self.assertTrue(default_prompt.startswith(prefix))
        self.assertTrue(tool_prompt.startswith(prefix))
        self.assertTrue(followup_prompt.startswith(prefix))
        self.assertIn("SPEECH RULES", prefix)

    def test_build_request_injects_time_context_only_when_needed(self) -> None:
        from services.llm.src.llm_provider import LLMProvider, LLMProviderConfig

        provider = LLMProvider(LLMProviderConfig(assistant_name="Waffle", user_timezone="UTC"))

        time_msg = Message(role="user", content="What time is it right now?")
        req_time = provider._build_request([time_msg])
        self.assertNotIn("Current date and time:", req_time["messages"][0]["content"])
        self.assertIn("[Current date and time:", req_time["messages"][-1]["content"])
        # Must not mutate original Message object
        self.assertEqual(time_msg.content, "What time is it right now?")

        plain_msg = Message(role="user", content="Tell me a joke")
        req_plain = provider._build_request([plain_msg])
        self.assertNotIn("Current date and time:", req_plain["messages"][0]["content"])
        self.assertEqual(req_plain["messages"][-1]["content"], "Tell me a joke")

    def _make_dummy_callbacks(self):
        from services.llm.src.llm_provider import LLMCallbacks

        class DummyCallbacks(LLMCallbacks):
            def __init__(self) -> None:
                self.started = False
                self.updates: list[str] = []
                self.completed = False

            def on_generation_started(self) -> None:
                self.started = True

            def on_generation_updated(self, text: str) -> None:
                self.updates.append(text)

            def on_generation_completed(self, text: str) -> None:
                self.completed = True

        return DummyCallbacks()

    def test_stream_with_tools_starts_before_25_chars_for_normal_reply(self) -> None:
        import json
        from unittest.mock import patch
        from services.llm.src.llm_provider import LLMProvider, LLMProviderConfig

        provider = LLMProvider(LLMProviderConfig(tools_enabled=True), tool_manager=MagicMock())
        callbacks = self._make_dummy_callbacks()

        reply = "It is sunny today in Paris and warm."
        chunks = [reply[i:i + 6] for i in range(0, len(reply), 6)]
        lines = [json.dumps({"message": {"content": c}}) for c in chunks]

        mock_response = MagicMock()
        mock_response.iter_lines.return_value = lines
        mock_response.__enter__.return_value = mock_response

        payload = {
            "messages": [],
            "tools": [{"type": "function", "function": {"name": "duckduckgo_search"}}],
        }
        with patch.object(provider._client, "stream", return_value=mock_response):
            tool_calls, content = provider._stream_or_collect_tools(payload, callbacks)

        self.assertEqual(tool_calls, [])
        self.assertEqual(content, reply)
        self.assertTrue(callbacks.started)
        self.assertTrue(callbacks.completed)
        self.assertGreaterEqual(len(callbacks.updates), 1)
        self.assertLess(len(callbacks.updates[0]), 30)

    def test_stream_with_tools_suppresses_inline_json_and_xml_tool_calls(self) -> None:
        import json
        from unittest.mock import patch
        from services.llm.src.llm_provider import LLMProvider, LLMProviderConfig

        provider = LLMProvider(LLMProviderConfig(tools_enabled=True), tool_manager=MagicMock())
        payload = {
            "messages": [],
            "tools": [{"type": "function", "function": {"name": "duckduckgo_search"}}],
        }

        for sample in (
            '<tool_call>{"name": "duckduckgo_search", "arguments": {"query": "news"}}</tool_call>',
            '{"name": "duckduckgo_search", "arguments": {"query": "news"}}',
        ):
            with self.subTest(sample=sample[:20]):
                callbacks = self._make_dummy_callbacks()
                chunks = [sample[i:i + 6] for i in range(0, len(sample), 6)]
                lines = [json.dumps({"message": {"content": c}}) for c in chunks]
                mock_response = MagicMock()
                mock_response.iter_lines.return_value = lines
                mock_response.__enter__.return_value = mock_response

                with patch.object(provider._client, "stream", return_value=mock_response):
                    tool_calls, _ = provider._stream_or_collect_tools(payload, callbacks)

                self.assertEqual(len(tool_calls), 1)
                self.assertFalse(callbacks.started)
                self.assertEqual(callbacks.updates, [])

    def test_stream_with_tools_suppresses_delayed_tool_promise(self) -> None:
        import json
        from unittest.mock import patch
        from services.llm.src.llm_provider import LLMProvider, LLMProviderConfig

        provider = LLMProvider(LLMProviderConfig(tools_enabled=True), tool_manager=MagicMock())
        callbacks = self._make_dummy_callbacks()

        promise = "Let me quickly search the web for the latest score right now."
        chunks = [promise[i:i + 6] for i in range(0, len(promise), 6)]
        lines = [json.dumps({"message": {"content": c}}) for c in chunks]

        mock_response = MagicMock()
        mock_response.iter_lines.return_value = lines
        mock_response.__enter__.return_value = mock_response

        payload = {
            "messages": [],
            "tools": [{"type": "function", "function": {"name": "duckduckgo_search"}}],
        }
        with patch.object(provider._client, "stream", return_value=mock_response):
            tool_calls, _ = provider._stream_or_collect_tools(payload, callbacks)

        self.assertEqual(tool_calls, [])
        self.assertFalse(callbacks.started)
        self.assertEqual(callbacks.updates, [])

    def test_warmup_prefills_static_system_prefix_with_think_false(self) -> None:
        from unittest.mock import patch
        from services.llm.src.llm_provider import LLMProvider, LLMProviderConfig

        provider = LLMProvider(
            LLMProviderConfig(assistant_name="Waffle", user_name="Alex", tools_enabled=False)
        )
        with patch.object(provider._client, "post") as mock_post:
            provider._warm_up()

        mock_post.assert_called_once()
        _, kwargs = mock_post.call_args
        payload = kwargs["json"]
        self.assertIs(payload["think"], False)
        self.assertIs(payload["stream"], False)
        self.assertEqual(payload["options"]["num_predict"], 1)
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertEqual(
            payload["messages"][0]["content"],
            provider._build_default_system_prompt(**provider._get_persona_kwargs()),
        )

    def test_past_meta_question_does_not_trigger_tool_intent(self) -> None:
        from services.llm.src.llm_provider import LLMProvider, LLMProviderConfig, has_tool_intent

        self.assertFalse(has_tool_intent("What did you search, by the way?"))
        self.assertFalse(has_tool_intent("What did you just check?"))

        provider = LLMProvider(LLMProviderConfig(tools_enabled=True), tool_manager=MagicMock())
        history = [
            Message(role="assistant", content="I searched for cafes."),
            Message(role="user", content="What did you search, by the way?"),
        ]
        self.assertFalse(provider._guess_tool_intent(history))

    def test_select_relevant_tools_preserves_mcp_tools_with_context_and_4char_keywords(self) -> None:
        from services.llm.src.llm_provider import select_relevant_tools

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "duckduckgo_search",
                    "description": "Search the web.",
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "weather_forecast",
                    "description": "Get weather forecast and rain probability.",
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_current_time",
                    "description": "Return the current local time.",
                },
            },
        ]

        selected_followup = select_relevant_tools(
            tools,
            "Yeah please do that",
            context_text="Can you check the weather and rain forecast?",
        )
        names_followup = {t["function"]["name"] for t in selected_followup}
        self.assertIn("weather_forecast", names_followup)

        selected_time = select_relevant_tools(tools, "What time is it?")
        names_time = {t["function"]["name"] for t in selected_time}
        self.assertIn("get_current_time", names_time)

    def test_select_relevant_tools_keeps_weather_forecast_slim_and_selects_stock_tool(
        self,
    ) -> None:
        from services.llm.src.llm_provider import has_tool_intent, select_relevant_tools

        tools = [
            {"type": "function", "function": {"name": "duckduckgo_search", "description": "Search the web."}},
            {"type": "function", "function": {"name": "get_stock_price", "description": "Get live stock price, ticker, quote."}},
            {"type": "function", "function": {"name": "get_weather_forecast", "description": "Get weather forecast."}},
            {"type": "function", "function": {"name": "geocode_location", "description": "Geocode a location."}},
            {"type": "function", "function": {"name": "interpret_weather_code", "description": "Interpret weather code."}},
            {"type": "function", "function": {"name": "batch_get_weather_forecasts", "description": "Batch weather forecast."}},
            {"type": "function", "function": {"name": "get_marine_forecast", "description": "Get marine weather forecast."}},
            {"type": "function", "function": {"name": "get_air_quality", "description": "Get air quality forecast."}},
        ]

        weather_names = {
            t["function"]["name"]
            for t in select_relevant_tools(tools, "How is the weather today?")
        }
        self.assertEqual(weather_names, {"duckduckgo_search", "get_weather_forecast"})

        self.assertTrue(has_tool_intent("What is the current Nvidia stock price?"))
        stock_names = {
            t["function"]["name"]
            for t in select_relevant_tools(tools, "What is the current Nvidia stock price?")
        }
        self.assertIn("get_stock_price", stock_names)
        self.assertIn("duckduckgo_search", stock_names)

    def test_select_core_and_relevant_tools_always_keeps_four_core_tools_and_excludes_bloat(
        self,
    ) -> None:
        from services.llm.src.llm_provider import select_core_and_relevant_tools

        tools = [
            {"type": "function", "function": {"name": "duckduckgo_search", "description": "Search the web."}},
            {"type": "function", "function": {"name": "get_stock_price", "description": "Get live stock price."}},
            {"type": "function", "function": {"name": "get_weather_forecast", "description": "Get weather forecast."}},
            {"type": "function", "function": {"name": "get_current_time", "description": "Get current time."}},
            {"type": "function", "function": {"name": "convert_time", "description": "Convert time between zones."}},
            {"type": "function", "function": {"name": "geocode_location", "description": "Geocode a location."}},
            {"type": "function", "function": {"name": "interpret_weather_code", "description": "Interpret weather code."}},
            {"type": "function", "function": {"name": "batch_get_weather_forecasts", "description": "Batch weather forecast."}},
            {"type": "function", "function": {"name": "get_air_quality", "description": "Get air quality forecast."}},
        ]

        core_expected = {
            "duckduckgo_search",
            "get_stock_price",
            "get_weather_forecast",
            "get_current_time",
        }
        casual_names = {
            t["function"]["name"]
            for t in select_core_and_relevant_tools(tools, "Hey, how's it going?")
        }
        self.assertEqual(casual_names, core_expected)

        aqi_names = {
            t["function"]["name"]
            for t in select_core_and_relevant_tools(tools, "What is the air quality right now?")
        }
        self.assertEqual(aqi_names, core_expected | {"get_air_quality"})

    def test_warmup_uses_tool_prompt_and_core_tools_when_tools_enabled(self) -> None:
        from unittest.mock import MagicMock, patch
        from services.llm.src.llm_provider import LLMProvider, LLMProviderConfig

        all_tools = [
            {"type": "function", "function": {"name": "duckduckgo_search", "description": "Search the web."}},
            {"type": "function", "function": {"name": "get_stock_price", "description": "Get live stock price."}},
            {"type": "function", "function": {"name": "get_weather_forecast", "description": "Get weather forecast."}},
            {"type": "function", "function": {"name": "get_current_time", "description": "Get current time."}},
            {"type": "function", "function": {"name": "interpret_weather_code", "description": "Interpret weather code."}},
            {"type": "function", "function": {"name": "batch_get_weather_forecasts", "description": "Batch weather forecast."}},
        ]
        mock_tm = MagicMock()
        mock_tm.get_ollama_tools.return_value = all_tools
        provider = LLMProvider(LLMProviderConfig(tools_enabled=True), tool_manager=mock_tm)

        with patch.object(provider._client, "post") as mock_post:
            provider._warm_up()
            mock_post.assert_called_once()
            sent = mock_post.call_args.kwargs["json"]
            self.assertIn("tools", sent)
            self.assertEqual(
                {t["function"]["name"] for t in sent["tools"]},
                {"duckduckgo_search", "get_stock_price", "get_weather_forecast", "get_current_time"},
            )
            self.assertIn("TOOL CALLING POLICY", sent["messages"][0]["content"])


class TestLLMProviderModelAwareToolCalling(unittest.TestCase):
    def _all_tools(self) -> list[dict]:
        return [
            {"type": "function", "function": {"name": "duckduckgo_search", "description": "Search the web."}},
            {"type": "function", "function": {"name": "get_stock_price", "description": "Get live stock price."}},
            {"type": "function", "function": {"name": "get_weather_forecast", "description": "Get weather forecast."}},
            {"type": "function", "function": {"name": "get_current_time", "description": "Get current time."}},
            {"type": "function", "function": {"name": "get_air_quality", "description": "Get air quality forecast."}},
        ]

    def _make_dummy_callbacks(self):
        from services.llm.src.llm_provider import LLMCallbacks

        class DummyCallbacks(LLMCallbacks):
            def on_generation_started(self) -> None:
                pass

            def on_generation_updated(self, text: str) -> None:
                pass

            def on_generation_completed(self, text: str) -> None:
                pass

        return DummyCallbacks()

    def test_parse_model_parameter_size_b(self) -> None:
        from services.llm.src.llm_provider import parse_model_parameter_size_b

        cases = [
            ("qwen3.5:4b", 4.0),
            ("qwen3.5:4b-q4_K_M", 4.0),
            ("4.3B", 4.3),
            ("7.6B", 7.6),
            ("llama3.2:3b", 3.0),
            ("qwen3:1.7b", 1.7),
            ("qwen2.5:0.5b", 0.5),
            ("smollm2:360m", 0.36),
            ("500M", 0.5),
            ("qwen3:30b-a3b", 30.0),
            ("gemma3n:e4b", 4.0),
            ("gemma3n:e2b", 2.0),
            ("mixtral:8x7b", 56.0),
            ("mistral:latest", None),
            ("", None),
            (None, None),
        ]
        for model_str, expected in cases:
            with self.subTest(model_str=model_str):
                result = parse_model_parameter_size_b(model_str)
                if expected is None:
                    self.assertIsNone(result)
                else:
                    self.assertAlmostEqual(result, expected, places=4)

    def test_uses_llm_tool_decision_auto_and_overrides(self) -> None:
        from services.llm.src.llm_provider import LLMProvider, LLMProviderConfig

        # >= 4B -> llm
        p_4b = LLMProvider(LLMProviderConfig(model="qwen3.5:4b", tool_decision_mode="auto"))
        self.assertTrue(p_4b.uses_llm_tool_decision())
        self.assertEqual(p_4b.effective_tool_decision_mode, "llm")

        p_8b = LLMProvider(LLMProviderConfig(model="qwen3:8b", tool_decision_mode="auto"))
        self.assertTrue(p_8b.uses_llm_tool_decision())
        self.assertEqual(p_8b.effective_tool_decision_mode, "llm")

        # < 4B -> regex
        p_3b = LLMProvider(LLMProviderConfig(model="llama3.2:3b", tool_decision_mode="auto"))
        self.assertFalse(p_3b.uses_llm_tool_decision())
        self.assertEqual(p_3b.effective_tool_decision_mode, "regex")

        p_1_7b = LLMProvider(LLMProviderConfig(model="qwen3:1.7b", tool_decision_mode="auto"))
        self.assertFalse(p_1_7b.uses_llm_tool_decision())
        self.assertEqual(p_1_7b.effective_tool_decision_mode, "regex")

        # Unknown size defaults conservatively to regex
        p_unknown = LLMProvider(LLMProviderConfig(model="custom-alias:latest", tool_decision_mode="auto"))
        self.assertIsNone(p_unknown.detected_model_params_b)
        self.assertFalse(p_unknown.uses_llm_tool_decision())
        self.assertEqual(p_unknown.effective_tool_decision_mode, "regex")

        # Explicit overrides
        p_force_llm = LLMProvider(LLMProviderConfig(model="qwen3:1.7b", tool_decision_mode="llm"))
        self.assertTrue(p_force_llm.uses_llm_tool_decision())
        self.assertEqual(p_force_llm.effective_tool_decision_mode, "llm")

        p_force_regex = LLMProvider(LLMProviderConfig(model="qwen3:8b", tool_decision_mode="regex"))
        self.assertFalse(p_force_regex.uses_llm_tool_decision())
        self.assertEqual(p_force_regex.effective_tool_decision_mode, "regex")

        # Custom threshold
        p_4b_thresh7 = LLMProvider(
            LLMProviderConfig(model="qwen3.5:4b", tool_decision_mode="auto", llm_tool_min_params_b=7.0)
        )
        self.assertFalse(p_4b_thresh7.uses_llm_tool_decision())
        p_8b_thresh7 = LLMProvider(
            LLMProviderConfig(model="qwen3:8b", tool_decision_mode="auto", llm_tool_min_params_b=7.0)
        )
        self.assertTrue(p_8b_thresh7.uses_llm_tool_decision())

    def test_probe_model_metadata_from_api_show(self) -> None:
        from unittest.mock import patch
        import httpx
        from services.llm.src.llm_provider import LLMProvider, LLMProviderConfig

        # Case 1: details.parameter_size -> 7.6B -> llm
        provider = LLMProvider(
            LLMProviderConfig(model="custom-alias:latest", tool_decision_mode="auto"),
            tool_manager=MagicMock(),
        )
        ver_resp = MagicMock()
        ver_resp.raise_for_status.return_value = None
        show_resp = MagicMock()
        show_resp.raise_for_status.return_value = None
        show_resp.json.return_value = {"details": {"parameter_size": "7.6B"}}

        with (
            patch.object(provider._client, "get", return_value=ver_resp),
            patch.object(provider._client, "post", return_value=show_resp),
            patch.object(provider, "_warm_up"),
        ):
            provider.start()
            provider.stop()

        self.assertAlmostEqual(provider.detected_model_params_b, 7.6, places=2)
        self.assertTrue(provider.uses_llm_tool_decision())

        # Case 2: model_info.general.parameter_count -> 3.2B -> regex
        provider2 = LLMProvider(
            LLMProviderConfig(model="custom-alias:latest", tool_decision_mode="auto"),
            tool_manager=MagicMock(),
        )
        show_resp2 = MagicMock()
        show_resp2.raise_for_status.return_value = None
        show_resp2.json.return_value = {"model_info": {"general.parameter_count": 3_200_000_000}}

        with (
            patch.object(provider2._client, "get", return_value=ver_resp),
            patch.object(provider2._client, "post", return_value=show_resp2),
            patch.object(provider2, "_warm_up"),
        ):
            provider2.start()
            provider2.stop()

        self.assertAlmostEqual(provider2.detected_model_params_b, 3.2, places=2)
        self.assertFalse(provider2.uses_llm_tool_decision())

        # Case 3: /api/show fails -> start() succeeds and preserves name-parsed size
        provider3 = LLMProvider(
            LLMProviderConfig(model="qwen3.5:4b", tool_decision_mode="auto"),
            tool_manager=MagicMock(),
        )
        with (
            patch.object(provider3._client, "get", return_value=ver_resp),
            patch.object(provider3._client, "post", side_effect=httpx.ConnectError("unreachable")),
            patch.object(provider3, "_warm_up"),
        ):
            provider3.start()
            provider3.stop()

        self.assertAlmostEqual(provider3.detected_model_params_b, 4.0, places=2)
        self.assertTrue(provider3.uses_llm_tool_decision())

    def test_generate_and_warmup_for_small_model_uses_regex_gating(self) -> None:
        from unittest.mock import patch
        from services.llm.src.llm_provider import LLMProvider, LLMProviderConfig

        mock_tm = MagicMock()
        mock_tm.get_ollama_tools.return_value = self._all_tools()
        mock_tm.installed_tool_names = set()
        provider = LLMProvider(
            LLMProviderConfig(model="llama3.2:3b", tools_enabled=True, tool_decision_mode="auto"),
            tool_manager=mock_tm,
        )
        callbacks = self._make_dummy_callbacks()

        # Casual prompt: NO tools, default system prompt
        with patch.object(provider, "_stream_or_collect_tools", return_value=([], "Why did the chicken...")) as mock_stream:
            provider.generate([Message(role="user", content="Tell me a joke")], callbacks)
            payload = mock_stream.call_args[0][0]
            self.assertNotIn("tools", payload)
            self.assertNotIn("TOOL CALLING POLICY", payload["messages"][0]["content"])

        # Tool-intent prompt: select_relevant_tools and tool prompt
        with patch.object(provider, "_stream_or_collect_tools", return_value=([], "Checking weather.")) as mock_stream:
            provider.generate([Message(role="user", content="What is the weather in Paris?")], callbacks)
            payload = mock_stream.call_args[0][0]
            self.assertIn("tools", payload)
            names = {t["function"]["name"] for t in payload["tools"]}
            self.assertEqual(names, {"duckduckgo_search", "get_weather_forecast"})
            self.assertIn("TOOL CALLING POLICY", payload["messages"][0]["content"])

        # Warm-up: NO tools, default system prompt
        with patch.object(provider._client, "post") as mock_post:
            provider._warm_up()
            mock_post.assert_called_once()
            sent = mock_post.call_args.kwargs["json"]
            self.assertNotIn("tools", sent)
            self.assertNotIn("TOOL CALLING POLICY", sent["messages"][0]["content"])

    def test_generate_and_warmup_for_4b_plus_model_uses_native_llm_tools(self) -> None:
        from unittest.mock import patch
        from services.llm.src.llm_provider import LLMProvider, LLMProviderConfig

        mock_tm = MagicMock()
        mock_tm.get_ollama_tools.return_value = self._all_tools()
        mock_tm.installed_tool_names = set()
        provider = LLMProvider(
            LLMProviderConfig(model="qwen3.5:4b", tools_enabled=True, tool_decision_mode="auto"),
            tool_manager=mock_tm,
        )
        callbacks = self._make_dummy_callbacks()
        expected_core = {
            "duckduckgo_search",
            "get_stock_price",
            "get_weather_forecast",
            "get_current_time",
        }

        # Casual prompt: still includes slim core tools + policy so LLM decides natively
        with patch.object(provider, "_stream_or_collect_tools", return_value=([], "Why did the chicken...")) as mock_stream:
            provider.generate([Message(role="user", content="Tell me a joke")], callbacks)
            payload = mock_stream.call_args[0][0]
            self.assertIn("tools", payload)
            names = {t["function"]["name"] for t in payload["tools"]}
            self.assertEqual(names, expected_core)
            self.assertIn("TOOL CALLING POLICY", payload["messages"][0]["content"])

        # Warm-up: includes core tools + tool prompt
        with patch.object(provider._client, "post") as mock_post:
            provider._warm_up()
            mock_post.assert_called_once()
            sent = mock_post.call_args.kwargs["json"]
            self.assertIn("tools", sent)
            names = {t["function"]["name"] for t in sent["tools"]}
            self.assertEqual(names, expected_core)
            self.assertIn("TOOL CALLING POLICY", sent["messages"][0]["content"])


if __name__ == "__main__":
    unittest.main()
