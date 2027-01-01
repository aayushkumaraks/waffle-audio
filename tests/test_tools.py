"""Unit tests for MCP tool integration, DuckDuckGo search fallback, and ToolManager."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from models import Message
from services.llm.src.llm_provider import (
    LLMCallbacks,
    LLMProvider,
    LLMProviderConfig,
    has_tool_call_keyword,
)
from services.tools import (
    DuckDuckGoSearch,
    MCPServerConfig,
    MCPToolDefinition,
    PhraseManager,
    ToolManager,
)



class TestDuckDuckGoSearch(unittest.TestCase):
    def test_empty_query_returns_message(self) -> None:
        searcher = DuckDuckGoSearch()
        result = searcher.search("")
        self.assertIn("No search query provided", result)

    @patch("services.tools.src.search.DDGS")
    def test_successful_search_formatting(self, mock_ddgs_class: MagicMock) -> None:
        mock_instance = MagicMock()
        mock_instance.text.return_value = [
            {"title": "Result One", "body": "Snippet 1 text"},
            {"title": "Result Two", "body": "Snippet 2 text"},
        ]
        mock_instance.__enter__.return_value = mock_instance
        mock_ddgs_class.return_value = mock_instance

        searcher = DuckDuckGoSearch(max_results=2)
        res = searcher.search("test query")

        self.assertIn("Search results for 'test query':", res)
        self.assertIn("1. Result One: Snippet 1 text", res)
        self.assertIn("2. Result Two: Snippet 2 text", res)

    @patch("services.tools.src.search.DDGS")
    def test_search_error_handling(self, mock_ddgs_class: MagicMock) -> None:
        mock_instance = MagicMock()
        mock_instance.text.side_effect = RuntimeError("Network timeout")
        mock_instance.__enter__.return_value = mock_instance
        mock_ddgs_class.return_value = mock_instance

        searcher = DuckDuckGoSearch()
        res = searcher.search("bad query")
        self.assertIn("DuckDuckGo search encountered an issue", res)

    def test_query_cleaning_and_news_detection(self) -> None:
        from services.tools.src.search import clean_conversational_query, is_news_query
        self.assertTrue(is_news_query("latest news in New Delhi"))
        self.assertTrue(is_news_query("breaking headlines"))
        self.assertFalse(is_news_query("who is the president"))

        cleaned = clean_conversational_query("Who is the Prime Minister of United Kingdom right now?")
        self.assertEqual(cleaned, "Prime Minister of United Kingdom")

        cleaned_tool = clean_conversational_query("Tool call, check the latest news in New Delhi")
        self.assertEqual(cleaned_tool, "latest news in New Delhi")

        cleaned_web = clean_conversational_query("Check the web for latest news in New Delhi")
        self.assertEqual(cleaned_web, "latest news in New Delhi")

        cleaned_search = clean_conversational_query("Search the web for Python 3.13")
        self.assertEqual(cleaned_search, "Python 3.13")

        cleaned_find = clean_conversational_query("Find recent news about space")
        self.assertEqual(cleaned_find, "news about space")

    @patch("services.tools.src.search.DDGS")
    def test_news_query_routes_to_ddgs_news(self, mock_ddgs_class: MagicMock) -> None:
        mock_instance = MagicMock()
        mock_instance.news.return_value = [
            {"title": "Delhi News", "body": "Delhi property tax reform update."}
        ]
        mock_instance.__enter__.return_value = mock_instance
        mock_ddgs_class.return_value = mock_instance

        searcher = DuckDuckGoSearch()
        res = searcher.search("latest news in New Delhi")
        self.assertIn("Delhi News: Delhi property tax reform update.", res)
        mock_instance.news.assert_called()

    @patch("services.tools.src.search.DDGS")
    def test_retry_on_initial_failure_with_cleaned_query(self, mock_ddgs_class: MagicMock) -> None:
        mock_instance = MagicMock()
        # First call fails with 'No results found.', second call with cleaned query succeeds
        def side_effect(query, **kwargs):
            if "right now" in query:
                raise Exception("No results found.")
            return [{"title": "UK PM", "body": "The Prime Minister of the United Kingdom."}]

        mock_instance.text.side_effect = side_effect
        mock_instance.__enter__.return_value = mock_instance
        mock_ddgs_class.return_value = mock_instance

        searcher = DuckDuckGoSearch()
        res = searcher.search("Prime Minister of United Kingdom right now")
        self.assertIn("UK PM: The Prime Minister of the United Kingdom.", res)

    def test_location_injection_avoids_duplicate_when_comma_differs(self) -> None:
        from services.tools.src.search import _location_present

        self.assertTrue(_location_present("current weather New Delhi India", "New Delhi, India"))
        self.assertTrue(_location_present("weather in New Delhi today", "New Delhi, India"))
        self.assertFalse(_location_present("current weather", "New Delhi, India"))

    @patch("services.tools.src.search.DDGS")
    def test_search_uses_configured_backend_and_falls_back_to_auto(self, mock_ddgs_class: MagicMock) -> None:
        seen_backends: list[str | None] = []

        def side_effect(query, **kwargs):
            seen_backends.append(kwargs.get("backend"))
            if kwargs.get("backend") != "auto":
                raise RuntimeError("fast backend failed")
            return [{"title": "Fallback", "body": "Recovered via auto"}]

        mock_instance = MagicMock()
        mock_instance.text.side_effect = side_effect
        mock_instance.__enter__.return_value = mock_instance
        mock_ddgs_class.return_value = mock_instance

        searcher = DuckDuckGoSearch(backend="yahoo,duckduckgo")
        res = searcher.search("sample query")
        self.assertIn("Recovered via auto", res)
        self.assertIn("yahoo,duckduckgo", seen_backends)
        self.assertIn("auto", seen_backends)


class TestToolManager(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.config_path = Path(self.tmp_dir.name) / "mcp_servers.json"
        self.config_path.write_text(json.dumps({"mcpServers": {}}))

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_schema_includes_duckduckgo_when_enabled(self) -> None:
        manager = ToolManager(config_path=self.config_path, enable_search=True, enable_tools=True)
        tools = manager.get_ollama_tools()

        names = [t["function"]["name"] for t in tools]
        self.assertIn("duckduckgo_search", names)

    def test_schema_empty_when_tools_disabled(self) -> None:
        manager = ToolManager(config_path=self.config_path, enable_tools=False)
        tools = manager.get_ollama_tools()
        self.assertEqual(tools, [])

    def test_execute_duckduckgo_search(self) -> None:
        manager = ToolManager(config_path=self.config_path)
        with patch.object(manager.search, "search", return_value="Mocked search answer") as mock_search:
            res = manager.execute_tool("duckduckgo_search", {"query": "weather in Tokyo"})
            mock_search.assert_called_once_with("weather in Tokyo")
            self.assertEqual(res, "Mocked search answer")

    def test_fallback_to_duckduckgo_when_tool_not_installed(self) -> None:
        """When user asks for a function that has no installed tool, automatically fall back to DDG search."""
        manager = ToolManager(config_path=self.config_path)
        with patch.object(manager.search, "search", return_value="DDG web results for weather") as mock_search:
            res = manager.execute_tool("get_weather", {"location": "London"})
            mock_search.assert_called_once()
            self.assertIn("No installed tool matching function 'get_weather'", res)
            self.assertIn("DDG web results for weather", res)

    def test_fallback_to_duckduckgo_when_installed_tool_fails(self) -> None:
        """When an installed tool encounters a runtime error, fall back to DuckDuckGo search."""
        manager = ToolManager(config_path=self.config_path)
        server_cfg = MCPServerConfig(name="broken_server", command="broken")
        tool_def = MCPToolDefinition(
            name="broken_tool",
            description="A broken tool",
            input_schema={"type": "object"},
            server_name="broken_server",
        )
        manager._tools["broken_tool"] = (server_cfg, tool_def)

        with patch.object(manager.mcp_client, "call_tool_sync", side_effect=Exception("Connection refused")):
            with patch.object(manager.search, "search", return_value="Fallback search results") as mock_search:
                res = manager.execute_tool("broken_tool", {"query": "fallback test"})
                mock_search.assert_called_once()
                self.assertIn("broken_tool' error: Connection refused", res)
                self.assertIn("Fallback DuckDuckGo Search", res)

    def test_fallback_to_duckduckgo_when_tool_returns_unhelpful_result(self) -> None:
        """When an installed tool returns unknown code or error string without exception, fall back to DuckDuckGo."""
        manager = ToolManager(config_path=self.config_path)
        server_cfg = MCPServerConfig(name="weather", command="weather_cmd")
        tool_def = MCPToolDefinition(
            name="batch_interpret_weather_codes",
            description="Interpret weather codes",
            input_schema={"type": "object"},
            server_name="weather",
        )
        manager._tools["batch_interpret_weather_codes"] = (server_cfg, tool_def)

        unhelpful_response = '{"results": [{"code": 76, "description": "Unknown weather code: 76"}]}'
        with patch.object(manager.mcp_client, "call_tool_sync", return_value=unhelpful_response):
            with patch.object(manager.search, "search", return_value="Current weather in New Delhi is 28C") as mock_search:
                res = manager.execute_tool("batch_interpret_weather_codes", {"weather_codes": "76"})
                mock_search.assert_called_once()
                self.assertEqual(res, "Current weather in New Delhi is 28C")

    def test_add_and_remove_server(self) -> None:
        manager = ToolManager(config_path=self.config_path)

        # Mock list_tools_sync on mcp_client
        mock_tools = [
            MCPToolDefinition(
                name="test_tool",
                description="Test description",
                input_schema={"type": "object"},
                server_name="test_server",
            )
        ]
        with patch.object(manager.mcp_client, "list_tools_sync", return_value=mock_tools):
            discovered = manager.add_server(
                name="test_server",
                command="uvx",
                args=["test-pkg"],
            )
            self.assertEqual(discovered, ["test_tool"])

        # Check that config file was updated
        data = json.loads(self.config_path.read_text())
        self.assertIn("test_server", data["mcpServers"])
        self.assertEqual(data["mcpServers"]["test_server"]["command"], "uvx")

        # Check remove
        self.assertTrue(manager.remove_server("test_server"))
        data_after = json.loads(self.config_path.read_text())
        self.assertNotIn("test_server", data_after["mcpServers"])

    def test_concurrent_mcp_discovery_is_parallel_and_isolates_errors(self) -> None:
        import time

        self.config_path.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "s1": {"command": "cmd1"},
                        "s2": {"command": "cmd2"},
                        "s3": {"command": "cmd3"},
                    }
                }
            )
        )
        manager = ToolManager(config_path=self.config_path, enable_tools=True)

        def fake_list_tools(server_cfg: MCPServerConfig):
            if server_cfg.name == "s2":
                raise RuntimeError("boom")
            time.sleep(0.15)
            return [
                MCPToolDefinition(
                    name=f"tool_{server_cfg.name}",
                    description=f"Tool for {server_cfg.name}",
                    input_schema={"type": "object"},
                    server_name=server_cfg.name,
                )
            ]

        with patch.object(manager.mcp_client, "list_tools_sync", side_effect=fake_list_tools):
            t0 = time.perf_counter()
            manager.initialize(force=True)
            elapsed = time.perf_counter() - t0

        self.assertLess(elapsed, 0.30)
        self.assertEqual(manager.installed_tool_names, {"tool_s1", "tool_s3"})

    def test_build_search_query_formats_intents_and_arguments(self) -> None:
        manager = ToolManager(config_path=self.config_path)

        # Explicit query key
        q1 = manager._build_search_query("duckduckgo_search", {"query": "weather in Tokyo"})
        self.assertEqual(q1, "weather in Tokyo")

        # Function name and location argument
        q2 = manager._build_search_query("get_current_weather", {"location": "New Delhi"})
        self.assertEqual(q2, "current weather New Delhi")

        # Stock ticker argument
        q3 = manager._build_search_query("get_stock_quote", {"ticker": "AAPL"})
        self.assertEqual(q3, "stock quote AAPL")

        # No arguments
        q4 = manager._build_search_query("get_time", {})
        self.assertEqual(q4, "time")


class DummyCallbacks(LLMCallbacks):
    def __init__(self) -> None:
        self.started = False
        self.updates: list[str] = []
        self.completed = False
        self.tools_started: list[tuple[str, dict]] = []
        self.tools_completed: list[tuple[str, str]] = []

    def on_generation_started(self) -> None:
        self.started = True

    def on_generation_updated(self, text: str) -> None:
        self.updates.append(text)

    def on_generation_completed(self, text: str) -> None:
        self.completed = True

    def on_tool_started(self, tool_name: str, arguments: dict) -> None:
        self.tools_started.append((tool_name, arguments))

    def on_tool_completed(self, tool_name: str, result: str) -> None:
        self.tools_completed.append((tool_name, result))


class TestLLMProviderToolCalling(unittest.TestCase):
    def test_detect_text_tool_calls(self) -> None:
        provider = LLMProvider(LLMProviderConfig(), tool_manager=MagicMock())

        # Test XML format
        xml_text = '<tool_call>{"name": "duckduckgo_search", "arguments": {"query": "current time"}}</tool_call>'
        calls = provider._detect_text_tool_calls(xml_text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "duckduckgo_search")
        self.assertEqual(calls[0]["function"]["arguments"], {"query": "current time"})

        # Test raw JSON format
        json_text = 'I will call: {"name": "get_stock", "arguments": {"ticker": "AAPL"}}'
        calls_json = provider._detect_text_tool_calls(json_text)
        self.assertEqual(len(calls_json), 1)
        self.assertEqual(calls_json[0]["function"]["name"], "get_stock")

    def test_should_fallback_to_ddg_search_detection(self) -> None:
        provider = LLMProvider(LLMProviderConfig(), tool_manager=MagicMock())

        messages = [Message(role="user", content="What is the stock price of Apple today?")]
        asst_refusal = "I do not have access to real-time information to check stock prices."
        self.assertTrue(provider._should_fallback_to_ddg_search(messages, asst_refusal))

        asst_normal = "Apples are a nutritious fruit grown across temperate regions."
        self.assertFalse(provider._should_fallback_to_ddg_search(messages, asst_normal))

    def test_has_tool_call_keyword(self) -> None:
        # Explicit tool directives
        self.assertTrue(has_tool_call_keyword("Tool call, what's the weather in London?"))
        self.assertTrue(has_tool_call_keyword("Can you do a tool-call to check time?"))
        self.assertTrue(has_tool_call_keyword("tool_call: check stock"))
        self.assertTrue(has_tool_call_keyword("use the tool to get time"))

        # Search phrases
        self.assertTrue(has_tool_call_keyword("search for latest news in New Delhi"))
        self.assertTrue(has_tool_call_keyword("search the web for python 3.13"))
        self.assertTrue(has_tool_call_keyword("can you search duckduckgo for restaurants"))
        self.assertTrue(has_tool_call_keyword("look up who won the award"))

        # Find recent phrases
        self.assertTrue(has_tool_call_keyword("find recent articles on artificial intelligence"))
        self.assertTrue(has_tool_call_keyword("find latest news about Mars"))

        # Check the web / real-time facts
        self.assertTrue(has_tool_call_keyword("check the web for open cafes"))
        self.assertTrue(has_tool_call_keyword("check online for ticket prices"))
        self.assertTrue(has_tool_call_keyword("check recent headlines"))
        self.assertTrue(has_tool_call_keyword("what is the weather in Seattle?"))
        self.assertTrue(has_tool_call_keyword("what time is it right now?"))
        self.assertTrue(has_tool_call_keyword("tell me today's date"))
        self.assertTrue(has_tool_call_keyword("Who is the Prime Minister of United Kingdom right now?"))

        # Installed tool names
        self.assertTrue(has_tool_call_keyword("can you run a sqlite query?", tool_names={"sqlite_query"}))
        self.assertTrue(has_tool_call_keyword("get current time please", tool_names={"get_current_time"}))

        # Standard conversational queries must NOT trigger tools (keeping context light)
        self.assertFalse(has_tool_call_keyword("Tell me a funny joke"))
        self.assertFalse(has_tool_call_keyword("How are you doing today?"))
        self.assertFalse(has_tool_call_keyword("Write a short poem about the ocean"))
        self.assertFalse(has_tool_call_keyword("Can you explain how transformers work?"))
        self.assertFalse(has_tool_call_keyword("What is the capital of France?"))
        self.assertFalse(has_tool_call_keyword("I need some tools for carpentry"))
        self.assertFalse(has_tool_call_keyword(""))
        self.assertFalse(has_tool_call_keyword(None))

    def test_generate_always_includes_core_tools_when_enabled_and_omits_when_disabled(self) -> None:
        all_tools = [
            {"type": "function", "function": {"name": "duckduckgo_search", "description": "Search the web."}},
            {"type": "function", "function": {"name": "get_stock_price", "description": "Get live stock price."}},
            {"type": "function", "function": {"name": "get_weather_forecast", "description": "Get weather forecast."}},
            {"type": "function", "function": {"name": "get_current_time", "description": "Get current time."}},
            {"type": "function", "function": {"name": "interpret_weather_code", "description": "Interpret weather code."}},
            {"type": "function", "function": {"name": "batch_get_weather_forecasts", "description": "Batch weather forecast."}},
            {"type": "function", "function": {"name": "geocode_location", "description": "Geocode a location."}},
        ]
        mock_tool_manager = MagicMock()
        mock_tool_manager.get_ollama_tools.return_value = all_tools
        provider = LLMProvider(LLMProviderConfig(tools_enabled=True), tool_manager=mock_tool_manager)
        callbacks = DummyCallbacks()

        expected_core = {
            "duckduckgo_search",
            "get_stock_price",
            "get_weather_forecast",
            "get_current_time",
        }
        for prompt in (
            "I wonder what's the Nvidia stock trading at right now?",
            "Not really, how's the traffic?",
        ):
            with self.subTest(prompt=prompt):
                with patch.object(provider, "_stream_or_collect_tools", return_value=([], "Ok.")) as mock_stream:
                    provider.generate([Message(role="user", content=prompt)], callbacks)
                    mock_stream.assert_called_once()
                    payload = mock_stream.call_args[0][0]
                    self.assertIn("tools", payload)
                    tool_names = {t["function"]["name"] for t in payload["tools"]}
                    self.assertEqual(tool_names, expected_core)
                    self.assertIn("TOOL CALLING POLICY", payload["messages"][0]["content"])

        disabled_tm = MagicMock()
        disabled_tm.get_ollama_tools.return_value = all_tools
        disabled_provider = LLMProvider(LLMProviderConfig(tools_enabled=False), tool_manager=disabled_tm)
        with patch.object(disabled_provider, "_stream_or_collect_tools", return_value=([], "Paris.")) as mock_stream:
            disabled_provider.generate([Message(role="user", content="What is the capital of France?")], callbacks)
            mock_stream.assert_called_once()
            payload = mock_stream.call_args[0][0]
            self.assertNotIn("tools", payload)
            self.assertNotIn("TOOL CALLING POLICY", payload["messages"][0]["content"])
            disabled_tm.get_ollama_tools.assert_not_called()

    def test_generate_includes_tools_when_keyword_present(self) -> None:
        mock_tool_manager = MagicMock()
        mock_tool_manager.get_ollama_tools.return_value = [{"type": "function", "function": {"name": "duckduckgo_search"}}]
        provider = LLMProvider(LLMProviderConfig(tools_enabled=True), tool_manager=mock_tool_manager)

        messages = [Message(role="user", content="Tool call, what is the weather in Paris?")]
        callbacks = DummyCallbacks()

        with patch.object(provider, "_stream_or_collect_tools", return_value=([], "It's sunny.")) as mock_stream:
            provider.generate(messages, callbacks)
            mock_stream.assert_called_once()
            payload = mock_stream.call_args[0][0]
            # Tools included
            self.assertIn("tools", payload)
            self.assertEqual(len(payload["tools"]), 1)
            # Tool prompt with tool calling policy included
            system_msg = payload["messages"][0]["content"]
            self.assertIn("TOOL CALLING POLICY", system_msg)
            mock_tool_manager.get_ollama_tools.assert_called_once()

    def test_generate_fallback_when_model_refuses_without_keyword(self) -> None:
        """When the model replies with a refusal regarding real-time info, it falls back to search."""
        mock_tool_manager = MagicMock()
        provider = LLMProvider(LLMProviderConfig(tools_enabled=True), tool_manager=mock_tool_manager)

        messages = [Message(role="user", content="Who won the game?")]
        callbacks = DummyCallbacks()

        with patch.object(
            provider,
            "_stream_or_collect_tools",
            return_value=([], "I do not have access to real-time news."),
        ), patch.object(provider, "_execute_tools_and_stream_reply") as mock_exec:
            provider.generate(messages, callbacks)
            mock_exec.assert_called_once()
            call_args = mock_exec.call_args[1]
            self.assertEqual(call_args["tool_calls"][0]["function"]["name"], "duckduckgo_search")
            self.assertEqual(call_args["tool_calls"][0]["function"]["arguments"], {"query": "Who won the game?"})

    def test_has_tool_intent_conversational_phrases(self) -> None:
        """Verify conversational lookups, follow-up checks, and references trigger tool intent."""
        self.assertTrue(has_tool_call_keyword("Yeah why don't we check for that"))
        self.assertTrue(has_tool_call_keyword("Can you look it up?"))
        self.assertTrue(has_tool_call_keyword("Can you search it right now"))
        self.assertTrue(has_tool_call_keyword("but I asked you to do previously"))
        self.assertTrue(has_tool_call_keyword("look that up for me"))
        self.assertTrue(has_tool_call_keyword("check it out please"))

    def test_llm_decides_not_to_call_tool_when_tools_provided(self) -> None:
        """When tool context is provided, if the LLM decides not to call a tool, its response is accepted as-is ('If not then good')."""
        mock_tool_manager = MagicMock()
        mock_tool_manager.get_ollama_tools.return_value = [{"type": "function", "function": {"name": "duckduckgo_search"}}]
        provider = LLMProvider(LLMProviderConfig(tools_enabled=True), tool_manager=mock_tool_manager)

        # User asked something that matches tool intent keyword
        messages = [Message(role="user", content="check the status of our conversation")]
        callbacks = DummyCallbacks()

        # LLM decides NOT to call any tool and replies directly
        with patch.object(
            provider,
            "_stream_or_collect_tools",
            return_value=([], "Our conversation is going very well!"),
        ) as mock_stream, patch.object(provider, "_execute_tools_and_stream_reply") as mock_exec:
            provider.generate(messages, callbacks)
            mock_stream.assert_called_once()
            # Tool context was provided to LLM
            payload = mock_stream.call_args[0][0]
            self.assertIn("tools", payload)
            # But since LLM decided not to call tools, no tool execution was forced
            mock_exec.assert_not_called()

    def test_guess_tool_intent_contextual_followups(self) -> None:
        """Verify _guess_tool_intent detects tool intent when user confirms an assistant search offer."""
        provider = LLMProvider(LLMProviderConfig(tools_enabled=True), tool_manager=MagicMock())

        # Context where assistant offered to look something up
        messages = [
            Message(role="user", content="What's going on today?"),
            Message(role="assistant", content="Would you like me to look up some positive news in your city?"),
            Message(role="user", content="And..."),
        ]
        self.assertTrue(provider._guess_tool_intent(messages))

        messages_affirmation = [
            Message(role="user", content="What's going on today?"),
            Message(role="assistant", content="Shall I search for recent events?"),
            Message(role="user", content="why don't we"),
        ]
        self.assertTrue(provider._guess_tool_intent(messages_affirmation))

        # Context without any search/lookup topic should not guess tool intent
        messages_chitchat = [
            Message(role="user", content="Hello!"),
            Message(role="assistant", content="Hello, how can I help you?"),
            Message(role="user", content="Tell me a joke"),
        ]
        self.assertFalse(provider._guess_tool_intent(messages_chitchat))

    def test_generate_executes_tool_when_regex_misses_native_call(self) -> None:
        """When regex heuristics miss tool intent, but Ollama stream returns native tool_calls, tool is executed."""
        mock_tool_manager = MagicMock()
        provider = LLMProvider(LLMProviderConfig(tools_enabled=True), tool_manager=mock_tool_manager)

        # Query that does not match tool intent regex
        messages = [Message(role="user", content="Tell me something about the Arsenal match yesterday")]
        self.assertFalse(has_tool_call_keyword(messages[0].content))
        callbacks = DummyCallbacks()

        native_calls = [
            {
                "function": {
                    "name": "duckduckgo_search",
                    "arguments": {"query": "Arsenal match yesterday score"},
                }
            }
        ]

        with patch.object(
            provider,
            "_stream_or_collect_tools",
            return_value=(native_calls, ""),
        ), patch.object(provider, "_execute_tools_and_stream_reply") as mock_exec:
            provider.generate(messages, callbacks)
            mock_exec.assert_called_once()
            call_kwargs = mock_exec.call_args[1]
            self.assertEqual(call_kwargs["tool_calls"], native_calls)
            self.assertEqual(call_kwargs["callbacks"], callbacks)

    def test_generate_executes_tool_when_regex_misses_inline_text_call(self) -> None:
        """When regex heuristics miss tool intent, but LLM output contains inline <tool_call> tags, it is parsed and executed."""
        mock_tool_manager = MagicMock()
        provider = LLMProvider(LLMProviderConfig(tools_enabled=True), tool_manager=mock_tool_manager)

        messages = [Message(role="user", content="Who directed the movie Inception?")]
        self.assertFalse(has_tool_call_keyword(messages[0].content))
        callbacks = DummyCallbacks()

        inline_xml = '<tool_call>{"name": "duckduckgo_search", "arguments": {"query": "Inception director"}}</tool_call>'

        with patch.object(
            provider,
            "_stream_or_collect_tools",
            return_value=([], inline_xml),
        ), patch.object(provider, "_execute_tools_and_stream_reply") as mock_exec:
            provider.generate(messages, callbacks)
            mock_exec.assert_called_once()
            call_kwargs = mock_exec.call_args[1]
            self.assertEqual(call_kwargs["tool_calls"][0]["function"]["name"], "duckduckgo_search")
            self.assertEqual(call_kwargs["tool_calls"][0]["function"]["arguments"], {"query": "Inception director"})

    def test_generate_executes_tool_when_regex_misses_raw_json_tool_call(self) -> None:
        """When regex heuristics miss tool intent, but LLM output contains raw JSON with function name, it is parsed and executed."""
        mock_tool_manager = MagicMock()
        provider = LLMProvider(LLMProviderConfig(tools_enabled=True), tool_manager=mock_tool_manager)

        messages = [Message(role="user", content="Calculate this for me")]
        self.assertFalse(has_tool_call_keyword(messages[0].content))
        callbacks = DummyCallbacks()

        raw_json = '{"name": "duckduckgo_search", "arguments": {"query": "calculate expression"}}'

        with patch.object(
            provider,
            "_stream_or_collect_tools",
            return_value=([], raw_json),
        ), patch.object(provider, "_execute_tools_and_stream_reply") as mock_exec:
            provider.generate(messages, callbacks)
            mock_exec.assert_called_once()
            call_kwargs = mock_exec.call_args[1]
            self.assertEqual(call_kwargs["tool_calls"][0]["function"]["name"], "duckduckgo_search")

    def test_generate_raises_llm_provider_error_on_http_failure(self) -> None:
        """HTTP connection errors raise LLMProviderError when not aborted."""
        import httpx
        from services.llm.src.llm_provider import LLMProviderError

        provider = LLMProvider(LLMProviderConfig())
        messages = [Message(role="user", content="Hello")]
        callbacks = DummyCallbacks()

        with patch.object(
            provider,
            "_stream_or_collect_tools",
            side_effect=httpx.ConnectError("Connection refused"),
        ):
            with self.assertRaises(LLMProviderError):
                provider.generate(messages, callbacks)

    def test_generate_aborts_silently_when_abort_flag_set(self) -> None:
        """When generation is aborted by signal, no LLMProviderError is raised."""
        import httpx

        provider = LLMProvider(LLMProviderConfig())
        messages = [Message(role="user", content="Hello")]
        callbacks = DummyCallbacks()

        def abort_and_raise(*args, **kwargs):
            provider.abort()
            raise httpx.ConnectError("Connection refused")

        with patch.object(
            provider,
            "_stream_or_collect_tools",
            side_effect=abort_and_raise,
        ):
            # Should not raise because abort event is set
            provider.generate(messages, callbacks)

    def test_stream_or_collect_tools_suppresses_inline_tool_speech(self) -> None:
        """Inline tool call syntax in stream chunks is not dispatched to on_generation_updated."""
        import json
        from unittest.mock import MagicMock

        provider = LLMProvider(LLMProviderConfig(tools_enabled=True), tool_manager=MagicMock())
        callbacks = DummyCallbacks()

        lines = [
            json.dumps({"message": {"content": "<tool_call>{\"name\": "}}),
            json.dumps({"message": {"content": "\"duckduckgo_search\", \"arguments\": {\"query\": \"test\"}}</tool_call>"}}),
        ]

        mock_response = MagicMock()
        mock_response.iter_lines.return_value = lines
        mock_response.__enter__.return_value = mock_response

        with patch.object(provider._client, "stream", return_value=mock_response):
            tool_calls, content = provider._stream_or_collect_tools({"messages": []}, callbacks)
            self.assertEqual(len(tool_calls), 1)
            self.assertEqual(tool_calls[0]["function"]["name"], "duckduckgo_search")
            # Callbacks should not have started or updated premature speech for tool call syntax
            self.assertFalse(callbacks.started)
            self.assertEqual(callbacks.updates, [])
            self.assertFalse(callbacks.completed)





class TestPhraseManager(unittest.TestCase):
    def setUp(self) -> None:
        self.manager = PhraseManager()

    def test_match_category(self) -> None:
        self.assertEqual(self.manager.match_category("duckduckgo_search"), "search")
        self.assertEqual(self.manager.match_category("web_search"), "search")
        self.assertEqual(self.manager.match_category("sqlite_query"), "database")
        self.assertEqual(self.manager.match_category("db_read"), "database")
        self.assertEqual(self.manager.match_category("read_file"), "filesystem")
        self.assertEqual(self.manager.match_category("list_directory"), "filesystem")
        self.assertEqual(self.manager.match_category("get_time"), "time")
        self.assertEqual(self.manager.match_category("fetch_url"), "fetch")
        self.assertEqual(self.manager.match_category("get_current_weather"), "weather")
        self.assertEqual(self.manager.match_category("duckduckgo_search", {"query": "weather forecast"}), "weather")
        self.assertEqual(self.manager.match_category("random_tool"), "general")

    def test_select_phrase_no_repeats(self) -> None:
        """Sequential selections in a category must avoid repeating until exhausted."""
        from services.tools.src.phrases import FILLER_PHRASES

        search_phrases = FILLER_PHRASES["search"]
        selected_ids = []

        for _ in range(len(search_phrases)):
            phrase = self.manager.select_phrase("duckduckgo_search")
            self.assertNotIn(phrase["id"], selected_ids)
            selected_ids.append(phrase["id"])

        self.assertEqual(len(selected_ids), len(search_phrases))

    def test_select_phrase_resets_after_exhaustion(self) -> None:
        """When all phrases in a category have been used, it resets and allows new selections."""
        from services.tools.src.phrases import FILLER_PHRASES

        total = len(FILLER_PHRASES["search"])
        for _ in range(total):
            self.manager.select_phrase("duckduckgo_search")

        # The next selection should successfully pick a phrase from the reset pool
        next_phrase = self.manager.select_phrase("duckduckgo_search")
        self.assertIsNotNone(next_phrase)
        self.assertEqual(next_phrase["category"], "search")

    def test_play_filler_invokes_speak_callback(self) -> None:
        spoken = []

        def mock_speak(text: str) -> None:
            spoken.append(text)

        manager = PhraseManager(speak_callback=mock_speak)
        chosen = manager.play_filler("duckduckgo_search")

        self.assertIsNotNone(chosen)
        self.assertEqual(len(spoken), 1)
        self.assertEqual(spoken[0], chosen["text"])

    def test_play_filler_invokes_tts_speak(self) -> None:
        class MockTTS:
            def __init__(self) -> None:
                self.spoken = []

            def speak(self, text: str) -> None:
                self.spoken.append(text)

        mock_tts = MockTTS()
        manager = PhraseManager(tts=mock_tts)
        chosen = manager.play_filler("sqlite_query")

        self.assertIsNotNone(chosen)
        self.assertEqual(len(mock_tts.spoken), 1)
        self.assertEqual(mock_tts.spoken[0], chosen["text"])

    def test_provider_set_tts(self) -> None:
        from services.llm.src.llm_provider import LLMProvider, LLMProviderConfig

        class MockTTS:
            def __init__(self) -> None:
                self.spoken = []

            def speak(self, text: str) -> None:
                self.spoken.append(text)

        provider = LLMProvider(LLMProviderConfig())
        mock_tts = MockTTS()
        provider.set_tts(mock_tts)
        self.assertEqual(provider.phrase_manager._tts, mock_tts)


class TestPhraseManagerPCMCache(unittest.TestCase):
    def _make_fake_tts(self, backend: str = "pocket", voice: str = "anna", speed: float = 1.0):
        import numpy as np
        from services.tts.src.tts_types import TTSConfig

        class FakeTTS:
            def __init__(self) -> None:
                self._config = TTSConfig(backend=backend, voice=voice, speed=speed)
                self._started = True
                self.synth_calls: list[str] = []
                self.speak_calls: list[str] = []

            def synthesize_direct(self, text: str):
                self.synth_calls.append(text)
                return np.ones(240, dtype=np.float32), 24000

            def speak(self, text: str) -> None:
                self.speak_calls.append(text)

        return FakeTTS()

    def test_play_filler_caches_pcm_and_bypasses_tts_speak_on_hit(self) -> None:
        fake_tts = self._make_fake_tts()
        mock_player = MagicMock()
        manager = PhraseManager(tts=fake_tts, audio_player=mock_player)

        fixed_phrase = {
            "id": "search_1",
            "text": "let me check.",
            "emotion": "curious",
            "category": "search",
        }
        with patch.object(manager, "select_phrase", return_value=fixed_phrase):
            manager.play_filler("duckduckgo_search")
            manager.wait_pending()
            manager.play_filler("duckduckgo_search")
            manager.wait_pending()

        self.assertEqual(len(fake_tts.synth_calls), 1)
        self.assertEqual(mock_player.play_pcm.call_count, 2)
        self.assertEqual(fake_tts.speak_calls, [])

    def test_pcm_cache_isolates_keys_by_backend_voice_speed(self) -> None:
        mock_player = MagicMock()
        manager = PhraseManager(audio_player=mock_player)

        tts_a = self._make_fake_tts(backend="pocket", voice="anna", speed=1.0)
        tts_voice = self._make_fake_tts(backend="pocket", voice="sarah", speed=1.0)
        tts_backend = self._make_fake_tts(backend="kokoro", voice="anna", speed=1.0)
        tts_speed = self._make_fake_tts(backend="pocket", voice="anna", speed=1.2)

        fixed_phrase = {
            "id": "search_1",
            "text": "let me check.",
            "emotion": "curious",
            "category": "search",
        }
        with patch.object(manager, "select_phrase", return_value=fixed_phrase):
            for tts in (tts_a, tts_voice, tts_backend, tts_speed):
                manager.set_tts(tts)
                manager.play_filler("duckduckgo_search")
                manager.wait_pending()

        self.assertEqual(manager.cache_size, 4)
        for tts in (tts_a, tts_voice, tts_backend, tts_speed):
            self.assertEqual(len(tts.synth_calls), 1)

    def test_prewarm_cache_populates_without_playing(self) -> None:
        fake_tts = self._make_fake_tts()
        mock_player = MagicMock()
        manager = PhraseManager(tts=fake_tts, audio_player=mock_player)

        count = manager.prewarm_cache(categories=["search"], phrases_per_category=1)
        self.assertEqual(count, 1)
        self.assertEqual(manager.cache_size, 1)
        mock_player.play_pcm.assert_not_called()

        from services.tools.src.phrases import FILLER_PHRASES
        first_search = {**FILLER_PHRASES["search"][0], "category": "search"}
        with patch.object(manager, "select_phrase", return_value=first_search):
            manager.play_filler("duckduckgo_search")

        self.assertEqual(len(fake_tts.synth_calls), 1)
        self.assertEqual(mock_player.play_pcm.call_count, 1)

    def test_play_filler_falls_back_to_tts_speak_when_synthesize_direct_fails(self) -> None:
        fake_tts = self._make_fake_tts()
        fake_tts.synthesize_direct = MagicMock(side_effect=RuntimeError("boom"))
        mock_player = MagicMock()
        manager = PhraseManager(tts=fake_tts, audio_player=mock_player)

        chosen = manager.play_filler("duckduckgo_search")
        manager.wait_pending()
        self.assertIsNotNone(chosen)
        mock_player.play_pcm.assert_not_called()
        self.assertEqual(fake_tts.speak_calls, [chosen["text"]])

    def test_play_filler_does_not_block_on_cache_miss(self) -> None:
        import time
        import numpy as np

        fake_tts = self._make_fake_tts()

        def slow_synth(text: str):
            time.sleep(0.25)
            fake_tts.synth_calls.append(text)
            return np.ones(240, dtype=np.float32), 24000

        fake_tts.synthesize_direct = slow_synth
        mock_player = MagicMock()
        manager = PhraseManager(tts=fake_tts, audio_player=mock_player)

        t0 = time.perf_counter()
        chosen = manager.play_filler("duckduckgo_search")
        elapsed = time.perf_counter() - t0

        self.assertIsNotNone(chosen)
        self.assertLess(elapsed, 0.1)

        manager.wait_pending()
        self.assertEqual(manager.cache_size, 1)
        self.assertEqual(mock_player.play_pcm.call_count, 1)

    def test_cancel_pending_fillers_skips_stale_playback_but_keeps_cache(self) -> None:
        import threading
        import numpy as np

        fake_tts = self._make_fake_tts()
        release_synth = threading.Event()
        started_synth = threading.Event()

        def gated_synth(text: str):
            started_synth.set()
            release_synth.wait(timeout=2.0)
            fake_tts.synth_calls.append(text)
            return np.ones(240, dtype=np.float32), 24000

        fake_tts.synthesize_direct = gated_synth
        mock_player = MagicMock()
        manager = PhraseManager(tts=fake_tts, audio_player=mock_player)

        manager.play_filler("duckduckgo_search")
        self.assertTrue(started_synth.wait(timeout=1.0))
        manager.cancel_pending_fillers()
        release_synth.set()
        manager.wait_pending()

        mock_player.play_pcm.assert_not_called()
        self.assertEqual(manager.cache_size, 1)

    def test_disk_cache_persists_and_loads_without_resynthesis(self) -> None:
        fake_tts = self._make_fake_tts()
        mock_player = MagicMock()
        fixed_phrase = {
            "id": "search_1",
            "text": "let me check.",
            "emotion": "curious",
            "category": "search",
        }
        with tempfile.TemporaryDirectory() as tmp:
            m1 = PhraseManager(tts=fake_tts, audio_player=mock_player, cache_dir=tmp)
            with patch.object(m1, "select_phrase", return_value=fixed_phrase):
                m1.play_filler("duckduckgo_search")
                m1.wait_pending()

            m2 = PhraseManager(tts=fake_tts, audio_player=mock_player, cache_dir=tmp)
            with patch.object(m2, "select_phrase", return_value=fixed_phrase):
                m2.play_filler("duckduckgo_search")
                m2.wait_pending()

        self.assertEqual(len(fake_tts.synth_calls), 1)
        self.assertEqual(mock_player.play_pcm.call_count, 2)

    def test_provider_set_audio_player_wires_phrase_manager(self) -> None:
        provider = LLMProvider(LLMProviderConfig())
        mock_player = MagicMock()
        provider.set_audio_player(mock_player)
        self.assertIs(provider.phrase_manager._audio_player, mock_player)


class TestTargetedFixes(unittest.TestCase):
    @patch("services.tools.src.search.DDGS")
    def test_ddg_empty_or_no_results_exception_does_not_sweep_auto_backend(
        self, mock_ddgs_class: MagicMock
    ) -> None:
        # Case 1: primary backend raises "No results found."
        seen_backends: list[str | None] = []

        def no_results_exc(query, **kwargs):
            seen_backends.append(kwargs.get("backend"))
            raise Exception("No results found.")

        mock_instance = MagicMock()
        mock_instance.text.side_effect = no_results_exc
        mock_instance.__enter__.return_value = mock_instance
        mock_ddgs_class.return_value = mock_instance

        searcher = DuckDuckGoSearch(backend="yahoo,startpage")
        res = searcher.search("weather in New Delhi India January 1 2027 afternoon")
        self.assertIn("No search results found", res)
        self.assertNotIn("auto", seen_backends)
        self.assertIn("yahoo,startpage", seen_backends)

        # Case 2: primary backend returns [] cleanly
        seen_backends.clear()

        def empty_list(query, **kwargs):
            seen_backends.append(kwargs.get("backend"))
            return []

        mock_instance.text.side_effect = empty_list
        res2 = searcher.search("weather in New Delhi India January 1 2027 afternoon")
        self.assertIn("No search results found", res2)
        self.assertNotIn("auto", seen_backends)
        self.assertIn("yahoo,startpage", seen_backends)

    def test_stock_quote_lookup_resolves_company_and_formats_live_quote(self) -> None:
        from services.tools.src.finance import StockQuoteLookup

        mock_client = MagicMock()
        search_resp = MagicMock()
        search_resp.json.return_value = {
            "quotes": [
                {"symbol": "NVDA", "shortname": "NVIDIA Corporation", "quoteType": "EQUITY"}
            ]
        }
        search_resp.raise_for_status.return_value = None

        chart_resp = MagicMock()
        chart_resp.json.return_value = {
            "chart": {
                "result": [
                    {
                        "meta": {
                            "symbol": "NVDA",
                            "shortName": "NVIDIA Corporation",
                            "currency": "USD",
                            "fullExchangeName": "NasdaqGS",
                            "regularMarketPrice": 134.85,
                            "chartPreviousClose": 136.67,
                            "regularMarketChangePercent": -1.332,
                        }
                    }
                ]
            }
        }
        chart_resp.raise_for_status.return_value = None
        mock_client.get.side_effect = [search_resp, chart_resp]

        lookup = StockQuoteLookup(client=mock_client)
        result = lookup.get_quote("Nvidia")
        for expected in ("NVIDIA Corporation", "NVDA", "134.85", "USD", "NasdaqGS", "1.33 percent"):
            self.assertIn(expected, result)
        self.assertNotIn("%", result)

    def test_stock_quote_lookup_returns_clean_message_when_not_found(self) -> None:
        from services.tools.src.finance import StockQuoteLookup

        mock_client = MagicMock()
        search_resp = MagicMock()
        search_resp.json.return_value = {"quotes": []}
        search_resp.raise_for_status.return_value = None

        chart_resp = MagicMock()
        chart_resp.json.return_value = {"chart": {"result": None, "error": {"code": "Not Found"}}}
        chart_resp.raise_for_status.return_value = None
        mock_client.get.side_effect = [search_resp, chart_resp]

        lookup = StockQuoteLookup(client=mock_client)
        result = lookup.get_quote("ZZZZZ")
        self.assertIn("No live public stock quote found", result)

    def test_tool_manager_exposes_and_executes_builtin_get_stock_price(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "mcp_servers.json"
            cfg.write_text(json.dumps({"mcpServers": {}}))
            manager = ToolManager(config_path=cfg, enable_search=True, enable_tools=True)
            names = [t["function"]["name"] for t in manager.get_ollama_tools()]
            self.assertIn("get_stock_price", names)

            expected = "Space Exploration Technologies (SPCX) on NasdaqGS: $152.34 USD (+0.89%)."
            with patch.object(manager.stock_lookup, "get_quote", return_value=expected) as mock_q:
                res = manager.execute_tool("get_stock_price", {"query": "SpaceX"})
                mock_q.assert_called_once_with("SpaceX")
                self.assertEqual(res, expected)
                self.assertEqual(manager.last_execution_info["server"], "built-in")
                self.assertFalse(manager.last_execution_info["fallback"])

    def test_weather_mcp_schema_exposes_location_and_auto_geocodes_with_wmo_enrichment(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "mcp_servers.json"
            cfg.write_text(json.dumps({"mcpServers": {}}))
            manager = ToolManager(config_path=cfg, enable_search=True, enable_tools=True)

            server_cfg = MCPServerConfig(name="weather", command="uvx", args=["fake-weather"])
            orig_schema = {
                "type": "object",
                "properties": {
                    "latitude": {"type": "number"},
                    "longitude": {"type": "number"},
                    "daily": {"type": "string"},
                },
                "required": ["latitude", "longitude"],
            }
            weather_def = MCPToolDefinition(
                name="get_weather_forecast",
                description="Get weather forecast.",
                input_schema=orig_schema,
                server_name="weather",
            )
            geo_def = MCPToolDefinition(
                name="geocode_location",
                description="Geocode a city name.",
                input_schema={"type": "object", "properties": {"name": {"type": "string"}}},
                server_name="weather",
            )
            manager._tools = {
                "get_weather_forecast": (server_cfg, weather_def),
                "geocode_location": (server_cfg, geo_def),
            }
            manager._initialized = True

            tools = manager.get_ollama_tools()
            wf_tool = next(t for t in tools if t["function"]["name"] == "get_weather_forecast")
            self.assertIn("location", wf_tool["function"]["parameters"]["properties"])
            self.assertEqual(wf_tool["function"]["parameters"]["required"], [])
            # Must not mutate original schema
            self.assertEqual(orig_schema["required"], ["latitude", "longitude"])
            self.assertNotIn("location", orig_schema["properties"])

            calls: list[tuple[str, dict]] = []

            def fake_call(sc, tool_name, arguments):
                calls.append((tool_name, dict(arguments)))
                if tool_name == "geocode_location":
                    return json.dumps(
                        {"results": [{"latitude": 28.6139, "longitude": 77.2090}]}
                    )
                return json.dumps(
                    {"current_weather": {"temperature": 18.3, "weathercode": 0}}
                )

            with patch.object(manager.mcp_client, "call_tool_sync", side_effect=fake_call):
                res1 = manager.execute_tool(
                    "get_weather_forecast",
                    {
                        "location": "New Delhi, India",
                        "daily": "temperature_2m_max, temperature_2m_min",
                    },
                )
                self.assertIn("18.3", res1)
                self.assertIn("clear sky", res1.lower())
                self.assertEqual(calls[0], ("geocode_location", {"name": "New Delhi, India"}))
                self.assertEqual(calls[1][0], "get_weather_forecast")
                self.assertEqual(calls[1][1]["latitude"], 28.6139)
                self.assertEqual(calls[1][1]["longitude"], 77.209)
                self.assertTrue(calls[1][1]["current_weather"])
                self.assertNotIn("location", calls[1][1])
                self.assertEqual(
                    calls[1][1]["daily"], "temperature_2m_max,temperature_2m_min"
                )

                # Second call reuses geocode cache
                calls.clear()
                res2 = manager.execute_tool(
                    "get_weather_forecast",
                    {"location": "New Delhi, India"},
                )
                self.assertIn("18.3", res2)
                self.assertEqual([c[0] for c in calls], ["get_weather_forecast"])

    def test_mcp_client_unwraps_exception_group(self) -> None:
        from services.tools.src.mcp_client import _unwrap_exception_group

        inner = ValueError("bad param")
        grouped = ExceptionGroup("TaskGroup", [ExceptionGroup("nested", [inner])])
        unwrapped = _unwrap_exception_group(grouped)
        self.assertIs(unwrapped, inner)


if __name__ == "__main__":
    unittest.main()

