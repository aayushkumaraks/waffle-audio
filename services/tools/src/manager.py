"""Central Tool Manager uniting MCP servers and DuckDuckGo search fallback."""
from __future__ import annotations

import copy
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from constants import (
    DUCKDUCKGO_MAX_RESULTS,
    DUCKDUCKGO_SEARCH_ENABLED,
    MCP_CONFIG_PATH,
    TOOLS_ENABLED,
    is_benchmark_enabled,
)
from .finance import StockQuoteLookup
from .mcp_client import (
    MCPClientManager,
    MCPServerConfig,
    MCPToolDefinition,
    _validate_sse_url,
    _validate_stdio_command,
)
from .search import DuckDuckGoSearch

logger = logging.getLogger(__name__)

_WMO_WEATHER_CODES: dict[int, str] = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    56: "light freezing drizzle",
    57: "dense freezing drizzle",
    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "heavy freezing rain",
    71: "slight snow fall",
    73: "moderate snow fall",
    75: "heavy snow fall",
    77: "snow grains",
    80: "slight rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    85: "slight snow showers",
    86: "heavy snow showers",
    95: "thunderstorm",
    96: "thunderstorm with slight hail",
    99: "thunderstorm with heavy hail",
}


def _enrich_weather_result(raw_result: str) -> str:
    """Annotate JSON Open-Meteo responses with a human-readable weather_description."""
    if not raw_result or not raw_result.lstrip().startswith("{"):
        return raw_result
    try:
        data = json.loads(raw_result)
    except Exception:
        return raw_result
    if not isinstance(data, dict):
        return raw_result
    changed = False
    current = data.get("current_weather")
    if isinstance(current, dict) and "weathercode" in current and "weather_description" not in current:
        try:
            code = int(current["weathercode"])
        except (TypeError, ValueError):
            code = -1
        if code in _WMO_WEATHER_CODES:
            current["weather_description"] = _WMO_WEATHER_CODES[code]
            changed = True
    return json.dumps(data) if changed else raw_result

_SECRET_KEY_PATTERN = re.compile(r"(token|secret|key|password|auth|credential)", re.I)


def _redact_env(env: dict[str, str]) -> dict[str, str]:
    redacted: dict[str, str] = {}
    for k, v in env.items():
        if _SECRET_KEY_PATTERN.search(k) and v and not (v.startswith("${") and v.endswith("}")):
            redacted[k] = "***REDACTED***"
        else:
            redacted[k] = v
    return redacted


def _write_config_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


class ToolManager:
    """Discovers, caches, and routes tool calls across MCP servers and DuckDuckGo."""

    def __init__(
        self,
        config_path: Path | str | None = None,
        enable_search: bool = DUCKDUCKGO_SEARCH_ENABLED,
        enable_tools: bool = TOOLS_ENABLED,
        search_max_results: int = DUCKDUCKGO_MAX_RESULTS,
        timeout: float = 30.0,
    ) -> None:
        self.config_path = Path(config_path or MCP_CONFIG_PATH)
        self.enable_search = enable_search
        self.enable_tools = enable_tools
        self.search = DuckDuckGoSearch(max_results=search_max_results)
        self.stock_lookup = StockQuoteLookup()
        self.mcp_client = MCPClientManager(timeout=timeout)

        self._lock = threading.Lock()
        self._servers: dict[str, MCPServerConfig] = {}
        # tool_name -> (server_config, tool_definition)
        self._tools: dict[str, tuple[MCPServerConfig, MCPToolDefinition]] = {}
        self._geocode_cache: dict[str, tuple[float, float]] = {}
        self._initialized = False
        self._last_execution_info: dict[str, Any] = {}

    def _read_config_from_disk(self) -> tuple[dict[str, MCPServerConfig], dict[str, Any]]:
        """Read MCP configuration from disk without holding self._lock."""
        servers: dict[str, MCPServerConfig] = {}
        if not self.config_path.exists():
            try:
                _write_config_atomic(self.config_path, {"mcpServers": {}})
            except Exception as exc:
                logger.warning("Could not create empty MCP config at %s: %s", self.config_path, exc)
            return servers, {"mcpServers": {}}

        try:
            raw_text = self.config_path.read_text(encoding="utf-8")
            data = json.loads(raw_text)
            servers_data = data.get("mcpServers", {})

            for name, cfg in servers_data.items():
                servers[name] = MCPServerConfig(
                    name=name,
                    command=cfg.get("command"),
                    args=cfg.get("args", []),
                    env=cfg.get("env", {}),
                    url=cfg.get("url"),
                    headers=cfg.get("headers", {}),
                )
            logger.info("Loaded %d MCP server configurations from %s.", len(servers), self.config_path)
            return servers, data
        except Exception as exc:
            logger.error("Failed to parse MCP config from %s: %s", self.config_path, exc)
            return servers, {"mcpServers": {}}

    def _discover_tools_for_servers(
        self, servers: dict[str, MCPServerConfig]
    ) -> dict[str, tuple[MCPServerConfig, MCPToolDefinition]]:
        """Discover tools outside self._lock to avoid blocking concurrent callers."""
        discovered: dict[str, tuple[MCPServerConfig, MCPToolDefinition]] = {}
        if not self.enable_tools:
            logger.info("Tool calling is disabled via configuration.")
            return discovered

        if len(servers) <= 1:
            for name, server_cfg in servers.items():
                try:
                    tools = self.mcp_client.list_tools_sync(server_cfg)
                    for tool in tools:
                        discovered[tool.name] = (server_cfg, tool)
                    logger.info("Discovered %d tools from MCP server '%s'.", len(tools), name)
                except Exception as exc:
                    logger.warning("Failed to discover tools from MCP server '%s': %s", name, exc)
            return discovered

        ordered_items = list(servers.items())
        with ThreadPoolExecutor(
            max_workers=min(len(ordered_items), 4),
            thread_name_prefix="mcp-discover",
        ) as executor:
            futures = [
                (name, server_cfg, executor.submit(self.mcp_client.list_tools_sync, server_cfg))
                for name, server_cfg in ordered_items
            ]
            for name, server_cfg, future in futures:
                try:
                    tools = future.result()
                    for tool in tools:
                        discovered[tool.name] = (server_cfg, tool)
                    logger.info("Discovered %d tools from MCP server '%s'.", len(tools), name)
                except Exception as exc:
                    logger.warning("Failed to discover tools from MCP server '%s': %s", name, exc)
        return discovered

    def initialize(self, force: bool = False) -> None:
        """Load configuration and discover available MCP tools without holding lock over I/O."""
        if not force:
            with self._lock:
                if self._initialized:
                    return
        servers, _ = self._read_config_from_disk()
        discovered = self._discover_tools_for_servers(servers)
        with self._lock:
            self._servers = servers
            self._tools = discovered
            self._initialized = True

    def _ensure_initialized(self) -> None:
        self.initialize(force=False)

    def refresh(self) -> None:
        """Reload configuration and rediscover all tools."""
        self.initialize(force=True)

    def _load_config(self) -> None:
        """Reload MCP configuration from disk into self._servers."""
        servers, _ = self._read_config_from_disk()
        self._servers = servers

    @property
    def installed_tool_names(self) -> set[str]:
        """Return the set of names of currently installed MCP tools."""
        with self._lock:
            return set(self._tools.keys())

    def get_ollama_tools(self) -> list[dict[str, Any]]:
        """Return full tools schema in Ollama/OpenAI format."""
        if not self.enable_tools:
            return []

        self._ensure_initialized()
        with self._lock:
            tools_list: list[dict[str, Any]] = []

            # 1. Add all discovered MCP tools
            for tool_name, (_, tool_def) in self._tools.items():
                description = tool_def.description
                parameters = tool_def.input_schema
                if tool_name == "get_weather_forecast":
                    parameters = copy.deepcopy(tool_def.input_schema or {"type": "object", "properties": {}})
                    props = parameters.setdefault("properties", {})
                    props.setdefault(
                        "location",
                        {
                            "type": "string",
                            "description": "City or place name (e.g. 'New Delhi, India'). Omit to use the user's default location.",
                        },
                    )
                    parameters["required"] = []
                    hint = "Pass 'location' (city name) or omit to use the user's default location."
                    if hint not in description:
                        description = f"{description} {hint}".strip()
                tools_list.append(
                    {
                        "type": "function",
                        "function": {
                            "name": tool_def.name,
                            "description": description,
                            "parameters": parameters,
                        },
                    }
                )

            # 2. Add built-in live stock quote lookup tool
            tools_list.append(
                {
                    "type": "function",
                    "function": {
                        "name": "get_stock_price",
                        "description": (
                            "Get the live public stock price, ticker symbol, exchange, and daily percent change "
                            "for a company or ticker using Yahoo Finance (e.g. 'Nvidia', 'NVDA', 'Intel', 'SpaceX')."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {
                                    "type": "string",
                                    "description": "Company name or stock ticker symbol.",
                                }
                            },
                            "required": ["query"],
                        },
                    },
                }
            )

            # 3. Add DuckDuckGo Search as a first-class search tool
            if self.enable_search:
                tools_list.append(
                    {
                        "type": "function",
                        "function": {
                            "name": "duckduckgo_search",
                            "description": (
                                "Search the web using DuckDuckGo. Use this to find real-time facts, "
                                "current information, news, weather, general details, or when no other "
                                "installed tool can answer the user's question."
                            ),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "query": {
                                        "type": "string",
                                        "description": "The search query string to look up.",
                                    }
                                },
                                "required": ["query"],
                            },
                        },
                    }
                )

            return tools_list

    def get_server_tools(self, server_name: str) -> list[dict[str, Any]]:
        """Return tool definitions belonging to a specific MCP server."""
        self._ensure_initialized()
        with self._lock:
            res = []
            for tool_name, (server_cfg, tool_def) in self._tools.items():
                if server_cfg.name == server_name:
                    res.append(
                        {
                            "type": "function",
                            "function": {
                                "name": tool_def.name,
                                "description": tool_def.description,
                                "parameters": tool_def.input_schema,
                            },
                        }
                    )
            return res

    def _is_unhelpful_or_error_result(self, result: str, name: str) -> bool:
        """Check if an MCP tool result is an error message, empty, or unhelpful."""
        if not result or not result.strip():
            return True
        r = result.strip().lower()
        if r in ("{}", "[]", "null", "none"):
            return True
        # Check for error indicators
        if "unknown weather code" in r:
            return True
        if '"iserror": true' in r or "'iserror': true" in r:
            return True
        if "error:" in r or "exception:" in r or "traceback (most recent call last)" in r:
            return True
        if "connection refused" in r or "timed out" in r or "failed to connect" in r:
            return True
        if "could not find" in r or "no data available" in r or "city not found" in r:
            return True
        return False

    def _build_search_query(self, name: str, args: dict[str, Any]) -> str:
        """Construct an effective search query from a function name and arguments."""
        # 1. Check for explicit search query keys
        for key in ("query", "q", "search_query", "input", "prompt", "text"):
            val = args.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()

        # 2. Extract values from arguments, filtering out internal or empty values
        val_parts: list[str] = []
        name_lower = name.lower()
        for k, v in args.items():
            if isinstance(v, (str, int, float, bool)) and str(v).strip():
                s = str(v).strip()
                if "interpret" in name_lower and s.isdigit():
                    continue
                val_parts.append(s)

        # If no arguments provided and it is a weather tool, fallback to USER_LOCATION
        if not val_parts and "weather" in name_lower:
            from constants import USER_LOCATION
            if USER_LOCATION:
                val_parts.append(USER_LOCATION)

        # 3. Clean up tool name into human-readable intent
        import re
        clean_name = re.sub(r"^(get_|fetch_|check_|lookup_|search_|show_|read_|batch_)", "", name_lower)
        clean_name = clean_name.replace("_", " ").replace("-", " ").strip()

        if val_parts:
            combined_vals = " ".join(val_parts)
            if clean_name and clean_name not in combined_vals.lower():
                return f"{clean_name} {combined_vals}"
            return combined_vals

        return clean_name or name

    @property
    def last_execution_info(self) -> dict[str, Any]:
        """Return latency and metadata for the most recently executed tool."""
        with self._lock:
            return self._last_execution_info.copy()

    def _run_search_or_disabled(self, query: str) -> str:
        if not self.enable_search:
            return "Web search is disabled via configuration."
        return self.search.search(str(query))

    def _resolve_geocode(self, server_cfg: MCPServerConfig, location: str) -> tuple[float, float] | None:
        key = location.strip().lower()
        if not key:
            return None
        with self._lock:
            cached = self._geocode_cache.get(key)
            has_geocode_tool = "geocode_location" in self._tools
        if cached is not None:
            return cached
        if not has_geocode_tool:
            return None
        try:
            raw = self.mcp_client.call_tool_sync(server_cfg, "geocode_location", {"name": location.strip()})
            data = json.loads(raw)
            results = data.get("results") if isinstance(data, dict) else (data if isinstance(data, list) else None)
            if results and isinstance(results[0], dict):
                lat = float(results[0]["latitude"])
                lon = float(results[0]["longitude"])
                with self._lock:
                    self._geocode_cache[key] = (lat, lon)
                return (lat, lon)
        except Exception as exc:
            logger.debug("Auto-geocoding '%s' failed: %s", location, exc)
        return None

    def _normalize_mcp_arguments(
        self, name: str, args: dict[str, Any], server_cfg: MCPServerConfig
    ) -> dict[str, Any]:
        """Normalize LLM arguments for common MCP weather and time tools."""
        norm = dict(args or {})
        from constants import USER_LOCATION, USER_TIMEZONE

        default_tz = USER_TIMEZONE or "Etc/UTC"
        if name == "get_current_time" and "timezone" not in norm:
            norm["timezone"] = default_tz
        elif name == "convert_time":
            if "source_timezone" not in norm:
                norm["source_timezone"] = default_tz
            if "target_timezone" not in norm:
                norm["target_timezone"] = default_tz
        elif name == "geocode_location":
            if "name" not in norm:
                for alias in ("location", "city", "place", "query"):
                    val = norm.pop(alias, None)
                    if val:
                        norm["name"] = str(val).strip()
                        break
        elif name == "get_weather_forecast":
            for csv_key in ("daily", "hourly", "current"):
                if isinstance(norm.get(csv_key), str):
                    norm[csv_key] = ",".join(
                        part.strip() for part in norm[csv_key].split(",") if part.strip()
                    )
            loc = None
            for alias in ("location", "city", "place"):
                val = norm.pop(alias, None)
                if val and not loc:
                    loc = str(val).strip()
            has_coords = norm.get("latitude") is not None and norm.get("longitude") is not None
            if has_coords:
                try:
                    norm["latitude"] = float(norm["latitude"])
                    norm["longitude"] = float(norm["longitude"])
                except (TypeError, ValueError):
                    has_coords = False
            if not has_coords:
                target_loc = loc or USER_LOCATION
                if target_loc:
                    coords = self._resolve_geocode(server_cfg, target_loc)
                    if coords is not None:
                        norm["latitude"], norm["longitude"] = coords
            norm.setdefault("current_weather", True)
        return norm

    def execute_tool(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        """Execute a tool by name, with automatic DuckDuckGo fallback and benchmark timing."""
        t_start = time.perf_counter()
        args = arguments or {}
        name = (name or "").strip()
        server_name = "duckduckgo"
        fallback_used = False
        status = "SUCCESS"
        result = ""

        logger.info("[TOOL] Requesting tool execution: '%s' with arguments: %s", name, args)

        # 1. Built-in DuckDuckGo Search
        if name == "duckduckgo_search":
            server_name = "built-in"
            query = self._build_search_query(name, args)
            result = self._run_search_or_disabled(query)

        # 2. Built-in Yahoo Finance live stock quote lookup
        elif name == "get_stock_price":
            server_name = "built-in"
            query = (
                args.get("query")
                or args.get("symbol")
                or args.get("ticker")
                or self._build_search_query(name, args)
            )
            result = self.stock_lookup.get_quote(str(query))

        else:
            # 3. Check if tool is provided by an installed MCP server
            with self._lock:
                needs_init = not self._initialized and not self._tools
            if needs_init:
                self.initialize()
            with self._lock:
                tool_entry = self._tools.get(name)

            if tool_entry is not None:
                server_cfg, tool_def = tool_entry
                server_name = server_cfg.name
                args = self._normalize_mcp_arguments(name, args, server_cfg)
                try:
                    raw_result = self.mcp_client.call_tool_sync(server_cfg, name, args)
                    if self._is_unhelpful_or_error_result(raw_result, name):
                        logger.warning(
                            "MCP tool '%s' on server '%s' returned an unhelpful or error result: %s. Falling back to DuckDuckGo search.",
                            name,
                            server_cfg.name,
                            raw_result[:100],
                        )
                        fallback_used = True
                        status = "FALLBACK"
                        server_name = "duckduckgo_fallback"
                        query = self._build_search_query(name, args)
                        result = self._run_search_or_disabled(query)
                    else:
                        result = (
                            _enrich_weather_result(raw_result)
                            if name == "get_weather_forecast"
                            else raw_result
                        )
                except Exception as exc:
                    logger.warning(
                        "MCP tool '%s' on server '%s' failed: %s. Falling back to DuckDuckGo search.",
                        name,
                        server_cfg.name,
                        exc,
                    )
                    fallback_used = True
                    status = "FALLBACK"
                    server_name = "duckduckgo_fallback"
                    query = self._build_search_query(name, args)
                    fallback = self._run_search_or_disabled(query)
                    result = f"[Tool '{name}' error: {exc}]\nFallback DuckDuckGo Search:\n{fallback}"
            else:
                # 3. No installed tool matches this function -> Fallback to DuckDuckGo search!
                logger.info(
                    "No installed MCP tool found for function '%s'. Falling back to DuckDuckGo search.",
                    name,
                )
                fallback_used = True
                status = "FALLBACK"
                server_name = "duckduckgo_fallback"
                query = self._build_search_query(name, args)
                ddg_result = self._run_search_or_disabled(query)
                result = (
                    f"No installed tool matching function '{name}'. "
                    f"DuckDuckGo search results for '{query}':\n{ddg_result}"
                )

        elapsed = time.perf_counter() - t_start
        exec_info = {
            "name": name,
            "arguments": args,
            "duration": round(elapsed, 4),
            "duration_ms": round(elapsed * 1000.0, 2),
            "server": server_name,
            "fallback": fallback_used,
            "status": status,
            "result_len": len(result),
            "result_preview": result[:120] if result else "",
        }
        with self._lock:
            self._last_execution_info = exec_info

        if is_benchmark_enabled():
            logger.info(
                "[TOOL BENCHMARK] Tool '%s' executed on '%s' in %.3fs (%.1fms, fallback=%s, status=%s, size=%d chars)",
                name,
                server_name,
                elapsed,
                elapsed * 1000.0,
                fallback_used,
                status,
                len(result),
            )

        return result

    def fallback_search(self, query: str) -> str:
        """Explicitly run a DuckDuckGo search."""
        return self.search.search(query)


    # ------------------------------------------------------------------
    # Configuration Management (Used by install_tool.py script)
    # ------------------------------------------------------------------

    def list_installed_servers(self) -> dict[str, dict[str, Any]]:
        """Return the dictionary of configured servers (with secrets redacted)."""
        servers, _ = self._read_config_from_disk()
        with self._lock:
            self._servers = servers
            result: dict[str, dict[str, Any]] = {}
            for name, cfg in self._servers.items():
                server_tools = [
                    t.name for t_name, (s, t) in self._tools.items() if s.name == name
                ]
                result[name] = {
                    "command": cfg.command,
                    "args": cfg.args,
                    "env": _redact_env(cfg.env),
                    "url": cfg.url,
                    "tools": server_tools,
                }
            return result

    def add_server(
        self,
        name: str,
        command: str | None = None,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        url: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> list[str]:
        """Register a new MCP server, test its connectivity, and save to config.

        Returns the list of tool names discovered on the newly added server.
        """
        name = name.strip()
        if not name:
            raise ValueError("Server name cannot be empty.")

        if url:
            url = _validate_sse_url(url)
        elif command:
            command = _validate_stdio_command(command)
        else:
            raise ValueError("Either 'command' or 'url' must be provided.")

        new_config = MCPServerConfig(
            name=name,
            command=command,
            args=args or [],
            env=env or {},
            url=url,
            headers=headers or {},
        )

        # Test server connectivity and retrieve tools
        discovered_tools = self.mcp_client.list_tools_sync(new_config)
        tool_names = [t.name for t in discovered_tools]

        servers, disk_data = self._read_config_from_disk()
        disk_data.setdefault("mcpServers", {})

        server_entry: dict[str, Any] = {}
        if url:
            server_entry["url"] = url
            if headers:
                server_entry["headers"] = headers
        else:
            server_entry["command"] = command
            server_entry["args"] = args or []
            if env:
                server_entry["env"] = env

        disk_data["mcpServers"][name] = server_entry
        with self._lock:
            _write_config_atomic(self.config_path, disk_data)
            self._servers = servers
            self._servers[name] = new_config
            for tool in discovered_tools:
                self._tools[tool.name] = (new_config, tool)

        logger.info("Successfully added MCP server '%s' with tools: %s", name, tool_names)
        return tool_names

    def remove_server(self, name: str) -> bool:
        """Remove an MCP server from configuration and runtime state."""
        servers, disk_data = self._read_config_from_disk()
        with self._lock:
            self._servers = servers
            if name not in self._servers:
                return False

            if "mcpServers" in disk_data and name in disk_data["mcpServers"]:
                del disk_data["mcpServers"][name]
                _write_config_atomic(self.config_path, disk_data)

            del self._servers[name]
            self._tools = {
                t_name: (s, t) for t_name, (s, t) in self._tools.items() if s.name != name
            }
            return True
