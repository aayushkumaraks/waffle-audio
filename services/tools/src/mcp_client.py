"""MCP (Model Context Protocol) client implementation for connecting to external tool servers."""
from __future__ import annotations

import asyncio
import concurrent.futures
import ipaddress
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Coroutine, TypeVar
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

_SAFE_BASE_ENV_KEYS = (
    "PATH",
    "HOME",
    "USERPROFILE",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "TEMP",
    "TMP",
    "SYSTEMROOT",
    "COMSPEC",
)

_BLOCKED_ENV_KEYS = {
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "DYLD_INSERT_LIBRARIES",
    "DYLD_LIBRARY_PATH",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "NODE_OPTIONS",
    "BASH_ENV",
    "ENV",
    "ZDOTDIR",
}

_ALLOWED_STDIO_COMMANDS = {
    "uvx",
    "uv",
    "npx",
    "node",
    "python",
    "python3",
    "docker",
}

_ENV_PLACEHOLDER_RE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")


def _validate_stdio_command(command: str) -> str:
    cmd = (command or "").strip()
    if not cmd:
        raise ValueError("MCP stdio command cannot be empty.")
    if any(ch in cmd for ch in ("\x00", "\n", "\r", ";", "|", "&", "`", "$")):
        raise ValueError(f"Unsafe characters in MCP command: {cmd!r}")
    base = Path(cmd).name.lower()
    if base.endswith(".exe"):
        base = base[:-4]
    if base not in _ALLOWED_STDIO_COMMANDS:
        raise ValueError(
            f"MCP command {cmd!r} is not in the allowed runners list: {sorted(_ALLOWED_STDIO_COMMANDS)}"
        )
    return cmd


def _build_safe_subprocess_env(config_env: dict[str, str]) -> dict[str, str]:
    """Construct a minimal, allowlisted environment for MCP stdio subprocesses."""
    merged_env = {k: os.environ[k] for k in _SAFE_BASE_ENV_KEYS if k in os.environ}
    for key, value in (config_env or {}).items():
        if key.upper() in _BLOCKED_ENV_KEYS:
            logger.warning("Blocked unsafe environment variable override '%s' for MCP server.", key)
            continue
        match = _ENV_PLACEHOLDER_RE.match(value.strip()) if isinstance(value, str) else None
        if match:
            resolved = os.environ.get(match.group(1), "")
            if resolved:
                merged_env[key] = resolved
        else:
            merged_env[key] = str(value)
    return merged_env


def _validate_sse_url(url: str) -> str:
    parsed = urlparse((url or "").strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid MCP SSE URL (must use http:// or https://): {url!r}")
    host = (parsed.hostname or "").strip().lower()
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_link_local or ip.is_multicast:
            raise ValueError(f"Blocked link-local/metadata address in MCP SSE URL: {host!r}")
    except ValueError as exc:
        if "Blocked link-local" in str(exc):
            raise
    return parsed.geturl()


def _unwrap_exception_group(exc: BaseException) -> Exception:
    """Recursively unwrap BaseExceptionGroup to its first leaf Exception."""
    current: BaseException = exc
    while isinstance(current, BaseExceptionGroup) and current.exceptions:
        current = current.exceptions[0]
    if isinstance(current, Exception):
        return current
    return RuntimeError(str(current))


def _run_coro_sync(coro: Coroutine[Any, Any, _T]) -> _T:
    """Run an async coroutine safely even if the caller thread already has a running event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


@dataclass
class MCPToolDefinition:
    """Represents a tool exposed by an MCP server."""

    name: str
    description: str
    input_schema: dict[str, Any]
    server_name: str


@dataclass
class MCPServerConfig:
    """Configuration for an MCP server."""

    name: str
    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)


class MCPClientManager:
    """Manages connections and tool execution across configured MCP servers."""

    def __init__(self, timeout: float = 30.0) -> None:
        self.timeout = timeout

    async def _list_tools_with_streams(
        self, config: MCPServerConfig, read_stream: Any, write_stream: Any
    ) -> list[MCPToolDefinition]:
        from mcp import ClientSession

        async with ClientSession(read_stream, write_stream) as session:
            await asyncio.wait_for(session.initialize(), timeout=self.timeout)
            response = await asyncio.wait_for(session.list_tools(), timeout=self.timeout)

            tools: list[MCPToolDefinition] = []
            for tool in response.tools:
                tools.append(
                    MCPToolDefinition(
                        name=tool.name,
                        description=tool.description or f"Tool provided by {config.name}",
                        input_schema=getattr(tool, "input_schema", getattr(tool, "inputSchema", {}))
                        or {"type": "object", "properties": {}},
                        server_name=config.name,
                    )
                )
            return tools

    async def _call_tool_with_streams(
        self,
        read_stream: Any,
        write_stream: Any,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> str:
        from mcp import ClientSession

        async with ClientSession(read_stream, write_stream) as session:
            await asyncio.wait_for(session.initialize(), timeout=self.timeout)
            result = await asyncio.wait_for(
                session.call_tool(tool_name, arguments=arguments),
                timeout=self.timeout,
            )

            text_outputs: list[str] = []
            for c in result.content:
                if hasattr(c, "text"):
                    text_outputs.append(c.text)
                else:
                    text_outputs.append(str(c))

            output = "\n".join(text_outputs).strip()
            if getattr(result, "is_error", getattr(result, "isError", False)):
                return f"Tool execution error: {output}"
            return output or "Tool executed successfully with no textual output."

    def _build_stdio_params(self, config: MCPServerConfig) -> Any:
        from mcp import StdioServerParameters

        command = _validate_stdio_command(config.command or "")
        safe_env = _build_safe_subprocess_env(config.env)
        return StdioServerParameters(
            command=command,
            args=config.args,
            env=safe_env,
        )

    async def list_tools_for_server(
        self, config: MCPServerConfig
    ) -> list[MCPToolDefinition]:
        """Connect to an MCP server and query its exposed tools."""
        if config.url:
            from mcp.client.sse import sse_client

            validated_url = _validate_sse_url(config.url)
            async with sse_client(validated_url, headers=config.headers) as (read_stream, write_stream):
                return await self._list_tools_with_streams(config, read_stream, write_stream)
        if config.command:
            from mcp.client.stdio import stdio_client

            server_params = self._build_stdio_params(config)
            async with stdio_client(server_params) as (read_stream, write_stream):
                return await self._list_tools_with_streams(config, read_stream, write_stream)
        raise ValueError(f"Server '{config.name}' must have either 'command' or 'url' specified.")

    async def call_tool(
        self, config: MCPServerConfig, tool_name: str, arguments: dict[str, Any]
    ) -> str:
        """Call a specific tool on the given MCP server."""
        if config.url:
            from mcp.client.sse import sse_client

            validated_url = _validate_sse_url(config.url)
            async with sse_client(validated_url, headers=config.headers) as (read_stream, write_stream):
                return await self._call_tool_with_streams(read_stream, write_stream, tool_name, arguments)
        if config.command:
            from mcp.client.stdio import stdio_client

            server_params = self._build_stdio_params(config)
            async with stdio_client(server_params) as (read_stream, write_stream):
                return await self._call_tool_with_streams(read_stream, write_stream, tool_name, arguments)
        raise ValueError(f"Server '{config.name}' must have either 'command' or 'url' specified.")

    def list_tools_sync(self, config: MCPServerConfig) -> list[MCPToolDefinition]:
        """Synchronous wrapper for list_tools_for_server."""
        try:
            return _run_coro_sync(self.list_tools_for_server(config))
        except BaseExceptionGroup as exc:
            raise _unwrap_exception_group(exc) from exc

    def call_tool_sync(
        self, config: MCPServerConfig, tool_name: str, arguments: dict[str, Any]
    ) -> str:
        """Synchronous wrapper for call_tool."""
        try:
            return _run_coro_sync(self.call_tool(config, tool_name, arguments))
        except BaseExceptionGroup as exc:
            raise _unwrap_exception_group(exc) from exc
