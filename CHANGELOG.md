# Changelog

All notable changes to **Waffle-Audio** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [Unreleased]

### Added
- **Streaming latency optimizations (Tier 1 & Tier 2)**: Immutable KV-cache system prompt prefix (`_build_static_system_prefix()`), keyed in-memory + disk `.npz` filler PCM caching (`PhraseManager` + `AudioPlayer.play_pcm()`), reduced pre-tool stream buffer (`20` chars for normal replies), pre-TTS text sanitizer (`sanitize_for_tts()`), VAD speech-end fusion into `SentenceGate`, and progressive `ClauseChunker` streaming schedule.
- **Live stock quote tool (`get_stock_price`)**: Built-in Yahoo Finance symbol resolution and real-time quote lookup (`services/tools/src/finance.py`), wired into `ToolManager` with spoken-friendly percentage formatting.
- **Always-on slim 4-tool core set**: `select_core_and_relevant_tools()` keeps `duckduckgo_search`, `get_stock_price`, `get_weather_forecast`, and `get_current_time` attached across warm-up and every turn (plus query-relevant specialized MCP tools) for native LLM tool decisions and KV-cache prefix reuse.

### Security
- **MCP subprocess sandboxing**: Added allowlist validation for stdio MCP commands (`uvx`, `npx`, etc.) and strict SSRF/scheme validation for SSE MCP URLs (`services/tools/src/mcp_client.py`, `services/tools/src/manager.py`).
- **Safe subprocess environments**: Stripped host secrets (e.g. `HF_TOKEN`) and blocked dynamic loader/import hijack variables (`LD_PRELOAD`, `PYTHONPATH`) before spawning MCP servers, while resolving explicit `${VAR}` placeholders at runtime.
- **Secret redaction & safe file permissions**: Redacted sensitive arguments/tokens in benchmark logs (`services/conversation/src/benchmark.py`), sanitized newlines in `.env` writes (`setup.py`), wrote `.env` and `mcp_servers.json` atomically with `0600` permissions, and redacted env secrets in `ToolManager.list_installed_servers()`.
- **Rich markup escaping**: Escaped untrusted assistant/tool strings in `ConversationUI.render()` to prevent Rich markup injection.
- **Tool gating enforcement**: Blocked inline `<tool_call>` execution when `tools_enabled=False` in `LLMProvider`.

### Fixed
- **Glitchy / breaking-up TTS on longer sentences**: Replaced drop-oldest queue eviction in `AudioPlayer.on_audio_chunk()` with interruptible backpressure (`max_queue_size=512`, `put(..., timeout=0.05)` gated by `_generation` and `_shutdown`) so fast TTS synthesis never drops audio chunks during long replies while barge-in remains instantaneous (`services/audio/src/audio_player.py`).
- **MCP dependency resolution failures on startup**: Updated `mcp_servers.json` and `install_tool.py` presets from invalid package pins to verified PyPI/npm versions (`mcp-server-time==2026.11.27`, `chuk-mcp-open-meteo==1.2.1`, `mcp-server-fetch==2026.11.27`, `mcp-server-sqlite==2025.4.25`, and current `@modelcontextprotocol/server-*` npm packages).
- **Duplicate MCP tool discovery on startup**: Made `ToolManager.initialize(force=False)` idempotent once initialized so `cli.py` + `LLMProvider.start()` only discover MCP servers once (`services/tools/src/manager.py`).
- **Short-opener stall in `ClauseChunker`**: Iterated all sentence/clause matches instead of stopping at the first short opener (`services/conversation/src/sentence_gate.py`).
- **Concurrency & lifecycle hardening**: Added monotonic generation counters and locking across `AudioPlayer`, `BaseTTSService`, `BargeInController`, `SentenceGate`, `ConversationManager`, and `SharedAudioBuffer` (clean shared-memory unlink on close).
- **Simulated LLM & Ollama calls in tests**: Patched unmocked Ollama `/api/tags` probes in `tests/test_setup.py` and added a global `autouse` pytest guard in `tests/conftest.py` that blocks any real outbound `httpx` or `urllib` HTTP/LLM calls during tests.
- **Weather MCP usability (`get_weather_forecast`)**: Exposed optional `location` parameter defaulting to `USER_LOCATION` with cached auto-geocoding, CSV whitespace normalization, default `current_weather=True`, WMO `weathercode` descriptions, and `BaseExceptionGroup` unwrapping in `MCPClientManager` (`services/tools/src/manager.py`, `services/tools/src/mcp_client.py`).
- **Assistant history tool-context leakage**: Removed `(Tool context: ...)` prefixing from `role="assistant"` history messages in `ConversationManager.on_generation_completed()` so models do not imitate or speak fabricated tool calls (`services/conversation/src/manager.py`).
- **DuckDuckGo empty-result retry sweep**: Stopped `DuckDuckGoSearch._run_text_search()` from sweeping `backend="auto"` when the primary backend cleanly returns empty results or `"No results found."` while preserving fallback on real backend errors (`services/tools/src/search.py`).

### Changed
- **Test suite expanded to 244 unit tests** (100% pass rate across `pytest` and `unittest`), adding `tests/test_audit_fixes.py`, `tests/conftest.py`, audio backpressure/interrupt regression tests in `tests/test_audio_player.py`, and targeted tool/LLM/history coverage; updated live benchmarks in `README.md` and `docs/benchmarks.md`.
- **Removed React Web UI (`tools/webapp/`)** and its GitHub Actions workflow (`.github/workflows/webapp.yml`), focusing on the Rich terminal CLI and FastAPI + WebRTC headless API.

---

## [0.1.0] - 2026-10-24

### Added
- **Local Voice-to-Voice Pipeline**: Fully offline STT (Moonshine), LLM (Ollama), and TTS (Pocket TTS / Kokoro ONNX) with sub-second E2E latency (`0.78s–0.83s`) via `ClauseChunker` and an in-process async loop.
- **Audio Processing**: Silero VAD, NLMS Acoustic Echo Cancellation (AEC), and `<50ms` barge-in interruption.
- **Tool Calling & Context Awareness**: Model Context Protocol (MCP) client/manager, DuckDuckGo search fallback, spoken filler bridge phrases, and multi-turn tool context injection.
- **Voice Cloning**: 10-second custom voice cloning CLI (`clone_voice.py`) saving `.safetensors` embeddings to `cloned_voices/`.
- **Setup & Personalization**: Interactive setup wizard (`setup.py`) with automatic Ollama/WSL host discovery and dynamic `.env` personalization (`USER_NAME`, `ASSISTANT_NAME`, `USER_LOCATION`, `USER_TIMEZONE`).
- **Benchmarking & Context Compaction**: Structured JSONL latency benchmarking (`--benchmark`), verbose CLI timeline (`--verbose`), wake-phrase trigger mode (`--trigger-mode`), and asynchronous background `ContextCompactor`.
- **Documentation & Benchmarks**: Comprehensive guides in `docs/` (`setup.md`, `running.md`, `configuration.md`, `architecture.md`, `audio-processing.md`, `tools-and-mcp.md`, `benchmarks.md`, `voice-cloning.md`).
