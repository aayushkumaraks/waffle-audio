# ---------------------------------------------------------------------------
# Static application constants
#
# All hard-coded URLs, model identifiers, file paths, and default values
# live here so they can be changed in one place.
# ---------------------------------------------------------------------------

import logging
import os
from pathlib import Path

_logger = logging.getLogger(__name__)
_TRUTHY = {"1", "true", "yes", "on"}
_ALLOWED_VOICE_EXTENSIONS = {".safetensors", ".wav", ".mp3", ".flac", ".ogg"}


def _load_env_file(filepath: Path | str = ".env") -> None:
    """Load key-value pairs from a .env file into os.environ if present.

    Preserves any variables already explicitly set in the process environment.
    """
    env_path = Path(filepath)
    if not env_path.is_file():
        fallback_path = Path(__file__).resolve().parent / filepath
        if fallback_path.is_file():
            env_path = fallback_path
        else:
            return
    try:
        with env_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    key, _, value = line.partition("=")
                    key = key.strip()
                    value = value.strip()
                    if len(value) >= 2 and (
                        (value[0] == '"' and value[-1] == '"')
                        or (value[0] == "'" and value[-1] == "'")
                    ):
                        value = value[1:-1]
                    if key not in os.environ:
                        os.environ[key] = value
    except Exception as exc:
        _logger.warning("Failed to load .env file %s: %s", env_path, exc)


# Load .env before defining any constants
_load_env_file(".env")


def _int_from_env(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default

    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer.") from exc


def _float_from_env(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default

    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a float.") from exc


def _bool_from_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in _TRUTHY


def _audio_device_from_env(name: str) -> int | str | None:
    value = os.getenv(name, "").strip()
    if not value or value.lower() in {"default", "none"}:
        return None
    if value.isdigit():
        return int(value)
    return value

# ---------------------------------------------------------------------------
# Personalization & User Identity (Loaded from .env or empty defaults)
# ---------------------------------------------------------------------------

USER_NAME: str = os.getenv("USER_NAME", "").strip()
USER_LOCATION: str = os.getenv("USER_LOCATION", "").strip()
USER_TIMEZONE: str = os.getenv("USER_TIMEZONE", "").strip()
ASSISTANT_NAME: str = os.getenv("ASSISTANT_NAME", "Waffle").strip()
TRIGGER_MODE: bool = _bool_from_env("VOICECHAT_TRIGGER_MODE", False)

# ---------------------------------------------------------------------------
# Audio Hardware Configuration
# ---------------------------------------------------------------------------

AUDIO_INPUT_DEVICE: int | str | None = _audio_device_from_env("AUDIO_INPUT_DEVICE")
AUDIO_OUTPUT_DEVICE: int | str | None = _audio_device_from_env("AUDIO_OUTPUT_DEVICE")

# ---------------------------------------------------------------------------
# External Tokens & Keys
# ---------------------------------------------------------------------------

GITHUB_PERSONAL_ACCESS_TOKEN: str = os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN", "").strip()

# ---------------------------------------------------------------------------
# Ollama / LLM
# ---------------------------------------------------------------------------

OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
# Keep the model resident in memory so turns never pay a cold-load penalty.
OLLAMA_KEEP_ALIVE: str = os.getenv("OLLAMA_KEEP_ALIVE", "30m")
# Hard cap on reply length (replies are spoken aloud, 2-3 short sentences).
OLLAMA_NUM_PREDICT: int = _int_from_env("OLLAMA_NUM_PREDICT", 160)
OLLAMA_NUM_CTX: int = _int_from_env("OLLAMA_NUM_CTX", 4096)
# Tool decision strategy: "auto" (>= OLLAMA_LLM_TOOL_MIN_PARAMS_B uses native LLM tool choice;
# smaller/unknown models use regex intent gating), "llm", or "regex".
OLLAMA_TOOL_DECISION_MODE: str = os.getenv("OLLAMA_TOOL_DECISION_MODE", "auto").strip().lower()
OLLAMA_LLM_TOOL_MIN_PARAMS_B: float = _float_from_env("OLLAMA_LLM_TOOL_MIN_PARAMS_B", 4.0)

# ---------------------------------------------------------------------------
# MCP & Tool Calling
# ---------------------------------------------------------------------------

MCP_CONFIG_PATH: Path = Path(os.getenv("VOICECHAT_MCP_CONFIG", "mcp_servers.json"))
TOOLS_ENABLED: bool = _bool_from_env("VOICECHAT_TOOLS_ENABLED", False)
DUCKDUCKGO_SEARCH_ENABLED: bool = _bool_from_env("VOICECHAT_DDGS_ENABLED", True)
DUCKDUCKGO_MAX_RESULTS: int = _int_from_env("VOICECHAT_DDGS_MAX_RESULTS", 4)
DUCKDUCKGO_BACKEND: str = os.getenv("VOICECHAT_DDGS_BACKEND", "yahoo,startpage,duckduckgo")
DUCKDUCKGO_TIMEOUT: float = _float_from_env("VOICECHAT_DDGS_TIMEOUT", 5.0)
FILLER_PHRASES_ENABLED: bool = _bool_from_env("VOICECHAT_FILLER_PHRASES_ENABLED", True)
FILLER_CACHE_DIR: str = os.getenv("VOICECHAT_FILLER_CACHE_DIR", ".cache/filler_phrases")

# ---------------------------------------------------------------------------
# Context Compactor (Asynchronous Background Conversation Compaction)
# ---------------------------------------------------------------------------

CONTEXT_COMPACTOR_ENABLED: bool = _bool_from_env("VOICECHAT_COMPACTOR_ENABLED", True)
# Trigger compaction when history reaches or exceeds this number of turns (turn = user+assistant pair)
CONTEXT_COMPACTOR_MAX_TURNS: int = _int_from_env("VOICECHAT_COMPACTOR_MAX_TURNS", 6)
# Trigger compaction if total characters across history exceeds this limit (~1500 tokens)
CONTEXT_COMPACTOR_CHAR_LIMIT: int = _int_from_env("VOICECHAT_COMPACTOR_CHAR_LIMIT", 6000)
# Recent turns (pairs) to always preserve verbatim at the end of the history
CONTEXT_COMPACTOR_PRESERVE_TURNS: int = _int_from_env("VOICECHAT_COMPACTOR_PRESERVE_TURNS", 2)
# When false (default), uses fast non-blocking heuristic summarizer to prevent Ollama inference contention
CONTEXT_COMPACTOR_USE_LLM: bool = _bool_from_env("VOICECHAT_COMPACTOR_USE_LLM", False)



# ---------------------------------------------------------------------------
# Sentence Gate (silence interval before LLM invocation)
# ---------------------------------------------------------------------------

SENTENCE_GATE_GAP_TIMEOUT: float = _float_from_env("VOICECHAT_GAP_TIMEOUT", 0.5)
SENTENCE_GATE_QUICK_FIRE_TIMEOUT: float = _float_from_env("VOICECHAT_QUICK_FIRE_TIMEOUT", 0.25)
SENTENCE_GATE_EAGERNESS: str = os.getenv("VOICECHAT_TURN_EAGERNESS", "normal").strip().lower()

# ---------------------------------------------------------------------------
# Barge-in / echo cancellation (experimental, opt-in)
#
# When disabled (default) the CLI microphone is muted while the assistant is
# speaking, so the assistant can never hear and answer itself.  When enabled,
# the microphone stays live during playback for interruption detection; this
# needs headphones or a good acoustic setup, because the software echo
# canceller cannot fully remove loudspeaker echo.
# ---------------------------------------------------------------------------

BARGE_IN_ENABLED: bool = _bool_from_env("VOICECHAT_BARGE_IN_ENABLED", False)
AEC_ENABLED: bool = _bool_from_env("VOICECHAT_AEC_ENABLED", False)


# ---------------------------------------------------------------------------
# TTS backend selection
# ---------------------------------------------------------------------------

TTS_BACKEND: str = os.getenv("VOICECHAT_TTS_BACKEND", "pocket").lower()
KOKORO_MODEL_PATH: str = "voiceModels/kokoro-v1.0.onnx"
KOKORO_VOICES_PATH: str = "voiceModels/voices-v1.0.bin"
KOKORO_DEFAULT_VOICE: str = "af_sarah"
KOKORO_DEFAULT_LANGUAGE: str = "en-us"
POCKET_TTS_DEFAULT_VOICE: str = "anna"
POCKET_TTS_DEFAULT_LANGUAGE: str = "english"
VOICECHAT_TTS_VOICE: str = os.getenv("VOICECHAT_TTS_VOICE", "").strip() or POCKET_TTS_DEFAULT_VOICE
# On WSL2, set VOICECHAT_POCKET_TTS_CACHE_DIR to a Linux-native path (e.g.
# ~/.cache/waffle-audio/pocket-tts) to avoid NTFS DrvFs cold-load latency.
POCKET_TTS_CACHE_DIR: str = os.getenv(
    "VOICECHAT_POCKET_TTS_CACHE_DIR", "voiceModels/pocket-tts-cache"
)
CLONED_VOICES_DIR: Path = Path(os.getenv("VOICECHAT_CLONED_VOICES_DIR", "cloned_voices"))
TTS_QUANTIZE: bool = _bool_from_env("VOICECHAT_TTS_QUANTIZE", False)

# Qwen3-TTS (0.6B) optional backend defaults
QWEN_TTS_MODEL: str = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
QWEN_TTS_DEFAULT_VOICE: str = "Ryan"
QWEN_TTS_DEFAULT_LANGUAGE: str = "English"
QWEN_TTS_CACHE_DIR: str = "voiceModels/qwen-tts-cache"


def list_cloned_voices(directory: Path | str | None = None) -> list[str]:
    """Return a sorted list of cloned voice names found in the directory."""
    target_dir = Path(directory) if directory is not None else CLONED_VOICES_DIR
    if not target_dir.is_dir():
        return []
    return sorted(
        p.stem
        for p in target_dir.glob("*.safetensors")
        if p.is_file() and not p.name.startswith(".")
    )


def resolve_voice_spec(
    voice: str | None,
    default: str = POCKET_TTS_DEFAULT_VOICE,
    *,
    allow_external_path: bool = False,
) -> str:
    """Resolve a voice name or cloned-voice file path for TTS engines.

    Restricts local file resolution to ``CLONED_VOICES_DIR`` by default to
    prevent path traversal and arbitrary file probing. Set
    ``allow_external_path=True`` only for trusted CLI file arguments.
    """
    v = (voice or "").strip()
    if not v:
        v = default

    if "\x00" in v:
        raise ValueError("Voice specifier must not contain null bytes.")

    candidate = Path(v)
    if ".." in candidate.parts:
        raise ValueError(f"Path traversal is not allowed in voice specifier: {v!r}")

    if allow_external_path and candidate.is_file():
        resolved = candidate.resolve()
        if resolved.suffix.lower() not in _ALLOWED_VOICE_EXTENSIONS:
            raise ValueError(f"Unsupported voice file extension: {resolved.suffix!r}")
        return str(resolved)

    # Reject absolute paths or path separators when external paths are disallowed
    if not allow_external_path and (candidate.is_absolute() or "/" in v or "\\" in v):
        raise ValueError(f"External file paths are not allowed in voice specifier: {v!r}")

    cloned_root = CLONED_VOICES_DIR.resolve()

    safetensors_path = (cloned_root / f"{v}.safetensors").resolve()
    if safetensors_path.is_relative_to(cloned_root) and safetensors_path.is_file():
        return str(safetensors_path)

    named_file = (cloned_root / v).resolve()
    if (
        named_file.is_relative_to(cloned_root)
        and named_file.is_file()
        and named_file.suffix.lower() in _ALLOWED_VOICE_EXTENSIONS
    ):
        return str(named_file)

    return v

# ---------------------------------------------------------------------------
# HTTP API
# ---------------------------------------------------------------------------

API_HOST: str = os.getenv("VOICECHAT_API_HOST", "127.0.0.1")
API_PORT: int = _int_from_env("VOICECHAT_API_PORT", 3000)

# Browser origins allowed to call the API. Empty string disables CORS.
API_CORS_ALLOW_ORIGINS: str = os.getenv(
    "VOICECHAT_CORS_ALLOW_ORIGINS",
    "http://localhost:3000,http://127.0.0.1:3000,"
    "http://localhost:8000,http://127.0.0.1:8000",
)

# ---------------------------------------------------------------------------
# Benchmarking & Performance Profiling
# ---------------------------------------------------------------------------

_BENCHMARK_FLAG: bool = _bool_from_env("BENCHMARK_ENABLED", False)


def is_benchmark_enabled() -> bool:
    """Return True if performance benchmarking and latency logging is enabled."""
    return _BENCHMARK_FLAG


def set_benchmark_enabled(enabled: bool) -> None:
    """Dynamically enable or disable performance benchmarking across the process."""
    global _BENCHMARK_FLAG, BENCHMARK_ENABLED
    _BENCHMARK_FLAG = bool(enabled)
    BENCHMARK_ENABLED = _BENCHMARK_FLAG


BENCHMARK_ENABLED: bool = _BENCHMARK_FLAG

