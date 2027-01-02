"""Qwen3-TTS (0.6B) backend implementation with streaming support."""
from __future__ import annotations

import contextlib
import logging
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from constants import (
    QWEN_TTS_CACHE_DIR,
    QWEN_TTS_DEFAULT_LANGUAGE,
    QWEN_TTS_DEFAULT_VOICE,
    QWEN_TTS_MODEL,
)

# Qwen3-TTS uses Hugging Face downloads for model weights. Pin HF_HOME before
# importing hf_cache / huggingface_hub so constants pick up the project cache dir.
# (Safe because tts_service.py imports this module lazily only for backend="qwen".)
os.environ.setdefault("HF_HOME", str(Path(QWEN_TTS_CACHE_DIR).resolve()))

from .base_tts_service import BaseTTSService
from .hf_cache import load_local_first
from .tts_types import AudioBuffer, ServiceNotStarted, TTSConfig, TTSServiceError

logger = logging.getLogger(__name__)

_QWEN_SPEAKERS: dict[str, str] = {
    "vivian": "Vivian",
    "serena": "Serena",
    "uncle_fu": "Uncle_Fu",
    "dylan": "Dylan",
    "eric": "Eric",
    "ryan": "Ryan",
    "aiden": "Aiden",
    "ono_anna": "Ono_Anna",
    "sohee": "Sohee",
}

_QWEN_LANGUAGES: dict[str, str] = {
    "en": "English",
    "en-us": "English",
    "en-gb": "English",
    "english": "English",
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "chinese": "Chinese",
    "ja": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "korean": "Korean",
    "de": "German",
    "german": "German",
    "fr": "French",
    "french": "French",
    "ru": "Russian",
    "russian": "Russian",
    "pt": "Portuguese",
    "portuguese": "Portuguese",
    "es": "Spanish",
    "spanish": "Spanish",
    "it": "Italian",
    "italian": "Italian",
    "auto": "Auto",
}

_DEFAULT_SAMPLE_RATE = 24000
_DEFAULT_CHUNK_SIZE = 8


def _resolve_speaker(voice: str | None) -> str:
    """Map a requested voice name to a canonical Qwen3-TTS preset speaker."""
    default = _QWEN_SPEAKERS.get((QWEN_TTS_DEFAULT_VOICE or "Ryan").strip().lower(), "Ryan")
    if not voice or not voice.strip():
        return default
    key = voice.strip().lower()
    if key in _QWEN_SPEAKERS:
        return _QWEN_SPEAKERS[key]
    logger.warning(
        "Voice '%s' is not a Qwen3-TTS preset speaker; falling back to '%s'.",
        voice,
        default,
    )
    return default


def _resolve_language(language: str | None) -> str:
    """Map a language code or name to a canonical Qwen3-TTS language string."""
    default = _QWEN_LANGUAGES.get(
        (QWEN_TTS_DEFAULT_LANGUAGE or "English").strip().lower(), "English"
    )
    if not language or not language.strip():
        return default
    key = language.strip().lower()
    if key in _QWEN_LANGUAGES:
        return _QWEN_LANGUAGES[key]
    return language.strip().title()


def _resolve_device_and_dtype() -> tuple[str, Any]:
    """Auto-detect torch device and optimal dtype for Qwen3-TTS."""
    import torch

    if torch.cuda.is_available():
        is_bf16 = hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
        return "cuda", (torch.bfloat16 if is_bf16 else torch.float16)
    return "cpu", torch.float32


def _to_float32_1d(audio: Any) -> AudioBuffer:
    """Convert a torch tensor or array-like audio buffer to 1D float32 numpy array."""
    if hasattr(audio, "detach"):
        arr = audio.detach().cpu().numpy()
    else:
        arr = np.asarray(audio)
    return np.asarray(arr, dtype=np.float32).reshape(-1)


def _unpack_stream_item(item: Any) -> tuple[Any, int]:
    """Unpack either ``(chunk, sr)`` or ``(chunk, sr, timing)`` from streaming generators."""
    if isinstance(item, tuple):
        if len(item) >= 2:
            return item[0], int(item[1])
        if len(item) == 1:
            return item[0], _DEFAULT_SAMPLE_RATE
    return item, _DEFAULT_SAMPLE_RATE


@contextlib.contextmanager
def _unwrap_stdout_proxy() -> Iterator[None]:
    """Temporarily unwrap Rich's FileProxy on sys.stdout to prevent a
    FileProxy <-> _FilteredStdout recursion loop inside faster-qwen3-tts."""
    proxied = getattr(sys.stdout, "rich_proxied_file", None)
    if proxied is None:
        yield
        return
    original = sys.stdout
    sys.stdout = proxied
    try:
        yield
    finally:
        if sys.stdout is proxied:
            sys.stdout = original


def _safe_default_rope_parameters(
    config: Any,
    device: Any = None,
    seq_len: Any = None,
    layer_type: Any = None,
) -> tuple[Any, float]:
    """Compute default RoPE inverse frequencies for both transformers 4.x and 5.x configs."""
    import torch

    del seq_len, layer_type
    rope_params = getattr(config, "rope_parameters", None)
    base = getattr(config, "rope_theta", None)
    if base is None and isinstance(rope_params, dict):
        base = rope_params.get("rope_theta")
    if base is None:
        base = 10000.0
    partial = getattr(config, "partial_rotary_factor", None)
    if partial is None and isinstance(rope_params, dict):
        partial = rope_params.get("partial_rotary_factor")
    partial_rotary_factor = 1.0 if partial is None else float(partial)
    head_dim = getattr(config, "head_dim", None) or (
        config.hidden_size // config.num_attention_heads
    )
    dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (
        float(base)
        ** (
            torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float)
            / dim
        )
    )
    return inv_freq, 1.0


def _patch_qwen_mimi_compat(
    base_cls: type | None = None,
    encoder_cls: type | None = None,
) -> None:
    """Allow qwen-tts-hf's Qwen3TTSTokenizerV2Encoder.__init__ to assign None to
    MimiModel's read-only ``upsample`` and ``decoder_transformer`` properties
    introduced in transformers 5.x, and handle nested ``rope_parameters``."""
    is_live_patch = base_cls is None or encoder_cls is None
    if is_live_patch:
        try:
            from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import (
                Qwen3TTSTokenizerV2Encoder,
            )
            from transformers.models.mimi.modeling_mimi import MimiModel
        except ImportError:
            return
        base_cls = MimiModel
        encoder_cls = Qwen3TTSTokenizerV2Encoder

    for attr in ("upsample", "decoder_transformer"):
        prop = getattr(base_cls, attr, None)
        if isinstance(prop, property) and prop.fset is None:
            setattr(encoder_cls, attr, property(prop.fget, lambda _self, _val: None))

    if is_live_patch:
        try:
            import qwen_tts._transformers_compat as qwen_compat
            from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

            qwen_compat._default_rope_parameters = _safe_default_rope_parameters
            ROPE_INIT_FUNCTIONS["default"] = _safe_default_rope_parameters
        except ImportError:
            pass


class QwenTTSService(BaseTTSService):
    """Qwen3-TTS (0.6B) backend using ``faster-qwen3-tts`` with ``qwen-tts`` fallback."""

    def __init__(self, config: TTSConfig) -> None:
        super().__init__(config)
        self._engine: Any = None
        self._runtime: str | None = None

    def _load_engine(self) -> None:
        logger.info("Initializing Qwen3-TTS runtime (loading PyTorch)...")
        device, dtype = _resolve_device_and_dtype()

        # FasterQwen3TTS uses CUDA graphs and raises on CPU; use it only on CUDA.
        FasterQwen3TTS = None
        if device.startswith("cuda"):
            try:
                from faster_qwen3_tts import FasterQwen3TTS  # type: ignore[assignment]
            except ImportError:
                FasterQwen3TTS = None

        if FasterQwen3TTS is not None:
            def load_faster() -> Any:
                with _unwrap_stdout_proxy():
                    _patch_qwen_mimi_compat()
                    return FasterQwen3TTS.from_pretrained(
                        QWEN_TTS_MODEL, device=device, dtype=dtype
                    )

            logger.info(
                "Loading Qwen3-TTS model '%s' on %s (imports & first-run download may take a minute)...",
                QWEN_TTS_MODEL,
                device,
            )
            engine = load_local_first(load_faster, description=QWEN_TTS_MODEL)
            if hasattr(engine, "warmup"):
                logger.info("Capturing Qwen3-TTS CUDA graphs (one-time warmup)...")
                try:
                    engine.warmup(prefill_len=64)
                except Exception as exc:
                    logger.debug("Qwen3-TTS warmup skipped: %s", exc)
            self._engine = engine
            self._runtime = "faster"
            logger.info("Loaded Qwen3-TTS (%s) via faster-qwen3-tts on %s.", QWEN_TTS_MODEL, device)
            return

        try:
            from qwen_tts import Qwen3TTSModel
        except ImportError as exc:
            raise TTSServiceError(
                "Qwen3-TTS backend requires 'faster-qwen3-tts' or 'qwen-tts'. "
                "Install with: uv sync"
            ) from exc

        def load_official() -> Any:
            with _unwrap_stdout_proxy():
                _patch_qwen_mimi_compat()
                return Qwen3TTSModel.from_pretrained(
                    QWEN_TTS_MODEL, device_map=device, dtype=dtype
                )

        logger.info(
            "Loading Qwen3-TTS model '%s' on %s (imports & first-run download may take a minute)...",
            QWEN_TTS_MODEL,
            device,
        )
        self._engine = load_local_first(load_official, description=QWEN_TTS_MODEL)
        self._runtime = "official"
        logger.info("Loaded Qwen3-TTS (%s) via qwen-tts on %s.", QWEN_TTS_MODEL, device)

    def _unload_engine(self) -> None:
        self._engine = None
        self._runtime = None
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            try:
                if torch_mod.cuda.is_available():
                    torch_mod.cuda.empty_cache()
            except Exception:
                pass

    def _stream_audio(self, text: str) -> tuple[Iterator[AudioBuffer], int]:
        if self._engine is None:
            raise ServiceNotStarted("QwenTTSService engine is not loaded.")

        engine = self._engine
        speaker = _resolve_speaker(self._config.voice)
        language = _resolve_language(self._config.language)

        if self._runtime == "faster" and hasattr(engine, "generate_custom_voice_streaming"):
            iterator = iter(
                engine.generate_custom_voice_streaming(
                    text=text,
                    language=language,
                    speaker=speaker,
                    chunk_size=_DEFAULT_CHUNK_SIZE,
                )
            )
            try:
                first_item = next(iterator)
            except StopIteration:
                return iter(()), _DEFAULT_SAMPLE_RATE
            first_chunk, sample_rate = _unpack_stream_item(first_item)

            def stream_faster() -> Iterator[AudioBuffer]:
                yield _to_float32_1d(first_chunk)
                for item in iterator:
                    chunk, _ = _unpack_stream_item(item)
                    yield _to_float32_1d(chunk)

            return stream_faster(), sample_rate

        wavs, sr = engine.generate_custom_voice(
            text=text,
            language=language,
            speaker=speaker,
        )
        sample_rate = int(sr)
        first_wav = wavs[0] if isinstance(wavs, (list, tuple)) and len(wavs) > 0 else wavs
        pcm = _to_float32_1d(first_wav)
        slice_len = max(1, sample_rate // 5)  # ~200ms slices for responsive barge-in

        def stream_sliced() -> Iterator[AudioBuffer]:
            for offset in range(0, len(pcm), slice_len):
                yield pcm[offset : offset + slice_len]

        return stream_sliced(), sample_rate
