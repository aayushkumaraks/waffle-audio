"""Pocket TTS backend implementation."""
from __future__ import annotations
import os
from collections.abc import Iterator
from pathlib import Path
import numpy as np
from constants import (
    POCKET_TTS_CACHE_DIR,
    POCKET_TTS_DEFAULT_LANGUAGE,
    POCKET_TTS_DEFAULT_VOICE,
    resolve_voice_spec,
)

from typing import TYPE_CHECKING

# Pocket TTS uses Hugging Face downloads for model weights and bundled voices.
# Pin their cache to a project-owned, persistent directory before importing it.
os.environ.setdefault("HF_HOME", str(Path(POCKET_TTS_CACHE_DIR).resolve()))

if TYPE_CHECKING:
    from pocket_tts import TTSModel
from .base_tts_service import BaseTTSService
from .hf_cache import load_local_first
from .tts_types import AudioBuffer, ServiceNotStarted, TTSConfig
class PocketTTSService(BaseTTSService):
    def __init__(self, config: TTSConfig) -> None:
        super().__init__(config); self._engine: TTSModel | None = None; self._voice_state: object | None = None
    def _load_engine(self) -> None:
        from pocket_tts import TTSModel
        def load() -> tuple[TTSModel, object]:
            engine = TTSModel.load_model(language=self._config.language or POCKET_TTS_DEFAULT_LANGUAGE, quantize=self._config.quantize)
            voice_target = resolve_voice_spec(self._config.voice or POCKET_TTS_DEFAULT_VOICE)
            return engine, engine.get_state_for_audio_prompt(voice_target)
        # Local cache first (no network); contact Hugging Face only if data is missing.
        engine, self._voice_state = load_local_first(load, description="Pocket TTS"); self._engine = engine
    def _unload_engine(self) -> None:
        self._engine = None; self._voice_state = None
    def _stream_audio(self, text: str) -> tuple[Iterator[AudioBuffer], int]:
        if self._engine is None or self._voice_state is None:
            raise ServiceNotStarted("PocketTTSService engine is not loaded.")
        def stream() -> Iterator[AudioBuffer]:
            for chunk in self._engine.generate_audio_stream(self._voice_state, text):
                yield chunk.detach().cpu().numpy().reshape(-1).astype(np.float32, copy=False)
        return stream(), self._engine.sample_rate
