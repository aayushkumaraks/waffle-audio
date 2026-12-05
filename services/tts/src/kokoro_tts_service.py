"""Kokoro backend retained for the feature-flag rollout."""
from __future__ import annotations

import asyncio
import queue
import threading
from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from kokoro_onnx import Kokoro

from constants import KOKORO_DEFAULT_LANGUAGE, KOKORO_DEFAULT_VOICE
from .base_tts_service import BaseTTSService
from .tts_types import AudioBuffer, ServiceNotStarted, TTSConfig

_SENTINEL = object()


class KokoroTTSService(BaseTTSService):
    def __init__(self, config: TTSConfig) -> None:
        super().__init__(config)
        self._engine: Kokoro | None = None

    def _load_engine(self) -> None:
        from kokoro_onnx import Kokoro

        self._engine = Kokoro(
            model_path=self._config.model_path,
            voices_path=self._config.voices_path,
        )

    def _unload_engine(self) -> None:
        self._engine = None

    def _stream_audio(self, text: str) -> tuple[Iterator[AudioBuffer], int]:
        if self._engine is None:
            raise ServiceNotStarted("KokoroTTSService engine is not loaded.")

        engine = self._engine
        voice = self._config.voice or KOKORO_DEFAULT_VOICE
        speed = self._config.speed
        lang = self._config.language or KOKORO_DEFAULT_LANGUAGE

        chunk_queue: queue.Queue[object] = queue.Queue(maxsize=8)
        cancel_event = threading.Event()
        rate_ready = threading.Event()
        rate_holder = [24000]
        error_holder: list[BaseException | None] = [None]

        async def produce() -> None:
            try:
                async for audio, sr in engine.create_stream(
                    text=text, voice=voice, speed=speed, lang=lang
                ):
                    if not rate_ready.is_set():
                        rate_holder[0] = sr
                        rate_ready.set()
                    if cancel_event.is_set():
                        break
                    chunk = audio.astype(np.float32, copy=False)
                    while not cancel_event.is_set():
                        try:
                            chunk_queue.put(chunk, timeout=0.05)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:
                error_holder[0] = exc
            finally:
                rate_ready.set()
                try:
                    chunk_queue.put(_SENTINEL, timeout=0.5)
                except queue.Full:
                    pass

        producer_thread = threading.Thread(
            target=lambda: asyncio.run(produce()),
            name="kokoro-stream-producer",
            daemon=True,
        )
        producer_thread.start()
        rate_ready.wait(timeout=30.0)

        def stream() -> Iterator[AudioBuffer]:
            try:
                while True:
                    item = chunk_queue.get()
                    if item is _SENTINEL:
                        break
                    yield item  # type: ignore[misc]
                if error_holder[0] is not None:
                    raise error_holder[0]
            finally:
                cancel_event.set()
                producer_thread.join(timeout=2.0)

        return stream(), rate_holder[0]
