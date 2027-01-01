"""Unified In-Process Voice Pipeline.

Consolidates VAD, AEC, STT, ConversationManager, LLM, TTS, and AudioPlayer
into a single in-process async pipeline passing raw NumPy float32 audio buffers
directly in memory without network or JSON serialization overhead.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

import numpy as np
import numpy.typing as npt

from constants import FILLER_CACHE_DIR
from services.audio.src import AudioPlaybackListener, AudioPlayer
from services.audio_processing.src import (
    AcousticEchoCanceller,
    AECConfig,
    BargeInController,
    EchoCanceller,
    PassthroughEchoCanceller,
    VADConfig,
    VADService,
    resample_audio,
)
from services.conversation.src import ConversationManager
from services.llm.src import LLMListener, LLMProvider, LLMProviderConfig, LLMService
from services.stt.src import AudioQueueFull, STTConfig, STTListener, STTService
from services.tools import ToolManager
from services.tts.src import TTSConfig, TTSService

logger = logging.getLogger(__name__)

AudioBuffer = npt.NDArray[np.float32]


class UnifiedPipeline:
    """Unified in-process voice-to-voice assistant pipeline."""

    def __init__(
        self,
        *,
        vad_config: VADConfig | None = None,
        aec_config: AECConfig | None = None,
        stt_config: STTConfig | None = None,
        llm_config: LLMProviderConfig | None = None,
        tool_manager: ToolManager | None = None,
        tts_config: TTSConfig | None = None,
        enable_aec: bool = True,
        on_user_turn: Callable[[str], None] | None = None,
        trigger_mode: bool = False,
        assistant_name: str | None = None,
    ) -> None:
        self.vad = VADService(vad_config or VADConfig())

        self.echo_canceller: EchoCanceller = (
            AcousticEchoCanceller(aec_config or AECConfig())
            if enable_aec
            else PassthroughEchoCanceller()
        )
        self.stt = STTService(stt_config)
        self.provider = LLMProvider(llm_config or LLMProviderConfig(), tool_manager=tool_manager)
        self.llm = LLMService(self.provider)
        self.tts = TTSService(tts_config or TTSConfig())

        self.player = AudioPlayer()

        # Connect TTS to Player
        self.tts.add_listener(self.player)

        # Connect PhraseManager to active TTS pipeline and player for cached filler playback
        self.provider.set_tts(self.tts)
        self.provider.set_audio_player(self.player)
        self.provider.phrase_manager.set_cache_dir(FILLER_CACHE_DIR)


        # Wire conversation manager
        self.manager = ConversationManager(
            stt=self.stt,
            llm=self.llm,
            tts=self.tts,
            on_user_turn=on_user_turn,
            trigger_mode=trigger_mode,
            assistant_name=assistant_name or "Waffle",
        )

        # Wire instant interruption / barge-in controller
        self.barge_in_controller = BargeInController(
            player=self.player,
            manager=self.manager,
            tts=self.tts,
            llm=self.llm,
        )
        self.vad.add_listener(self.barge_in_controller)
        self.vad.add_listener(self.manager.vad_listener)

        # Feed audio player playback monitor to AEC reference input
        self.player.add_playback_monitor(self.echo_canceller.feed_reference)

        self._lock = threading.RLock()
        self._started = False
        self._last_drop_warn = 0.0

    def start(self) -> None:
        """Start all underlying services in-process, rolling back on failure."""
        with self._lock:
            if self._started:
                return

            ordered = [
                ("vad", self.vad),
                ("player", self.player),
                ("tts", self.tts),
                ("llm", self.llm),
                ("manager", self.manager),
                ("stt", self.stt),
            ]
            started: list[tuple[str, object]] = []
            try:
                for name, svc in ordered:
                    svc.start()  # type: ignore[attr-defined]
                    started.append((name, svc))
            except Exception:
                for name, svc in reversed(started):
                    try:
                        svc.stop()  # type: ignore[attr-defined]
                    except Exception:
                        logger.exception("Failed rolling back service '%s' during start.", name)
                raise

            self._started = True
            self.provider.phrase_manager.prewarm_cache_async(
                categories=("search", "weather", "time", "general"),
                phrases_per_category=2,
            )
            logger.info("Unified voice pipeline started in-process.")

    def stop(self) -> None:
        """Stop all underlying pipeline services cleanly."""
        with self._lock:
            if not self._started:
                return
            self._started = False

            for name, svc in (
                ("vad", self.vad),
                ("stt", self.stt),
                ("manager", self.manager),
                ("llm", self.llm),
                ("tts", self.tts),
                ("player", self.player),
            ):
                try:
                    svc.stop()  # type: ignore[attr-defined]
                except Exception:
                    logger.exception("Error stopping service '%s'.", name)

            logger.info("Unified voice pipeline stopped.")

    def feed_microphone_audio(
        self,
        audio: AudioBuffer,
        sample_rate: int = 16000,
    ) -> None:
        """Feed raw microphone audio directly into the in-process pipeline.

        Applies:
        1. Acoustic echo cancellation (subtracts active speaker playback)
        2. Voice activity detection (gates silence and preserves 150-200ms pre-roll)
        3. Moonshine streaming STT
        """
        with self._lock:
            if not self._started or audio.size == 0:
                return

            arr = np.asarray(audio, dtype=np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=-1)
            flat_audio = arr.ravel()

            # 1. Echo Cancellation
            cleaned_audio = self.echo_canceller.process(flat_audio, sample_rate)

            # Resample to 16 kHz if necessary
            if sample_rate != 16000:
                cleaned_audio = resample_audio(cleaned_audio, sample_rate, 16000)
                sample_rate = 16000

            # 2. Voice Activity Detection (monitors speech start/end for barge-in)
            self.vad.process(cleaned_audio, sample_rate)

            # 3. Moonshine STT (requires continuous audio including silence to finalize lines)
            try:
                self.stt.push(cleaned_audio, sample_rate)
            except AudioQueueFull:
                now = time.monotonic()
                if now - self._last_drop_warn >= 5.0:
                    self._last_drop_warn = now
                    logger.warning("STT audio queue full; dropping microphone frame.")

    def barge_in(self) -> None:
        """Manually trigger barge-in interruption."""
        self.barge_in_controller.trigger_barge_in()

    def add_transcript_listener(self, listener: STTListener) -> None:
        self.stt.add_listener(listener)

    def add_llm_listener(self, listener: LLMListener) -> None:
        self.llm.add_listener(listener)

    def add_playback_listener(self, listener: AudioPlaybackListener) -> None:
        self.player.add_playback_listener(listener)
