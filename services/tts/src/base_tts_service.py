"""Queue and listener plumbing shared by TTS backends."""
from __future__ import annotations

import logging
import queue
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator

import numpy as np

from constants import is_benchmark_enabled
from .tts_types import (
    AudioBuffer,
    ServiceAlreadyStarted,
    ServiceNotStarted,
    SpeechQueueFull,
    TTSConfig,
    TTSListener,
)

logger = logging.getLogger(__name__)
_STOP = object()


class BaseTTSService(ABC):
    def __init__(self, config: TTSConfig) -> None:
        self._config = config
        self._listeners: list[TTSListener] = []
        self._listeners_lock = threading.Lock()
        self._speech_queue: queue.Queue[tuple[int, str] | object] = queue.Queue(config.queue_size)
        self._worker_thread: threading.Thread | None = None
        self._engine_lock = threading.Lock()
        self._started = False
        self._shutdown = threading.Event()
        # Number of texts queued or currently being synthesized, plus interrupt epoch.
        self._pending = 0
        self._epoch = 0
        self._pending_lock = threading.Lock()

    @property
    def is_busy(self) -> bool:
        """True while any text is queued or still being synthesized."""
        with self._pending_lock:
            return self._pending > 0

    def _change_pending(self, delta: int) -> None:
        with self._pending_lock:
            self._pending = max(0, self._pending + delta)

    def start(self) -> None:
        if self._started:
            raise ServiceAlreadyStarted("TTSService is already started.")
        with self._engine_lock:
            self._load_engine()
        self._shutdown.clear()
        self._started = True
        self._worker_thread = threading.Thread(
            target=self._process_speech_queue, name="tts-worker", daemon=True
        )
        self._worker_thread.start()

    def stop(self) -> None:
        if not self._started:
            raise ServiceNotStarted("TTSService is not started.")

        self._shutdown.set()
        self.interrupt()
        try:
            self._speech_queue.put_nowait(_STOP)
        except queue.Full:
            pass

        if self._worker_thread is not None:
            self._worker_thread.join(timeout=5)
        self._worker_thread = None

        # Drain any residual items and reset pending count
        while True:
            try:
                self._speech_queue.get_nowait()
            except queue.Empty:
                break
        with self._pending_lock:
            self._pending = 0

        with self._engine_lock:
            self._unload_engine()
            self._started = False

    def speak(self, text: str) -> None:
        if not self._started:
            raise ServiceNotStarted("TTSService is not started.")
        with self._pending_lock:
            epoch = self._epoch
            self._pending += 1
        try:
            self._speech_queue.put_nowait((epoch, text))
        except queue.Full as exc:
            self._change_pending(-1)
            raise SpeechQueueFull("Speech queue is full.") from exc

    def interrupt(self) -> None:
        """Purge pending text and stop the in-flight synthesis for instant barge-in."""
        with self._pending_lock:
            self._epoch += 1
            drained = 0
            while True:
                try:
                    item = self._speech_queue.get_nowait()
                except queue.Empty:
                    break
                if item is _STOP:
                    continue
                drained += 1
            self._pending = max(0, self._pending - drained)

    def add_listener(self, listener: TTSListener) -> None:
        with self._listeners_lock:
            if listener not in self._listeners:
                self._listeners.append(listener)

    def remove_listener(self, listener: TTSListener) -> None:
        with self._listeners_lock:
            if listener in self._listeners:
                self._listeners.remove(listener)

    def _snapshot_listeners(self) -> tuple[TTSListener, ...]:
        with self._listeners_lock:
            return tuple(self._listeners)

    def synthesize_direct(self, text: str) -> tuple[AudioBuffer, int]:
        if not self._started:
            raise ServiceNotStarted("TTSService is not started.")
        with self._engine_lock:
            if not self._started:
                raise ServiceNotStarted("TTSService is not started.")
            chunks, rate = self._stream_audio(text)
            chunk_list = list(chunks)
        return (
            np.concatenate(chunk_list).astype(np.float32)
            if chunk_list
            else np.zeros(0, dtype=np.float32),
            rate,
        )

    def _process_speech_queue(self) -> None:
        while not self._shutdown.is_set():
            try:
                item = self._speech_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if item is _STOP:
                return

            if isinstance(item, tuple) and len(item) == 2:
                epoch, text = item
            else:
                with self._pending_lock:
                    epoch = self._epoch
                text = str(item)

            t_synth_start = time.perf_counter()
            t_first_chunk: float | None = None
            total_samples = 0
            sample_rate = 24000
            try:
                with self._pending_lock:
                    stale = self._epoch != epoch
                if stale or self._shutdown.is_set():
                    continue

                with self._engine_lock:
                    if self._shutdown.is_set():
                        return
                    self._dispatch_synthesis_started()
                    chunks, rate = self._stream_audio(text)
                    first = True
                    for audio in chunks:
                        if self._shutdown.is_set() or self._epoch != epoch:
                            break  # interrupted: drop the rest of this utterance
                        if t_first_chunk is None:
                            t_first_chunk = time.perf_counter()
                        total_samples += len(audio)
                        sample_rate = rate
                        self._dispatch_audio_chunk(audio, rate, text=text if first else "")
                        first = False
            except Exception:
                logger.exception("Speech synthesis failed.")
            finally:
                if is_benchmark_enabled():
                    t_synth_end = time.perf_counter()
                    synth_dur = t_synth_end - t_synth_start
                    first_chunk_latency = (t_first_chunk - t_synth_start) if t_first_chunk else synth_dur
                    audio_dur = (total_samples / sample_rate) if sample_rate > 0 else 0.0
                    rtf = (synth_dur / audio_dur) if audio_dur > 0 else 0.0
                    logger.info(
                        "[TTS BENCHMARK] Synthesized '%s' in %.3fs (first audio chunk: %.3fs, audio: %.2fs, RTF: %.2fx, %dHz)",
                        (text[:40] + "...") if isinstance(text, str) and len(text) > 40 else text,
                        synth_dur,
                        first_chunk_latency,
                        audio_dur,
                        rtf,
                        sample_rate,
                    )
                # Decrement before signalling completion so listeners that
                # check is_busy inside on_synthesis_completed see the final state.
                self._change_pending(-1)
                self._dispatch_synthesis_completed()

    def _dispatch_synthesis_started(self) -> None:
        for listener in self._snapshot_listeners():
            try:
                listener.on_synthesis_started()
            except Exception:
                logger.exception("Error in TTS listener on_synthesis_started.")

    def _dispatch_audio_chunk(self, audio: AudioBuffer, rate: int, text: str = "") -> None:
        for listener in self._snapshot_listeners():
            try:
                try:
                    listener.on_audio_chunk(audio, rate, text=text)
                except TypeError:
                    listener.on_audio_chunk(audio, rate)
            except Exception:
                logger.exception("Error in TTS listener on_audio_chunk.")

    def _dispatch_synthesis_completed(self) -> None:
        for listener in self._snapshot_listeners():
            try:
                listener.on_synthesis_completed()
            except Exception:
                logger.exception("Error in TTS listener on_synthesis_completed.")

    @abstractmethod
    def _load_engine(self) -> None: ...

    @abstractmethod
    def _unload_engine(self) -> None: ...

    @abstractmethod
    def _stream_audio(self, text: str) -> tuple[Iterator[AudioBuffer], int]: ...
