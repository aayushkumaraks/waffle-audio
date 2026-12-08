from __future__ import annotations

import logging
import queue
import threading
from abc import ABC, abstractmethod
from typing import Callable

import numpy as np
import sounddevice as sd

from constants import AUDIO_OUTPUT_DEVICE, is_benchmark_enabled
from services.tts.src.tts_types import (
    AudioBuffer,
    TTSListener,
)

logger = logging.getLogger(__name__)

_STOP = object()


class AudioPlaybackListener(ABC):
    """Receives events synchronized with physical audio playback."""

    @abstractmethod
    def on_playback_started(self) -> None:
        ...

    @abstractmethod
    def on_playback_text_updated(self, text: str) -> None:
        ...

    @abstractmethod
    def on_playback_completed(self) -> None:
        ...


class AudioPlayer(TTSListener):
    """Plays TTS audio and reports playback events per *response turn*.

    ``on_playback_completed`` fires once, when every queued chunk has played,
    TTS is no longer synthesizing, and the optional upstream source (the TTS
    service's pending queue) is idle.  Gaps between streamed clauses therefore
    do not end the turn.
    """

    # Frames written per stream.write call; bounds interrupt latency
    # (2048 frames is ~85 ms at 24 kHz) without cross-thread stream aborts.
    _WRITE_SLICE = 2048

    def __init__(self, max_queue_size: int = 512) -> None:
        self._playback_queue: queue.Queue[tuple | object] = queue.Queue(maxsize=max_queue_size)

        self._worker_thread: threading.Thread | None = None

        self._shutdown = threading.Event()
        self._playing = threading.Event()
        self._synthesizing = threading.Event()
        self._playback_listeners: list[AudioPlaybackListener] = []
        self._monitor_callbacks: list[Callable[[AudioBuffer, int], None]] = []
        self._upstream_busy: Callable[[], bool] | None = None

        self._state_lock = threading.Lock()
        self._generation = 0
        self._turn_active = False
        self._accumulated_text = ""

    def add_playback_listener(self, listener: AudioPlaybackListener) -> None:
        with self._state_lock:
            if listener not in self._playback_listeners:
                self._playback_listeners.append(listener)

    def remove_playback_listener(self, listener: AudioPlaybackListener) -> None:
        with self._state_lock:
            if listener in self._playback_listeners:
                self._playback_listeners.remove(listener)

    def add_playback_monitor(self, callback: Callable[[AudioBuffer, int], None]) -> None:
        """Register a callback that receives reference audio for echo cancellation."""
        with self._state_lock:
            if callback not in self._monitor_callbacks:
                self._monitor_callbacks.append(callback)

    def remove_playback_monitor(self, callback: Callable[[AudioBuffer, int], None]) -> None:
        with self._state_lock:
            if callback in self._monitor_callbacks:
                self._monitor_callbacks.remove(callback)

    def set_upstream_busy(self, predicate: Callable[[], bool] | None) -> None:
        """Register a predicate reporting queued-but-not-yet-synthesized speech."""
        self._upstream_busy = predicate

    def _is_upstream_busy(self) -> bool:
        if self._upstream_busy is None:
            return False
        try:
            return bool(self._upstream_busy())
        except Exception:
            logger.exception("Upstream busy predicate failed.")
            return False

    def interrupt(self) -> None:
        """Stop playback immediately and discard all queued audio.

        Uses a monotonic generation counter so interrupting never drops chunks
        belonging to a subsequent turn.
        """
        with self._state_lock:
            self._generation += 1
            self._turn_active = False
            self._accumulated_text = ""
            while True:
                try:
                    item = self._playback_queue.get_nowait()
                except queue.Empty:
                    break
                if item is _STOP:
                    try:
                        self._playback_queue.put_nowait(_STOP)
                    except queue.Full:
                        pass
                    break
            self._synthesizing.clear()

    @property
    def is_playing(self) -> bool:
        """True while audio is playing or more speech for this turn is pending.

        Stays true across the gaps between streamed clauses so the speaker
        output of one clause is not picked up as user speech.
        """
        return (
            self._playing.is_set()
            or self._synthesizing.is_set()
            or not self._playback_queue.empty()
            or self._is_upstream_busy()
        )

    def start(self) -> None:
        with self._state_lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._shutdown.clear()
            self._worker_thread = threading.Thread(
                target=self._playback_worker,
                name="audio-player-worker",
                daemon=True,
            )
            self._worker_thread.start()

    def stop(self) -> None:
        self._shutdown.set()
        self.interrupt()

        try:
            self._playback_queue.put_nowait(_STOP)
        except queue.Full:
            pass

        worker = self._worker_thread
        if worker is not None:
            worker.join(timeout=5)

        self._worker_thread = None

    def on_synthesis_started(self) -> None:
        self._synthesizing.set()

    def on_audio_chunk(
        self,
        audio: AudioBuffer,
        sample_rate: int,
        text: str = "",
        emotion: str = "",
    ) -> None:
        with self._state_lock:
            enqueue_gen = self._generation
        item = (audio, sample_rate, text, emotion) if emotion else (audio, sample_rate, text)
        while not self._shutdown.is_set():
            with self._state_lock:
                if self._generation != enqueue_gen:
                    return
            try:
                self._playback_queue.put(item, timeout=0.05)
                # If an interrupt happened while put() was waiting, discard the stale chunk.
                with self._state_lock:
                    if self._generation != enqueue_gen:
                        while True:
                            try:
                                popped = self._playback_queue.get_nowait()
                            except queue.Empty:
                                break
                            if popped is _STOP:
                                try:
                                    self._playback_queue.put_nowait(_STOP)
                                except queue.Full:
                                    pass
                                break
                return
            except queue.Full:
                continue

    def on_synthesis_completed(self) -> None:
        self._synthesizing.clear()
        # The last chunk may already have finished playing; close the turn now.
        self._maybe_complete_turn()

    def _maybe_complete_turn(self) -> None:
        with self._state_lock:
            if not self._turn_active:
                return
            if (
                self._playing.is_set()
                or self._synthesizing.is_set()
                or not self._playback_queue.empty()
                or self._is_upstream_busy()
            ):
                return
            self._turn_active = False
            finished_text = self._accumulated_text
            self._accumulated_text = ""
        if is_benchmark_enabled():
            logger.info("[AUDIO BENCHMARK] Audio playback completed for turn (spoken='%.40s...')", finished_text)
        self._dispatch_playback_completed()


    def _playback_worker(self) -> None:
        stream: sd.OutputStream | None = None
        stream_rate: int | None = None
        try:
            while not self._shutdown.is_set():
                try:
                    item = self._playback_queue.get(timeout=0.1)
                except queue.Empty:
                    continue

                if item is _STOP:
                    break

                if len(item) == 4:
                    audio, sample_rate, text, emotion = item
                elif len(item) == 3:
                    audio, sample_rate, text = item
                    emotion = ""
                else:
                    audio, sample_rate = item[0], item[1]
                    text = ""
                    emotion = ""

                with self._state_lock:
                    if self._shutdown.is_set():
                        continue
                    chunk_gen = self._generation
                    self._turn_active = True
                    self._playing.set()
                    text = text.strip()
                    if text:
                        self._accumulated_text = (
                            self._accumulated_text + " " + text
                        ).strip()
                    accumulated = self._accumulated_text

                try:
                    if stream is None or stream_rate != sample_rate:
                        if stream is not None:
                            stream.close()
                            stream = None
                        stream = sd.OutputStream(
                            samplerate=sample_rate,
                            channels=2,
                            dtype="float32",
                            blocksize=512,
                            device=AUDIO_OUTPUT_DEVICE,
                        )
                        stream.start()
                        stream_rate = sample_rate

                    self._dispatch_playback_started()
                    if text:
                        self._dispatch_playback_text_updated(accumulated, emotion=emotion, segment_text=text)

                    mono = np.asarray(audio, dtype=np.float32).ravel()
                    stereo = np.column_stack((mono, mono)).astype(np.float32, copy=False)
                    for start in range(0, len(stereo), self._WRITE_SLICE):
                        if self._shutdown.is_set() or self._generation != chunk_gen:
                            break  # interrupted mid-chunk
                        end = start + self._WRITE_SLICE
                        self._dispatch_playback_monitor(mono[start:end], sample_rate)
                        stream.write(stereo[start:end])

                except Exception:
                    logger.exception("Audio playback failed.")
                    # Recreate the device stream on the next chunk.
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
                    stream = None
                    stream_rate = None
                finally:
                    self._playing.clear()
                    self._maybe_complete_turn()
        finally:
            if stream is not None:
                stream.close()

    def _dispatch_playback_monitor(self, audio: AudioBuffer, sample_rate: int) -> None:
        for cb in tuple(self._monitor_callbacks):
            try:
                cb(audio, sample_rate)
            except Exception:
                logger.exception("Error in playback monitor callback.")


    def _dispatch_playback_started(self) -> None:
        for listener in tuple(self._playback_listeners):
            try:
                listener.on_playback_started()
            except Exception:
                logger.exception("Error in playback started listener.")

    def _dispatch_playback_text_updated(
        self, text: str, emotion: str = "", segment_text: str = ""
    ) -> None:
        for listener in tuple(self._playback_listeners):
            try:
                try:
                    listener.on_playback_text_updated(text, emotion=emotion, segment_text=segment_text)
                except TypeError:
                    listener.on_playback_text_updated(text)
            except Exception:
                logger.exception("Error in playback text listener.")

    def _dispatch_playback_completed(self) -> None:
        for listener in tuple(self._playback_listeners):
            try:
                listener.on_playback_completed()
            except Exception:
                logger.exception("Error in playback completed listener.")
