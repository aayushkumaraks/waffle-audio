from __future__ import annotations

import numpy as np
import numpy.typing as npt

import logging
import queue
import threading
from dataclasses import dataclass
from typing import Optional, TypeAlias
from abc import ABC, abstractmethod

from moonshine_voice import Stream, TranscriptEventListener, Transcriber
from moonshine_voice.download import get_model_for_language

logger = logging.getLogger(__name__)

_STOP = object()
AudioBuffer: TypeAlias = npt.NDArray[np.float32]
AudioChunk: TypeAlias = tuple[AudioBuffer, int]
QueueItem: TypeAlias = AudioChunk | object


class STTListener(ABC):
    @abstractmethod
    def on_transcript_started(self, text: str) -> None:
        pass

    @abstractmethod
    def on_transcript_updated(self, text: str) -> None:
        pass

    @abstractmethod
    def on_transcript_completed(self, text: str) -> None:
        pass

class _MoonshineListenerAdapter(TranscriptEventListener):
    def __init__(self, listener: STTListener) -> None:
        self._listener = listener

    def on_line_started(self, event) -> None:
        self._listener.on_transcript_started(event.line.text)

    def on_line_text_changed(self, event) -> None:
        self._listener.on_transcript_updated(event.line.text)

    def on_line_completed(self, event) -> None:
        self._listener.on_transcript_completed(event.line.text)


@dataclass(slots=True)
class STTConfig:
    language: str = "en"
    update_interval: float = 0.5
    queue_size: int = 200


class STTServiceError(Exception):
    """Base exception for the STT service."""


class ServiceAlreadyStarted(STTServiceError):
    pass


class ServiceNotStarted(STTServiceError):
    pass


class AudioQueueFull(STTServiceError):
    pass


class STTService:
    """Production-ready wrapper around Moonshine streaming transcription."""

    def __init__(self, config: Optional[STTConfig] = None) -> None:
        self._config = config or STTConfig()

        self._transcriber: Optional[Transcriber] = None
        self._stream: Optional[Stream] = None
        
        self._lock = threading.RLock()
        self._listener_adapters: dict[
            STTListener,
            _MoonshineListenerAdapter,
        ] = {}
        self._listeners: set[STTListener] = set()

        self._audio_queue: queue.Queue[QueueItem] = queue.Queue(
            maxsize=self._config.queue_size
        )

        self._worker_thread: Optional[threading.Thread] = None
        self._shutdown = threading.Event()

    def start(self) -> None:
        with self._lock:
            if self._stream is not None:
                raise ServiceAlreadyStarted("STTService is already running.")

            logger.info("Loading Moonshine model...")

            model_path, model_arch = get_model_for_language(
                self._config.language
            )

            transcriber = Transcriber(
                model_path=model_path,
                model_arch=model_arch,
                update_interval=self._config.update_interval,
            )
            stream = transcriber.create_stream(
                update_interval=self._config.update_interval
            )
            try:
                stream.start()
                self._listener_adapters.clear()
                for listener in self._listeners:
                    adapter = _MoonshineListenerAdapter(listener)
                    self._listener_adapters[listener] = adapter
                    stream.add_listener(adapter)
            except Exception:
                try:
                    stream.stop()
                except Exception:
                    pass
                try:
                    stream.close()
                except Exception:
                    pass
                self._listener_adapters.clear()
                raise

            self._transcriber = transcriber
            self._stream = stream
            self._shutdown.clear()

            self._worker_thread = threading.Thread(
                target=self._process_audio_queue,
                name="stt-worker",
                daemon=True,
            )
            self._worker_thread.start()

            logger.info("STTService started.")

    def stop(self) -> None:
        with self._lock:
            if self._stream is None:
                return
            worker = self._worker_thread
            self._shutdown.set()

        logger.info("Stopping STTService...")

        # Drain queued audio before sending _STOP so the sentinel is never dropped
        while True:
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break

        try:
            self._audio_queue.put_nowait(_STOP)
        except queue.Full:
            pass

        if worker is not None:
            worker.join(timeout=5)
            if worker.is_alive():
                logger.error("Worker thread failed to stop within timeout.")

        with self._lock:
            stream = self._stream
            self._stream = None
            self._transcriber = None
            self._worker_thread = None
            self._listener_adapters.clear()
            if stream is not None:
                try:
                    stream.stop()
                finally:
                    stream.close()

        while True:
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break

        logger.info("STTService stopped.")

    def add_listener(self, listener: STTListener) -> None:
        with self._lock:
            if listener in self._listeners:
                return

            self._listeners.add(listener)

            if self._stream is None:
                return

            adapter = _MoonshineListenerAdapter(listener)
            self._listener_adapters[listener] = adapter

            self._stream.add_listener(adapter)

    def remove_listener(self, listener: STTListener) -> None:
        with self._lock:
            self._listeners.discard(listener)

            adapter = self._listener_adapters.pop(listener, None)

            if adapter is None:
                return

            if self._stream is not None:
                self._stream.remove_listener(adapter)

    def push(self, audio_data: AudioBuffer, sample_rate: int) -> None:
        """
        Queue normalized float32 audio samples for transcription.
        """

        self._require_started()

        try:
            self._audio_queue.put_nowait((audio_data, sample_rate))
        except queue.Full:
            logger.warning("Audio queue full. Dropping audio chunk.")
            raise AudioQueueFull("Audio queue is full.")

    def _flush_same_rate_batch(self, chunks: list[AudioBuffer], sample_rate: int) -> None:
        if not chunks:
            return
        audio_data = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
        with self._lock:
            stream = self._stream
            if stream is None or self._shutdown.is_set():
                return
            try:
                stream.add_audio(audio_data, sample_rate)
            except Exception:
                logger.exception("Error while processing audio batch.")

    def _process_audio_queue(self) -> None:
        while not self._shutdown.is_set():
            try:
                item = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if item is _STOP:
                break

            batch: list[AudioChunk] = [item]  # type: ignore[list-item]
            stop_requested = False

            while not self._shutdown.is_set():
                try:
                    queued = self._audio_queue.get_nowait()
                except queue.Empty:
                    break

                if queued is _STOP:
                    stop_requested = True
                    break

                batch.append(queued)  # type: ignore[arg-type]

            # Flush contiguous chunks sharing the same sample rate
            current_rate = batch[0][1]
            same_rate_chunks: list[AudioBuffer] = []
            for audio, rate in batch:
                if rate != current_rate:
                    self._flush_same_rate_batch(same_rate_chunks, current_rate)
                    same_rate_chunks = [audio]
                    current_rate = rate
                else:
                    same_rate_chunks.append(audio)
            self._flush_same_rate_batch(same_rate_chunks, current_rate)

            if stop_requested:
                break

    def _require_started(self) -> None:
        if self._stream is None:
            raise ServiceNotStarted("STTService has not been started.")

    def __enter__(self) -> STTService:
        self.start()
        return self

    def __exit__(
        self,
        exc_type,
        exc_val,
        exc_tb,
    ) -> None:
        self.stop()