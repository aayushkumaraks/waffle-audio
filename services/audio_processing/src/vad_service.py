from __future__ import annotations

import logging
import threading
from collections import deque
from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)

AudioBuffer = npt.NDArray[np.float32]


class VADBackend(Protocol):
    """Stateful streaming VAD backend."""

    def process(self, audio: AudioBuffer) -> dict[str, float] | None:
        """Process exactly one backend-sized audio frame."""
        ...

    def reset(self) -> None:
        """Reset streaming state."""
        ...


class VADListener(Protocol):
    """Callback listener for VAD voice state transitions."""

    def on_speech_started(self) -> None:
        """Called immediately when speech activity is detected."""
        ...

    def on_speech_ended(self) -> None:
        """Called when trailing silence window finalizes speech."""
        ...


@dataclass(slots=True)
class VADConfig:
    """Configuration for streaming voice activity detection."""

    enabled: bool = True
    sample_rate: int = 16_000
    threshold: float = 0.5
    min_silence_duration_ms: int = 200
    speech_pad_ms: int = 100
    pre_speech_padding_ms: int = 200
    frame_samples: int = 512



class SileroVADBackend:
    """Silero VAD implementation using the bundled ONNX model.

    Silero's ONNX model runs on CPU here deliberately. VAD is a small,
    latency-sensitive preprocessing step and should not compete with the
    application's STT/LLM/TTS workloads for GPU resources.
    """

    def __init__(self, config: VADConfig) -> None:
        from silero_vad import VADIterator, load_silero_vad

        self._iterator_cls = VADIterator
        self._config = config
        self._model = load_silero_vad(onnx=True)
        self._iterator = self._new_iterator()

    def _new_iterator(self):
        return self._iterator_cls(
            self._model,
            threshold=self._config.threshold,
            sampling_rate=self._config.sample_rate,
            min_silence_duration_ms=self._config.min_silence_duration_ms,
            speech_pad_ms=self._config.speech_pad_ms,
        )

    def process(self, audio: AudioBuffer) -> dict[str, float] | None:
        result = self._iterator(audio, return_seconds=False)
        if result is None:
            return None

        return {
            key: float(value)
            for key, value in result.items()
            if key in {"start", "end"}
        }

    def reset(self) -> None:
        self._iterator.reset_states()


class VADService:
    """Provider-independent streaming VAD gate.

    The service deliberately does not know anything about STT or
    ConversationManager. It accepts 16 kHz mono PCM and returns only audio
    belonging to speech regions.

    Non-speech audio is held in a short pre-roll buffer so the beginning of an
    utterance is not clipped while the VAD is deciding that speech started.
    While speech is active, audio is passed through unchanged, including the
    trailing silence required by streaming STT to finalize an utterance.
    """

    def __init__(
        self,
        config: VADConfig | None = None,
        *,
        backend: VADBackend | None = None,
    ) -> None:
        self._config = config or VADConfig()
        self._backend = backend

        self._input_buffer = np.empty(0, dtype=np.float32)
        self._pre_roll: deque[AudioBuffer] = deque(
            maxlen=self._pre_roll_capacity()
        )
        self._in_speech = False
        self._started = False
        self._listeners: list[VADListener | Callable[[bool], None]] = []
        self._lock = threading.RLock()

    def add_listener(self, listener: VADListener | Callable[[bool], None]) -> None:
        """Register a listener for speech activity start/end events."""
        with self._lock:
            if listener not in self._listeners:
                self._listeners.append(listener)

    def remove_listener(self, listener: VADListener | Callable[[bool], None]) -> None:
        """Unregister a speech activity listener."""
        with self._lock:
            if listener in self._listeners:
                self._listeners.remove(listener)

    def _snapshot_listeners(self) -> tuple[VADListener | Callable[[bool], None], ...]:
        with self._lock:
            return tuple(self._listeners)

    def _dispatch_speech_started(self) -> None:
        for listener in self._snapshot_listeners():
            try:
                if hasattr(listener, "on_speech_started"):
                    listener.on_speech_started()
                elif callable(listener):
                    listener(True)
            except Exception:
                logger.exception("Error in VAD listener on_speech_started.")

    def _dispatch_speech_ended(self) -> None:
        for listener in self._snapshot_listeners():
            try:
                if hasattr(listener, "on_speech_ended"):
                    listener.on_speech_ended()
                elif callable(listener):
                    listener(False)
            except Exception:
                logger.exception("Error in VAD listener on_speech_ended.")

    @property
    def is_speech(self) -> bool:
        with self._lock:
            return self._in_speech

    def start(self) -> None:
        with self._lock:
            if self._started:
                return

            if self._backend is None and self._config.enabled:
                self._backend = SileroVADBackend(self._config)

            self._reset_stream_state()
            self._started = True

    def stop(self) -> None:
        with self._lock:
            if not self._started:
                return

            self._reset_stream_state()
            self._started = False

    def reset(self) -> None:
        """Reset VAD state without unloading the model."""
        with self._lock:
            self._require_started()
            self._reset_stream_state()

    def process(
        self,
        audio: AudioBuffer,
        sample_rate: int,
    ) -> AudioBuffer:
        """Return only audio accepted by the VAD."""
        events_to_dispatch: list[bool] = []
        with self._lock:
            self._require_started()

            audio = np.asarray(audio, dtype=np.float32).reshape(-1)

            if sample_rate != self._config.sample_rate:
                raise ValueError(
                    f"VAD expects {self._config.sample_rate} Hz audio, "
                    f"received {sample_rate} Hz."
                )

            if not self._config.enabled:
                return audio.copy()

            if audio.size == 0:
                return np.empty(0, dtype=np.float32)

            self._input_buffer = np.concatenate((self._input_buffer, audio))

            output: list[AudioBuffer] = []
            frame_size = self._config.frame_samples

            while self._input_buffer.size >= frame_size:
                frame = self._input_buffer[:frame_size]
                self._input_buffer = self._input_buffer[frame_size:]

                event = self._backend.process(frame)  # type: ignore[union-attr]

                if self._in_speech:
                    output.append(frame.copy())

                    if event is not None and "end" in event:
                        self._in_speech = False
                        self._pre_roll.clear()
                        events_to_dispatch.append(False)
                    continue

                self._pre_roll.append(frame.copy())

                if event is not None and "start" in event:
                    output.extend(self._pre_roll)
                    self._pre_roll.clear()
                    self._in_speech = True
                    events_to_dispatch.append(True)

            result = (
                np.concatenate(output).astype(np.float32, copy=False)
                if output
                else np.empty(0, dtype=np.float32)
            )

        for started in events_to_dispatch:
            if started:
                self._dispatch_speech_started()
            else:
                self._dispatch_speech_ended()

        return result

    def _pre_roll_capacity(self) -> int:
        return max(
            1,
            int(
                np.ceil(
                    self._config.pre_speech_padding_ms
                    / (self._config.frame_samples / self._config.sample_rate * 1000)
                )
            ),
        )

    def _reset_stream_state(self) -> None:
        was_in_speech = self._in_speech
        self._input_buffer = np.empty(0, dtype=np.float32)
        self._pre_roll.clear()
        self._in_speech = False

        if self._backend is not None:
            self._backend.reset()

        if was_in_speech:
            self._dispatch_speech_ended()

    def _require_started(self) -> None:
        if not self._started:
            raise RuntimeError("VADService has not been started.")
