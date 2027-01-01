from abc import ABC, abstractmethod
from typing import Sequence
import queue
import threading
import logging

logger = logging.getLogger(__name__)

from models import Message

from .llm_provider import LLMCallbacks, LLMProvider

_STOP = object()


class LLMListener(ABC):
    """Receives generation events from the LLM service."""

    @abstractmethod
    def on_generation_started(self) -> None:
        ...

    @abstractmethod
    def on_generation_updated(self, text: str) -> None:
        ...

    @abstractmethod
    def on_generation_completed(self, text: str) -> None:
        ...

    def on_tool_started(
        self,
        tool_name: str,
        arguments: dict,
        phrase: str | None = None,
        filler_category: str = "",
        filler_emotion: str = "",
    ) -> None:
        pass

    def on_tool_completed(
        self,
        tool_name: str,
        result: str,
        duration: float = 0.0,
        fallback: bool = False,
        server: str = "mcp",
    ) -> None:
        pass

    def record_followup_llm(self, first_token_dur: float, full_dur: float) -> None:
        """Called to record follow-up LLM stream timings after tool execution."""
        pass

    def on_generation_error(self, error: str) -> None:
        """Called when LLM generation fails or times out."""
        pass




class LLMServiceError(Exception):
    """Base exception for all LLM service errors."""


class ServiceAlreadyStarted(LLMServiceError):
    """Raised when attempting to start an already running service."""


class ServiceNotStarted(LLMServiceError):
    """Raised when attempting to use or stop a service that has not been started."""


class LLMService(LLMCallbacks):
    """Provider-agnostic streaming LLM service."""

    def __init__(
        self,
        provider: LLMProvider,
    ) -> None:
        self._provider = provider

        self._listeners: list[LLMListener] = []
        self._listeners_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._epoch: int = 0

        self._generation_queue: queue.Queue[object] = queue.Queue(
            maxsize=1,
        )

        self._worker_thread: threading.Thread | None = None

        self._shutdown = threading.Event()

        self._started = False

    def start(self) -> None:
        """Start the LLM service."""

        if self._started:
            raise ServiceAlreadyStarted("LLMService is already started.")

        self._provider.start()
        self._shutdown.clear()

        self._worker_thread = threading.Thread(
            target=self._process_generation_queue,
            name="llm-worker",
            daemon=True,
        )

        self._worker_thread.start()

        self._started = True

    def stop(self) -> None:
        """Stop the LLM service cleanly."""

        if not self._started:
            raise ServiceNotStarted("LLMService is not started.")

        self._shutdown.set()
        self.abort()

        try:
            self._generation_queue.put_nowait(_STOP)
        except queue.Full:
            pass

        if self._worker_thread is not None:
            self._worker_thread.join(timeout=5)

        self._worker_thread = None

        self._provider.stop()

        self._started = False

    def abort(self) -> None:
        """Instantly abort any active generation and drain pending queue items."""
        with self._state_lock:
            self._epoch += 1

        if hasattr(self._provider, "abort"):
            self._provider.abort()

        while True:
            try:
                item = self._generation_queue.get_nowait()
                if item is _STOP:
                    try:
                        self._generation_queue.put_nowait(_STOP)
                    except queue.Full:
                        pass
                    break
            except queue.Empty:
                break

    interrupt = abort

    def generate(self, messages: Sequence[Message]) -> None:
        if not self._started:
            raise ServiceNotStarted("LLMService is not started.")

        with self._state_lock:
            epoch = self._epoch

        self._generation_queue.put_nowait((epoch, list(messages)))

    def _snapshot_listeners(self) -> tuple[LLMListener, ...]:
        with self._listeners_lock:
            return tuple(self._listeners)

    def add_listener(self, listener: LLMListener) -> None:
        """Register a listener."""
        with self._listeners_lock:
            if listener not in self._listeners:
                self._listeners.append(listener)

    def remove_listener(self, listener: LLMListener) -> None:
        """Remove a registered listener."""
        with self._listeners_lock:
            if listener in self._listeners:
                self._listeners.remove(listener)

    def on_generation_started(self) -> None:
        """Dispatch generation started."""
        for listener in self._snapshot_listeners():
            listener.on_generation_started()

    def on_generation_updated(self, text: str) -> None:
        """Dispatch generation updates."""
        for listener in self._snapshot_listeners():
            listener.on_generation_updated(text)

    def on_generation_completed(self, text: str) -> None:
        """Dispatch generation completed."""
        for listener in self._snapshot_listeners():
            listener.on_generation_completed(text)

    def on_tool_started(
        self,
        tool_name: str,
        arguments: dict,
        phrase: str | None = None,
        filler_category: str = "",
        filler_emotion: str = "",
    ) -> None:
        """Dispatch tool started."""
        for listener in self._snapshot_listeners():
            try:
                try:
                    listener.on_tool_started(
                        tool_name,
                        arguments,
                        phrase,
                        filler_category=filler_category,
                        filler_emotion=filler_emotion,
                    )
                except TypeError:
                    try:
                        listener.on_tool_started(tool_name, arguments, phrase)
                    except TypeError:
                        listener.on_tool_started(tool_name, arguments)
            except Exception:
                logger.debug("Error in listener on_tool_started", exc_info=True)

    def on_tool_completed(
        self,
        tool_name: str,
        result: str,
        duration: float = 0.0,
        fallback: bool = False,
        server: str = "mcp",
    ) -> None:
        """Dispatch tool completed with benchmark timing and metadata."""
        for listener in self._snapshot_listeners():
            try:
                try:
                    listener.on_tool_completed(
                        tool_name, result, duration=duration, fallback=fallback, server=server
                    )
                except TypeError:
                    try:
                        listener.on_tool_completed(tool_name, result, duration, fallback)
                    except TypeError:
                        listener.on_tool_completed(tool_name, result)
            except Exception:
                logger.debug("Error in listener on_tool_completed", exc_info=True)

    def record_followup_llm(self, first_token_dur: float, full_dur: float) -> None:
        """Forward follow-up LLM stream timings to listeners."""
        for listener in self._snapshot_listeners():
            if hasattr(listener, "record_followup_llm"):
                try:
                    listener.record_followup_llm(first_token_dur, full_dur)
                except Exception:
                    logger.debug("Error in listener record_followup_llm", exc_info=True)

    def on_generation_error(self, error: str) -> None:
        """Notify listeners that LLM generation failed or timed out."""
        for listener in self._snapshot_listeners():
            if hasattr(listener, "on_generation_error"):
                try:
                    listener.on_generation_error(error)
                except Exception:
                    logger.debug("Error in listener on_generation_error", exc_info=True)


    @property
    def phrase_manager(self):
        return getattr(self._provider, "phrase_manager", None)

    def _process_generation_queue(self):
        while not self._shutdown.is_set():
            try:
                item = self._generation_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if item is _STOP:
                break

            if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], int):
                epoch, messages = item
                with self._state_lock:
                    if epoch != self._epoch:
                        continue
            else:
                messages = item

            try:
                self._provider.generate(
                    messages=messages,
                    callbacks=self,
                )
            except Exception as exc:
                logger.exception("LLM generation failed.")
                if not self._shutdown.is_set():
                    self.on_generation_error(str(exc))