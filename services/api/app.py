from __future__ import annotations

import asyncio
import io
import logging
import math
import queue
import threading
import wave
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field, field_validator

from constants import (
    API_CORS_ALLOW_ORIGINS,
    API_HOST,
    API_PORT,
)
from models import Message
from services.audio.src import AudioPlayer
from services.audio_processing.src import VADService
from services.conversation.src import ConversationManager
from services.llm.src import LLMListener, LLMProvider, LLMProviderConfig, LLMService
from services.api.webrtc_handler import close_all as _webrtc_close_all
from services.api.webrtc_handler import create_answer as _webrtc_create_answer
from services.stt.src import AudioQueueFull, STTConfig, STTListener, STTService
from services.tts.src import SpeechQueueFull, TTSConfig, TTSService

logger = logging.getLogger(__name__)


def _parse_cors_origins(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _audio_to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()

class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=16_000)


class LLMGenerateRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=64)
    timeout_seconds: float = Field(default=90.0, ge=1.0, le=300.0)


class LLMGenerateResponse(BaseModel):
    text: str


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4_000)


class STTPushRequest(BaseModel):
    sample_rate: int = Field(ge=8000, le=192000)
    samples: list[float] = Field(min_length=1, max_length=480_000)

    @field_validator("samples")
    @classmethod
    def _validate_finite_samples(cls, values: list[float]) -> list[float]:
        for v in values:
            if not math.isfinite(v):
                raise ValueError("Audio samples must be finite numbers.")
        return values


class ConversationRequest(BaseModel):
    text: str = Field(min_length=1, max_length=8_000)


class TranscriptEvent(BaseModel):
    kind: Literal["started", "updated", "completed"]
    text: str
    created_at: str


class AppStatus(BaseModel):
    running: bool
    api_host: str
    api_port: int
    audio_playing: bool


class _OneShotGenerationListener(LLMListener):
    def __init__(self) -> None:
        self._done = threading.Event()
        self.result: str = ""

    def on_generation_started(self) -> None:
        pass

    def on_generation_updated(self, text: str) -> None:
        self.result = text

    def on_generation_completed(self, text: str) -> None:
        self.result = text
        self._done.set()

    def wait(self, timeout_seconds: float) -> bool:
        return self._done.wait(timeout_seconds)


class _TranscriptCollector(STTListener):
    def __init__(self, maxlen: int = 200) -> None:
        self._events: deque[TranscriptEvent] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def on_transcript_started(self, text: str) -> None:
        self._add_event("started", text)

    def on_transcript_updated(self, text: str) -> None:
        self._add_event("updated", text)

    def on_transcript_completed(self, text: str) -> None:
        self._add_event("completed", text)

    def snapshot(self) -> list[TranscriptEvent]:
        with self._lock:
            return list(self._events)

    def clear(self) -> None:
        with self._lock:
            self._events.clear()

    def _add_event(self, kind: Literal["started", "updated", "completed"], text: str) -> None:
        event = TranscriptEvent(
            kind=kind,
            text=text,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        with self._lock:
            self._events.append(event)


@dataclass(slots=True)
class ServiceRuntime:
    stt: STTService
    llm: LLMService
    tts: TTSService
    player: AudioPlayer
    conversation: ConversationManager
    transcript_collector: _TranscriptCollector
    vad: VADService
    running: bool = False
    _lifecycle_lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    @classmethod
    def create(cls) -> "ServiceRuntime":
        from services.logging_config import setup_app_logging
        setup_app_logging()

        stt = STTService(STTConfig())
        vad = VADService()

        provider = LLMProvider(LLMProviderConfig())
        llm = LLMService(provider)

        tts = TTSService(TTSConfig())
        provider.set_tts(tts)

        player = AudioPlayer()
        player.set_upstream_busy(lambda: getattr(tts, "is_busy", False))
        tts.add_listener(player)

        conversation = ConversationManager(stt=stt, llm=llm, tts=tts)

        transcript_collector = _TranscriptCollector()
        stt.add_listener(transcript_collector)

        return cls(
            stt=stt,
            llm=llm,
            tts=tts,
            player=player,
            conversation=conversation,
            transcript_collector=transcript_collector,
            vad=vad,
        )

    def start(self) -> None:
        with self._lifecycle_lock:
            if self.running:
                return

            ordered = [
                ("player", self.player),
                ("vad", self.vad),
                ("tts", self.tts),
                ("llm", self.llm),
                ("conversation", self.conversation),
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
                        logger.exception("Error rolling back service '%s' during start.", name)
                raise

            self.running = True
            logger.info("All services started.")

    def stop(self) -> None:
        with self._lifecycle_lock:
            if not self.running:
                return
            self.running = False

            for name, svc in (
                ("stt", self.stt),
                ("vad", self.vad),
                ("conversation", self.conversation),
                ("llm", self.llm),
                ("tts", self.tts),
                ("player", self.player),
            ):
                try:
                    svc.stop()  # type: ignore[attr-defined]
                except Exception:
                    logger.exception("Error stopping service '%s'.", name)

            logger.info("All services stopped.")


runtime = ServiceRuntime.create()
_llm_request_lock: asyncio.Lock | None = None


def _get_llm_request_lock() -> asyncio.Lock:
    global _llm_request_lock
    if _llm_request_lock is None:
        _llm_request_lock = asyncio.Lock()
    return _llm_request_lock


@asynccontextmanager
async def lifespan(_: FastAPI):
    import os

    if not os.getenv("TESTING"):
        runtime.start()

    try:
        yield
    finally:
        await _webrtc_close_all()
        if not os.getenv("TESTING"):
            runtime.stop()



app = FastAPI(
    title="VoiceChat Services API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_cors_origins(API_CORS_ALLOW_ORIGINS),
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.get("/health", response_model=AppStatus)
def health() -> AppStatus:
    return AppStatus(
        running=runtime.running,
        api_host=API_HOST,
        api_port=API_PORT,
        audio_playing=runtime.player.is_playing,
    )


@app.post("/llm/generate", response_model=LLMGenerateResponse)
async def generate_llm(request: LLMGenerateRequest) -> LLMGenerateResponse:
    listener = _OneShotGenerationListener()

    async with _get_llm_request_lock():
        if runtime.conversation.is_generating:
            raise HTTPException(status_code=409, detail="LLM is currently busy with an active conversation turn.")
        runtime.llm.add_listener(listener)
        try:
            try:
                runtime.llm.generate(
                    [Message(role=message.role, content=message.content) for message in request.messages]
                )
            except queue.Full as exc:
                raise HTTPException(status_code=429, detail="LLM queue is full.") from exc

            completed = await asyncio.to_thread(listener.wait, request.timeout_seconds)
        finally:
            runtime.llm.remove_listener(listener)

    if not completed:
        raise HTTPException(status_code=504, detail="Timed out waiting for LLM response.")

    return LLMGenerateResponse(text=listener.result)


@app.post("/tts/speak")
def speak_tts(request: TTSRequest) -> dict[str, str]:
    try:
        runtime.tts.speak(request.text)
    except SpeechQueueFull as exc:
        raise HTTPException(status_code=429, detail="TTS queue is full.") from exc

    return {"status": "queued"}


@app.post("/tts/synthesize")
async def synthesize_tts(request: TTSRequest) -> Response:
    """Synthesize text and return a WAV audio file for browser playback."""
    loop = asyncio.get_running_loop()

    def _synth() -> bytes:
        from services.tts.src.tts_service import ServiceNotStarted
        try:
            audio, sample_rate = runtime.tts.synthesize_direct(request.text)
        except ServiceNotStarted as exc:
            raise HTTPException(status_code=503, detail="TTS engine not ready.") from exc
        return _audio_to_wav_bytes(audio, sample_rate)

    try:
        wav_bytes = await asyncio.wait_for(loop.run_in_executor(None, _synth), timeout=60.0)
    except asyncio.TimeoutError as exc:
        raise HTTPException(status_code=504, detail="Timed out waiting for TTS synthesis.") from exc
    return Response(content=wav_bytes, media_type="audio/wav")


@app.post("/stt/push")
def push_stt_audio(request: STTPushRequest) -> dict[str, str]:
    audio = np.asarray(request.samples, dtype=np.float32)

    try:
        runtime.stt.push(audio, request.sample_rate)
    except AudioQueueFull as exc:
        raise HTTPException(status_code=429, detail="STT queue is full.") from exc

    return {"status": "queued"}


@app.get("/stt/transcripts", response_model=list[TranscriptEvent])
def list_stt_transcripts() -> list[TranscriptEvent]:
    return runtime.transcript_collector.snapshot()


@app.delete("/stt/transcripts")
def clear_stt_transcripts() -> dict[str, str]:
    runtime.transcript_collector.clear()
    return {"status": "cleared"}


@app.post("/conversation/respond")
def submit_conversation_text(request: ConversationRequest) -> dict[str, str]:
    runtime.conversation.submit_user_text(request.text)
    return {"status": "queued"}


@app.get("/conversation/history")
def conversation_history() -> list[ChatMessage]:
    return [ChatMessage(role=message.role, content=message.content) for message in runtime.conversation.history]


@app.delete("/conversation/history")
def clear_conversation_history() -> dict[str, str]:
    runtime.conversation.reset()
    return {"status": "cleared"}


class WebRTCOfferRequest(BaseModel):
    sdp: str = Field(min_length=1, max_length=64_000)
    type: Literal["offer"]


@app.post("/webrtc/offer")
async def webrtc_offer(offer: WebRTCOfferRequest) -> dict[str, str]:
    """Exchange SDP: accept a browser offer and return the server answer."""
    try:
        return await _webrtc_create_answer(
            offer.sdp,
            offer.type,
            runtime.tts,
            runtime.stt,
            runtime.vad,
            conversation=runtime.conversation,
            player=runtime.player,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/conversation/barge-in")
def trigger_barge_in() -> dict[str, str]:
    """Instantly interrupt assistant speech and ongoing LLM generation."""
    runtime.player.interrupt()
    runtime.conversation.barge_in()
    runtime.player.interrupt()
    return {"status": "interrupted"}


@app.get("/audio/status")
def audio_status() -> dict[str, bool]:
    return {"is_playing": runtime.player.is_playing}


def main() -> None:
    import uvicorn

    uvicorn.run(
        "services.api.app:app",
        host=API_HOST,
        port=API_PORT,
    )


if __name__ == "__main__":
    main()
