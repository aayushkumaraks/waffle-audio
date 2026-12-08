"""WebRTC signaling and media handling for browser voice chat.

Flow: browser mic → audio preprocessing/VAD → STTService
      STTService → ConversationManager → LLMService → TTSService
      TTSService → TTSOutputTrack → RTCPeerConnection → browser speakers
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections import deque
from typing import Any, Optional

import av
import numpy as np
import numpy.typing as npt
from aiortc import (
    MediaStreamTrack,
    RTCConfiguration,
    RTCIceServer,
    RTCPeerConnection,
    RTCSessionDescription,
)
from aiortc.mediastreams import AudioStreamTrack

from services.audio_processing.src import VADService, resample_audio
from services.stt.src.stt_service import AudioQueueFull, STTService
from services.tts.src.tts_service import AudioBuffer, TTSListener

logger = logging.getLogger(__name__)

_WEBRTC_RATE = 48_000
_FRAME_SAMPLES = 960
_STT_RATE = 16_000
_MAX_TTS_BUFFER_SAMPLES = _WEBRTC_RATE * 5  # Cap at 5 seconds of buffered audio
_MAX_PEER_CONNECTIONS = int(os.getenv("VOICECHAT_MAX_WEBRTC_PEERS", "4"))
_ICE_GATHERING_TIMEOUT_SECONDS = 10.0
_DEFAULT_STUN_SERVERS = "stun:stun.l.google.com:19302"

_peer_connections: set[RTCPeerConnection] = set()
_detached_player_refs: dict[int, tuple[Any, Any]] = {}  # id(pc) -> (tts, player)
_barge_in_refs: dict[int, tuple[Any, Any]] = {}  # id(pc) -> (vad, barge_in)


def _ice_servers() -> list[RTCIceServer]:
    """Load ICE servers from JSON or a comma-separated URL list.

    JSON accepts standard RTCIceServer fields (urls, username, credential),
    allowing authenticated TURN relays. Keep credentials in the environment,
    never in source control. URL-list mode remains convenient for STUN-only use.
    """
    configured = os.getenv("VOICECHAT_ICE_SERVERS", _DEFAULT_STUN_SERVERS).strip()
    if not configured:
        return []

    try:
        parsed = json.loads(configured)
    except json.JSONDecodeError:
        urls = [value.strip() for value in configured.split(",") if value.strip()]
        return [RTCIceServer(urls=url) for url in urls]

    if not isinstance(parsed, list):
        raise ValueError("VOICECHAT_ICE_SERVERS JSON must be an array of ICE server objects.")

    servers: list[RTCIceServer] = []
    for item in parsed:
        if not isinstance(item, dict) or "urls" not in item:
            raise ValueError("Each VOICECHAT_ICE_SERVERS entry must be an object with 'urls'.")
        servers.append(
            RTCIceServer(
                urls=item["urls"],
                username=item.get("username"),
                credential=item.get("credential"),
            )
        )
    return servers


async def _wait_for_ice_gathering(
    pc: RTCPeerConnection,
    timeout_seconds: float = _ICE_GATHERING_TIMEOUT_SECONDS,
) -> None:
    """Wait for candidates to be embedded in the local SDP (non-trickle ICE)."""
    if pc.iceGatheringState == "complete":
        return

    completed = asyncio.Event()

    def on_ice_gathering_state_change() -> None:
        if pc.iceGatheringState == "complete":
            completed.set()

    pc.on("icegatheringstatechange", on_ice_gathering_state_change)
    try:
        if pc.iceGatheringState == "complete":
            return
        await asyncio.wait_for(completed.wait(), timeout=timeout_seconds)
    except asyncio.TimeoutError as exc:
        raise TimeoutError(
            f"Server ICE gathering did not complete within {timeout_seconds:.0f} seconds."
        ) from exc
    finally:
        try:
            pc.remove_listener("icegatheringstatechange", on_ice_gathering_state_change)
        except Exception:
            logger.debug("Could not remove ICE gathering listener", exc_info=True)


def _resample(
    audio: npt.NDArray[np.float32],
    src: int,
    dst: int,
) -> npt.NDArray[np.float32]:
    return resample_audio(audio, src, dst)


def _frame_to_float32_mono(frame: av.AudioFrame) -> npt.NDArray[np.float32]:
    """Convert any av.AudioFrame (planar or packed) to a float32 mono numpy array."""
    arr = frame.to_ndarray().astype(np.float32)
    if "s16" in frame.format.name:
        arr /= 32_768.0
    elif "s32" in frame.format.name:
        arr /= 2_147_483_648.0

    n_ch = len(frame.layout.channels)
    if n_ch > 1:
        if getattr(frame.format, "is_planar", False) and arr.ndim == 2:
            arr = arr.mean(axis=0)
        else:
            arr = arr.reshape(-1, n_ch).mean(axis=1)
    return arr.ravel()


class TTSOutputTrack(AudioStreamTrack, TTSListener):
    """Streams selected TTS-backend audio to the browser via WebRTC."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        aec: Optional[Any] = None,
    ) -> None:
        AudioStreamTrack.__init__(self)
        self._loop = loop
        self._chunks: deque[npt.NDArray[np.float32]] = deque()
        self._buffered_samples = 0
        self._aec = aec

    def on_synthesis_started(self) -> None:
        pass

    def on_synthesis_completed(self) -> None:
        pass

    def clear(self) -> None:
        """Flush any buffered audio (e.g. on barge-in)."""
        try:
            self._loop.call_soon_threadsafe(self._clear_on_loop)
        except RuntimeError:
            pass

    def _clear_on_loop(self) -> None:
        self._chunks.clear()
        self._buffered_samples = 0

    def on_audio_chunk(self, audio: AudioBuffer, sample_rate: int, text: str = "") -> None:
        if self._aec is not None and hasattr(self._aec, "feed_reference"):
            self._aec.feed_reference(audio, sample_rate)
        # Resample off the asyncio event loop on the TTS worker thread
        resampled = _resample(audio.copy(), sample_rate, _WEBRTC_RATE)
        try:
            self._loop.call_soon_threadsafe(self._ingest, resampled)
        except RuntimeError:
            pass

    def _ingest(self, resampled: npt.NDArray[np.float32]) -> None:
        if resampled.size == 0:
            return
        self._chunks.append(resampled)
        self._buffered_samples += len(resampled)
        while self._buffered_samples > _MAX_TTS_BUFFER_SAMPLES and self._chunks:
            dropped = self._chunks.popleft()
            self._buffered_samples -= len(dropped)

    def _pop_frame_samples(self) -> npt.NDArray[np.float32]:
        if self._buffered_samples < _FRAME_SAMPLES:
            return np.zeros(_FRAME_SAMPLES, dtype=np.float32)

        parts: list[npt.NDArray[np.float32]] = []
        needed = _FRAME_SAMPLES
        while needed > 0 and self._chunks:
            head = self._chunks[0]
            if len(head) <= needed:
                parts.append(self._chunks.popleft())
                needed -= len(head)
            else:
                parts.append(head[:needed])
                self._chunks[0] = head[needed:]
                needed = 0
        self._buffered_samples -= _FRAME_SAMPLES
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    async def recv(self) -> av.AudioFrame:
        pts, time_base = await self.next_timestamp()
        samples = self._pop_frame_samples()

        frame = av.AudioFrame.from_ndarray(
            samples.reshape(1, -1),
            format="fltp",
            layout="mono",
        )
        frame.pts = pts
        frame.time_base = time_base
        frame.sample_rate = _WEBRTC_RATE
        return frame


def _process_browser_frame_sync(
    frame: av.AudioFrame,
    stt: STTService,
    vad: VADService,
    aec: Optional[Any] = None,
) -> None:
    samples = _frame_to_float32_mono(frame)
    samples_16k = _resample(samples, frame.sample_rate, _STT_RATE)

    if aec is not None and hasattr(aec, "process"):
        samples_16k = aec.process(samples_16k, _STT_RATE)

    try:
        speech_audio = vad.process(samples_16k, _STT_RATE)
    except Exception:
        logger.exception("VAD processing failed.")
        return

    if speech_audio.size == 0:
        return

    try:
        stt.push(speech_audio, _STT_RATE)
    except AudioQueueFull:
        pass


async def _receive_browser_audio(
    track: MediaStreamTrack,
    stt: STTService,
    vad: VADService,
    aec: Optional[Any] = None,
) -> None:
    """Continuously read browser audio, offloading DSP/VAD/STT work off the event loop."""
    try:
        while True:
            try:
                frame = await track.recv()
            except Exception:
                break

            await asyncio.to_thread(_process_browser_frame_sync, frame, stt, vad, aec)
    finally:
        if not _peer_connections:
            try:
                vad.reset()
            except Exception:
                pass


async def create_answer(
    sdp: str,
    sdp_type: str,
    tts,
    stt: STTService,
    vad: VADService,
    conversation: Any = None,
    aec: Any = None,
    player: Any = None,
) -> dict[str, str]:
    """Accept a browser offer and return an SDP answer with gathered ICE candidates."""
    if len(_peer_connections) >= _MAX_PEER_CONNECTIONS:
        raise RuntimeError(
            f"Maximum WebRTC peer connections ({_MAX_PEER_CONNECTIONS}) reached."
        )

    loop = asyncio.get_running_loop()
    pc = RTCPeerConnection(RTCConfiguration(iceServers=_ice_servers()))
    _peer_connections.add(pc)

    # Detach local server speaker playback while a remote WebRTC session is active
    # so assistant speech only streams to the browser.
    if player is not None:
        tts.remove_listener(player)
        _detached_player_refs[id(pc)] = (tts, player)

    if aec is None:
        from services.audio_processing.src import AcousticEchoCanceller
        aec = AcousticEchoCanceller()

    tts_track = TTSOutputTrack(loop=loop, aec=aec)
    tts.add_listener(tts_track)
    pc.addTrack(tts_track)

    barge_in: Any = None
    if conversation is not None:
        from services.audio_processing.src import BargeInController
        barge_in = BargeInController(
            manager=conversation,
            tts=tts,
            on_barge_in=tts_track.clear,
        )
        vad.add_listener(barge_in)
        _barge_in_refs[id(pc)] = (vad, barge_in)

    receive_tasks: set[asyncio.Task[None]] = set()
    cleaned_up = False

    async def _cleanup_peer() -> None:
        nonlocal cleaned_up
        if cleaned_up:
            return
        cleaned_up = True

        tts.remove_listener(tts_track)
        barge_entry = _barge_in_refs.pop(id(pc), None)
        if barge_entry is not None:
            v_svc, bi_ctrl = barge_entry
            v_svc.remove_listener(bi_ctrl)
        elif barge_in is not None:
            vad.remove_listener(barge_in)

        player_entry = _detached_player_refs.pop(id(pc), None)
        if player_entry is not None and not _detached_player_refs:
            t_svc, p_svc = player_entry
            t_svc.add_listener(p_svc)

        _peer_connections.discard(pc)

        for task in list(receive_tasks):
            task.cancel()
        if receive_tasks:
            await asyncio.gather(*receive_tasks, return_exceptions=True)
        receive_tasks.clear()

        try:
            await pc.close()
        except Exception:
            logger.debug("Error closing WebRTC peer connection.", exc_info=True)

    @pc.on("track")
    async def on_track(track: MediaStreamTrack) -> None:
        if track.kind == "audio":
            task = asyncio.create_task(_receive_browser_audio(track, stt, vad, aec))
            receive_tasks.add(task)
            task.add_done_callback(receive_tasks.discard)

    @pc.on("connectionstatechange")
    async def on_state_change() -> None:
        logger.info("WebRTC peer state: %s", pc.connectionState)
        if pc.connectionState in ("failed", "closed", "disconnected"):
            await _cleanup_peer()

    try:
        await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type=sdp_type))
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)
        await _wait_for_ice_gathering(pc)

        local = pc.localDescription
        if local is None or "a=candidate:" not in local.sdp:
            raise RuntimeError(
                "Server gathered no ICE candidates. Check network/firewall and "
                "VOICECHAT_ICE_SERVERS configuration."
            )

        logger.info(
            "Returning WebRTC answer (ICE state=%s, candidate lines=%d)",
            pc.iceGatheringState,
            sum(line.startswith("a=candidate:") for line in local.sdp.splitlines()),
        )
        return {"sdp": local.sdp, "type": local.type}
    except Exception:
        await _cleanup_peer()
        logger.exception("Failed to negotiate WebRTC offer/answer.")
        raise


async def close_all() -> None:
    """Close every active peer connection resiliently and restore detached listeners."""
    peers = list(_peer_connections)
    _peer_connections.clear()
    if peers:
        await asyncio.gather(*(pc.close() for pc in peers), return_exceptions=True)
    for vad_svc, bi_ctrl in list(_barge_in_refs.values()):
        vad_svc.remove_listener(bi_ctrl)
    _barge_in_refs.clear()
    restored_players: set[tuple[int, int]] = set()
    for tts_svc, player_svc in list(_detached_player_refs.values()):
        key = (id(tts_svc), id(player_svc))
        if key not in restored_players:
            tts_svc.add_listener(player_svc)
            restored_players.add(key)
    _detached_player_refs.clear()
