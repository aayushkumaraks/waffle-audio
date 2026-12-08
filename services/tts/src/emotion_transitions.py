"""Cached vocal transition fillers and acoustic smoothing for mid-reply emotion switches.

When an assistant reply transitions from one emotion voice state to another
(e.g. ``sad`` -> ``happy`` or ``neutral`` -> ``whisper``), abrupt concatenation
of two different voice-cloning states sounds jarring.  This module provides:

1. Optional custom ``.wav`` overrides loaded from ``<models_dir>/transitions/``.
2. On-demand TTS-synthesized short vocal transition cues (e.g. ``"Oh,"``,
   ``"Mmm..."``, ``"Shh,"``, ``"Well,"``) generated with the target emotion
   voice state and cached in memory for zero-latency reuse.
3. Automatic duplicate-opener suppression (if the next sentence already begins
   with an interjection like ``"Well,"`` or ``"Oh,"``, a clean natural pause is
   used instead of repeating the word).
4. Leading/trailing silence padding and linear fade envelopes to eliminate clicks.
"""
from __future__ import annotations

import logging
import re
import threading
import wave
from pathlib import Path
from typing import Any

import numpy as np

from services.tts.src.tts_types import AudioBuffer

logger = logging.getLogger(__name__)

# Curated ultra-short vocal bridge cues per (from_emotion, to_emotion) transition.
_PAIR_CUES: dict[tuple[str, str], tuple[str, ...]] = {
    ("sad", "happy"): ("Oh, wait,", "Ah,"),
    ("neutral", "happy"): ("Oh,", "Ah,"),
    ("whisper", "happy"): ("Oh,", "Ah,"),
    ("happy", "sad"): ("Oh...", "Mmm..."),
    ("neutral", "sad"): ("Mmm...", "Oh..."),
    ("whisper", "sad"): ("Oh...", "Mmm..."),
    ("neutral", "whisper"): ("Shh,", "Psst,"),
    ("happy", "whisper"): ("Shh,", "Psst,"),
    ("sad", "whisper"): ("Shh,",),
    ("sad", "neutral"): ("Well,", "Anyway,"),
    ("happy", "neutral"): ("Well,", "So,"),
    ("whisper", "neutral"): ("Well,", "So,"),
}

# Fallback cues keyed solely by target emotion.
_TARGET_CUES: dict[str, tuple[str, ...]] = {
    "happy": ("Oh,", "Ah,"),
    "sad": ("Oh...", "Mmm..."),
    "whisper": ("Shh,", "Psst,"),
    "neutral": ("Well,", "So,"),
}

# Leading interjections that already act as a natural vocal transition.
_LEADING_INTERJECTIONS = frozenset(
    {
        "oh",
        "ah",
        "well",
        "wait",
        "hmm",
        "mmm",
        "shh",
        "psst",
        "so",
        "anyway",
        "hey",
        "uh",
        "um",
        "but",
    }
)

_FIRST_WORD_RE = re.compile(r"^\s*([a-zA-Z']+)")


def _extract_first_word(text: str) -> str:
    match = _FIRST_WORD_RE.match(text or "")
    return match.group(1).lower() if match else ""


def apply_fade(
    audio: AudioBuffer,
    sample_rate: int,
    fade_in_ms: float = 15.0,
    fade_out_ms: float = 25.0,
) -> AudioBuffer:
    """Apply linear fade-in and fade-out ramps to prevent boundary clicks."""
    out = np.asarray(audio, dtype=np.float32).reshape(-1).copy()
    n = out.size
    if n == 0 or sample_rate <= 0:
        return out

    if fade_in_ms > 0:
        fi = min(int(sample_rate * fade_in_ms / 1000.0), n // 2)
        if fi > 1:
            out[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)

    if fade_out_ms > 0:
        fo = min(int(sample_rate * fade_out_ms / 1000.0), n // 2)
        if fo > 1:
            out[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)

    return out


def _trim_silence(audio: AudioBuffer, sample_rate: int, threshold: float = 0.008) -> AudioBuffer:
    """Trim excess leading/trailing silence while keeping a tiny natural margin."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    above = np.flatnonzero(np.abs(arr) >= threshold)
    if above.size == 0:
        return np.zeros(0, dtype=np.float32)
    margin = int(sample_rate * 0.02)  # 20 ms margin
    start = max(0, int(above[0]) - margin)
    end = min(arr.size, int(above[-1]) + 1 + margin)
    return arr[start:end]


def _build_silence(sample_rate: int, duration_ms: float) -> AudioBuffer:
    n_samples = max(0, int(sample_rate * duration_ms / 1000.0))
    return np.zeros(n_samples, dtype=np.float32)


def _load_wav_mono_float32(path: Path, target_sample_rate: int) -> AudioBuffer | None:
    """Load a PCM WAV file as mono float32 resampled to target_sample_rate."""
    try:
        with wave.open(str(path), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            src_rate = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
    except Exception as exc:
        logger.warning("Failed to read transition WAV '%s': %s", path, exc)
        return None

    if not raw or src_rate <= 0:
        return None

    if sampwidth == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        logger.warning("Unsupported WAV sample width %d in '%s'", sampwidth, path)
        return None

    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1)

    if src_rate != target_sample_rate:
        try:
            from services.audio_processing.src import resample_audio

            arr = resample_audio(arr, src_rate, target_sample_rate)
        except Exception as exc:
            logger.warning("Failed to resample transition WAV '%s': %s", path, exc)
            return None

    return np.asarray(arr, dtype=np.float32).reshape(-1)


class EmotionTransitionManager:
    """Produces cached, natural audio bridges between mid-reply emotion switches."""

    def __init__(
        self,
        gender: str,
        transitions_dir: Path | str | None = None,
        enabled: bool = True,
        lead_pause_ms: float = 120.0,
        trail_pause_ms: float = 90.0,
        pause_only_ms: float = 180.0,
        peak_ceiling: float = 0.75,
    ) -> None:
        self.gender = (gender or "female").strip().lower()
        self.transitions_dir = Path(transitions_dir) if transitions_dir else None
        self.enabled = enabled
        self.lead_pause_ms = lead_pause_ms
        self.trail_pause_ms = trail_pause_ms
        self.pause_only_ms = pause_only_ms
        self.peak_ceiling = peak_ceiling

        self._cache: dict[tuple[str, str, str, int], AudioBuffer] = {}
        self._wav_cache: dict[tuple[str, str, int], AudioBuffer | None] = {}
        self._cursor: dict[tuple[str, str], int] = {}
        self._lock = threading.Lock()

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()
            self._wav_cache.clear()
            self._cursor.clear()

    def _find_custom_wav(self, from_emotion: str, to_emotion: str) -> Path | None:
        if self.transitions_dir is None or not self.transitions_dir.is_dir():
            return None

        candidates = (
            self.transitions_dir / f"{self.gender}_{from_emotion}_to_{to_emotion}.wav",
            self.transitions_dir / f"{from_emotion}_to_{to_emotion}.wav",
            self.transitions_dir / f"{self.gender}_{to_emotion}.wav",
            self.transitions_dir / f"{to_emotion}.wav",
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    def _shape_clip(self, audio: AudioBuffer, sample_rate: int) -> AudioBuffer:
        """Trim excess silence, gently cap volume, fade edges, and wrap in natural pauses."""
        trimmed = _trim_silence(audio, sample_rate)
        if trimmed.size == 0:
            return _build_silence(sample_rate, self.pause_only_ms)

        peak = float(np.max(np.abs(trimmed)))
        if peak > self.peak_ceiling and peak > 0:
            trimmed = trimmed * (self.peak_ceiling / peak)

        faded = apply_fade(trimmed, sample_rate, fade_in_ms=15.0, fade_out_ms=25.0)
        lead = _build_silence(sample_rate, self.lead_pause_ms)
        trail = _build_silence(sample_rate, self.trail_pause_ms)
        return np.concatenate((lead, faded, trail)).astype(np.float32, copy=False)

    def _select_cue(self, from_emotion: str, to_emotion: str, next_text: str) -> str | None:
        """Pick a non-redundant short vocal cue, or None if next_text already opens with one."""
        next_first = _extract_first_word(next_text)
        if next_first in _LEADING_INTERJECTIONS:
            return None

        cues = _PAIR_CUES.get((from_emotion, to_emotion)) or _TARGET_CUES.get(to_emotion, ())
        if not cues:
            return None

        with self._lock:
            key = (from_emotion, to_emotion)
            idx = self._cursor.get(key, 0)
            self._cursor[key] = (idx + 1) % len(cues)

        for offset in range(len(cues)):
            cue = cues[(idx + offset) % len(cues)]
            if _extract_first_word(cue) != next_first:
                return cue
        return None

    def get_transition_audio(
        self,
        from_emotion: str,
        to_emotion: str,
        next_text: str,
        engine: Any,
        voice_state: Any,
        sample_rate: int,
    ) -> AudioBuffer | None:
        """Return a shaped float32 audio bridge for ``from_emotion -> to_emotion``.

        Must be called while the caller holds ``engine_lock`` if synthesis is needed.
        """
        if not from_emotion or not to_emotion or from_emotion == to_emotion:
            return None
        if sample_rate <= 0:
            return None
        if not self.enabled:
            return _build_silence(sample_rate, self.pause_only_ms)

        # 1. Custom .wav override (cached per pair & sample rate)
        wav_key = (from_emotion, to_emotion, sample_rate)
        with self._lock:
            has_wav_entry = wav_key in self._wav_cache
            cached_wav = self._wav_cache.get(wav_key)

        if not has_wav_entry:
            wav_path = self._find_custom_wav(from_emotion, to_emotion)
            if wav_path is not None:
                raw_wav = _load_wav_mono_float32(wav_path, sample_rate)
                cached_wav = self._shape_clip(raw_wav, sample_rate) if raw_wav is not None else None
            else:
                cached_wav = None
            with self._lock:
                self._wav_cache[wav_key] = cached_wav

        if cached_wav is not None:
            return cached_wav

        # 2. Pick a short vocal cue (or fall back to clean pause if next_text starts with an interjection)
        cue = self._select_cue(from_emotion, to_emotion, next_text)
        if cue is None:
            return _build_silence(sample_rate, self.pause_only_ms)

        cache_key = (self.gender, to_emotion, cue, sample_rate)
        with self._lock:
            cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        # 3. Synthesize once with the active target emotion voice state and cache it
        if engine is None or voice_state is None:
            return _build_silence(sample_rate, self.pause_only_ms)

        try:
            parts: list[AudioBuffer] = []
            for chunk in engine.generate_audio_stream(voice_state, cue):
                arr = chunk.detach().cpu().numpy().reshape(-1).astype(np.float32, copy=False)
                if arr.size > 0:
                    parts.append(arr)
            if not parts:
                return _build_silence(sample_rate, self.pause_only_ms)
            raw_audio = parts[0] if len(parts) == 1 else np.concatenate(parts)
            shaped = self._shape_clip(raw_audio, sample_rate)
        except Exception as exc:
            logger.debug(
                "Transition cue synthesis failed for %s -> %s (%r): %s",
                from_emotion,
                to_emotion,
                cue,
                exc,
            )
            return _build_silence(sample_rate, self.pause_only_ms)

        with self._lock:
            self._cache[cache_key] = shaped
        logger.info(
            "Cached emotion transition filler [%s -> %s] cue=%r (%.0f ms)",
            from_emotion,
            to_emotion,
            cue,
            len(shaped) / sample_rate * 1000.0,
        )
        return shaped
