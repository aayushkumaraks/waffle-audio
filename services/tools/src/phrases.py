"""Filler phrases and emotional speech cues played during tool execution.

Synthesizes conversational filler sentences on the go using the active TTS pipeline,
ensuring consistent voice model, voice cloning, and audio engine characteristics.
"""
from __future__ import annotations

import hashlib
import logging
import random
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from constants import FILLER_PHRASES_ENABLED, is_benchmark_enabled

logger = logging.getLogger(__name__)

# Dictionary of contextual filler phrases with natural emotional cues and vocal tones
FILLER_PHRASES: dict[str, list[dict[str, str]]] = {
    "search": [
        {"id": "search_1", "text": "let me check.", "emotion": "curious"},
        {"id": "search_2", "text": "Searching for it.", "emotion": "focused"},
        {"id": "search_3", "text": "looking it up.", "emotion": "thoughtful"},
        {"id": "search_4", "text": "let me search that for you.", "emotion": "curious"},
        {"id": "search_5", "text": "looking that up online right now.", "emotion": "casual"},
        {"id": "search_6", "text": "searching for it on the web.", "emotion": "focused"},
        {"id": "search_7", "text": "let me see what I can find.", "emotion": "thoughtful"},
        {"id": "search_8", "text": "checking that out for you.", "emotion": "helpful"},
        {"id": "search_9", "text": "searching for it now.", "emotion": "attentive"},
        {"id": "search_10", "text": "let me search that up.", "emotion": "casual"},
    ],
    "weather": [
        {"id": "weather_1", "text": "let me check the weather.", "emotion": "curious"},
        {"id": "weather_2", "text": "looking up the forecast for you.", "emotion": "thoughtful"},
        {"id": "weather_3", "text": "checking current weather conditions.", "emotion": "attentive"},
        {"id": "weather_4", "text": "let me see what the weather looks like.", "emotion": "curious"},
        {"id": "weather_5", "text": "checking the forecast right now.", "emotion": "focused"},
        {"id": "weather_6", "text": "pulling up the weather report.", "emotion": "helpful"},
        {"id": "weather_7", "text": "let me look up the weather for that.", "emotion": "casual"},
    ],
    "time": [
        {"id": "time_1", "text": "let me check the time.", "emotion": "quick"},
        {"id": "time_2", "text": "checking the clock.", "emotion": "casual"},
        {"id": "time_3", "text": "looking up the current time for you.", "emotion": "helpful"},
        {"id": "time_4", "text": "let me check what time it is.", "emotion": "thoughtful"},
        {"id": "time_5", "text": "looking up the time zone now.", "emotion": "focused"},
    ],
    "database": [
        {"id": "db_1", "text": "querying the database now.", "emotion": "focused"},
        {"id": "db_2", "text": "let me look up those records for you.", "emotion": "helpful"},
        {"id": "db_3", "text": "checking the data.", "emotion": "analytical"},
        {"id": "db_4", "text": "pulling up the database details.", "emotion": "calm"},
        {"id": "db_5", "text": "searching through the records.", "emotion": "thoughtful"},
    ],
    "filesystem": [
        {"id": "fs_1", "text": "checking the files for you.", "emotion": "thoughtful"},
        {"id": "fs_2", "text": "looking through the directory.", "emotion": "casual"},
        {"id": "fs_3", "text": "scanning those files real quick.", "emotion": "eager"},
        {"id": "fs_4", "text": "checking the local files.", "emotion": "focused"},
        {"id": "fs_5", "text": "looking up the folder contents.", "emotion": "analytical"},
    ],
    "fetch": [
        {"id": "fetch_1", "text": "fetching that page for you.", "emotion": "curious"},
        {"id": "fetch_2", "text": "pulling up that website.", "emotion": "eager"},
        {"id": "fetch_3", "text": "reading that link now.", "emotion": "thoughtful"},
        {"id": "fetch_4", "text": "checking that web page.", "emotion": "focused"},
    ],
    "general": [
        {"id": "gen_1", "text": "let me check.", "emotion": "thoughtful"},
        {"id": "gen_2", "text": "looking it up.", "emotion": "curious"},
        {"id": "gen_3", "text": "Searching for it.", "emotion": "focused"},
        {"id": "gen_4", "text": "let me look into that.", "emotion": "helpful"},
        {"id": "gen_5", "text": "checking that right now.", "emotion": "attentive"},
        {"id": "gen_6", "text": "give me a moment while I check.", "emotion": "calm"},
        {"id": "gen_7", "text": "let me see.", "emotion": "thoughtful"},
        {"id": "gen_8", "text": "working on that now.", "emotion": "focused"},
        {"id": "gen_9", "text": "looking into that for you.", "emotion": "helpful"},
    ],
}


class PhraseManager:
    """Manages emotional filler phrases and contextual on-the-go speech generation."""

    def __init__(
        self,
        tts: Any = None,
        speak_callback: Callable[[str], None] | None = None,
        enabled: bool = FILLER_PHRASES_ENABLED,
        audio_player: Any = None,
        pcm_callback: Callable[[Any, int, str], None] | None = None,
        cache_dir: Path | str | None = None,
    ) -> None:
        self.enabled = enabled
        self._tts = tts
        self._speak_callback = speak_callback
        self._audio_player = audio_player
        self._pcm_callback = pcm_callback
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None

        self._lock = threading.Lock()
        # category -> list of recently used phrase IDs to cycle without immediate repeats
        self._recent_usage: dict[str, list[str]] = {}
        # (backend, voice, speed, phrase_id) -> (float32 PCM array, sample_rate)
        self._pcm_cache: dict[tuple[str, str, float, str], tuple[Any, int]] = {}
        self._playback_gen: int = 0
        self._bg_threads: list[threading.Thread] = []
        self._in_flight_keys: set[tuple[str, str, float, str]] = set()

    def set_cache_dir(self, cache_dir: Path | str | None) -> None:
        """Configure the persistent disk cache directory for filler PCM audio."""
        with self._lock:
            self._cache_dir = Path(cache_dir) if cache_dir is not None else None

    def cancel_pending_fillers(self) -> None:
        """Invalidate any in-flight cold filler playback without discarding cached PCM."""
        with self._lock:
            self._playback_gen += 1

    def wait_pending(self, timeout: float = 5.0) -> None:
        """Wait for any background synthesis or pre-warm threads to finish."""
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            with self._lock:
                live = [t for t in self._bg_threads if t.is_alive()]
                self._bg_threads = live
            if not live:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            for t in live:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return
                t.join(timeout=rem)

    def _track_thread(self, thread: threading.Thread) -> None:
        with self._lock:
            self._bg_threads = [t for t in self._bg_threads if t.is_alive()]
            self._bg_threads.append(thread)

    def set_tts(self, tts: Any) -> None:
        """Register the active TTSService to synthesize phrases on the go."""
        with self._lock:
            self._tts = tts

    def set_audio_player(self, player: Any) -> None:
        """Register the active AudioPlayer for direct cached filler PCM playback."""
        with self._lock:
            self._audio_player = player

    def set_pcm_callback(self, callback: Callable[[Any, int, str], None] | None) -> None:
        """Register a callback accepting (pcm_audio, sample_rate, text) for cached fillers."""
        with self._lock:
            self._pcm_callback = callback

    def set_speak_callback(self, callback: Callable[[str], None] | None) -> None:
        """Register a callback (e.g. tts.speak) to synthesize phrases on the go."""
        with self._lock:
            self._speak_callback = callback

    @property
    def cache_size(self) -> int:
        """Return the number of cached filler PCM entries currently in memory."""
        with self._lock:
            return len(self._pcm_cache)

    def clear_cache(self) -> None:
        """Clear the in-memory PCM filler cache."""
        with self._lock:
            self._pcm_cache.clear()

    def _build_cache_key(self, phrase_id: str, tts: Any) -> tuple[str, str, float, str]:
        cfg = getattr(tts, "_config", None)
        if cfg is not None:
            raw_backend = getattr(cfg, "backend", None) or type(tts).__name__
            voice = str(getattr(cfg, "voice", None) or "")
            speed = float(getattr(cfg, "speed", 1.0))
        else:
            raw_backend = type(tts).__name__
            voice = ""
            speed = 1.0
        backend = str(raw_backend).strip().lower()
        return (backend, voice, speed, phrase_id)

    def _disk_cache_path(self, key: tuple[str, str, float, str]) -> Path | None:
        if self._cache_dir is None:
            return None
        digest = hashlib.sha256("|".join(str(p) for p in key).encode("utf-8")).hexdigest()[:24]
        return self._cache_dir / f"filler_{digest}.npz"

    def _lookup_cached_pcm(self, key: tuple[str, str, float, str]) -> tuple[Any, int] | None:
        with self._lock:
            cached = self._pcm_cache.get(key)
        if cached is not None:
            return cached

        disk_path = self._disk_cache_path(key)
        if disk_path is not None and disk_path.is_file():
            try:
                data = np.load(disk_path)
                audio = np.asarray(data["audio"], dtype=np.float32)
                sample_rate = int(data["sample_rate"])
                with self._lock:
                    self._pcm_cache[key] = (audio, sample_rate)
                return audio, sample_rate
            except Exception as exc:
                logger.debug("Failed loading cached filler %s: %s", disk_path, exc)
        return None

    def _get_or_synthesize_pcm(
        self, phrase_id: str, phrase_text: str, tts: Any
    ) -> tuple[Any, int] | None:
        key = self._build_cache_key(phrase_id, tts)
        cached = self._lookup_cached_pcm(key)
        if cached is not None:
            return cached

        audio, sample_rate = tts.synthesize_direct(phrase_text)
        arr = np.asarray(audio, dtype=np.float32)
        sr = int(sample_rate)
        if arr.size == 0:
            return None

        with self._lock:
            self._pcm_cache[key] = (arr, sr)
            disk_path = self._disk_cache_path(key)
            cache_dir = self._cache_dir

        if disk_path is not None and cache_dir is not None:
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                np.savez(disk_path, audio=arr, sample_rate=np.int32(sr))
            except Exception as exc:
                logger.debug("Failed persisting cached filler %s: %s", disk_path, exc)

        return arr, sr

    def prewarm_cache(
        self,
        categories: Sequence[str] | None = None,
        phrases_per_category: int = 1,
    ) -> int:
        """Pre-synthesize filler phrases into the PCM cache without playing them."""
        with self._lock:
            tts = self._tts
        if tts is None or not hasattr(tts, "synthesize_direct"):
            return 0
        if not getattr(tts, "_started", True):
            return 0

        target_categories = list(categories) if categories is not None else list(FILLER_PHRASES.keys())
        warmed = 0
        for cat in target_categories:
            phrases = FILLER_PHRASES.get(cat, [])[: max(0, phrases_per_category)]
            for entry in phrases:
                try:
                    result = self._get_or_synthesize_pcm(entry["id"], entry["text"], tts)
                    if result is not None:
                        warmed += 1
                except Exception as exc:
                    logger.debug("Failed pre-warming filler '%s': %s", entry["id"], exc)
        return warmed

    def prewarm_cache_async(
        self,
        categories: Sequence[str] | None = None,
        phrases_per_category: int = 2,
    ) -> threading.Thread:
        """Start pre-warming filler PCM cache on a daemon background thread."""
        thread = threading.Thread(
            target=self.prewarm_cache,
            kwargs={
                "categories": categories,
                "phrases_per_category": phrases_per_category,
            },
            name="filler-prewarm",
            daemon=True,
        )
        self._track_thread(thread)
        thread.start()
        return thread

    def interrupt_tts(self) -> None:
        """Safely cancel pending fillers and interrupt the attached TTS service if present."""
        self.cancel_pending_fillers()
        with self._lock:
            tts = self._tts
        if tts is not None and hasattr(tts, "interrupt"):
            try:
                tts.interrupt()
            except Exception:
                pass

    _CATEGORY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
        ("weather", re.compile(r"\b(weather|forecast|meteo|rain|temperature|climate)\b")),
        ("search", re.compile(r"\b(search|duckduckgo|ddgs|google|lookup|query_web|find)\b")),
        ("database", re.compile(r"\b(sql|sqlite|database|query_db|db|table|records)\b")),
        ("filesystem", re.compile(r"\b(file|dir|directory|read_file|path|folder|filesystem)\b")),
        ("time", re.compile(r"\b(time|clock|date|timezone|now)\b")),
        ("fetch", re.compile(r"\b(fetch|url|http|curl|browser|puppeteer|webpage)\b")),
    ]

    def match_category(self, tool_name: str, arguments: dict[str, Any] | None = None) -> str:
        """Map tool name and arguments to the most accurate category using word boundaries."""
        target = (tool_name or "").lower().replace("_", " ").replace("-", " ")
        args_str = " ".join(f"{k} {v}" for k, v in (arguments or {}).items()).lower()
        combined = f"{target} {args_str}"

        for category, pattern in self._CATEGORY_PATTERNS:
            if pattern.search(combined):
                return category
        return "general"

    def select_phrase(
        self, tool_name: str, arguments: dict[str, Any] | None = None
    ) -> dict[str, str]:
        """Pick the most accurate phrase, avoiding repeats and randomizing among similar phrases."""
        with self._lock:
            category = self.match_category(tool_name, arguments)
            phrase_list = FILLER_PHRASES.get(category) or FILLER_PHRASES["general"]

            used_ids = self._recent_usage.setdefault(category, [])

            # Filter out recently used phrases in this category
            unused_phrases = [p for p in phrase_list if p["id"] not in used_ids]

            # If all phrases in category have been used, reset history for this category
            if not unused_phrases:
                used_ids.clear()
                unused_phrases = phrase_list

            # Prefer already-cached unused phrases when available
            candidates = unused_phrases
            if self._tts is not None and self._pcm_cache:
                cached_unused = [
                    p
                    for p in unused_phrases
                    if self._build_cache_key(p["id"], self._tts) in self._pcm_cache
                ]
                if cached_unused:
                    candidates = cached_unused

            # Randomize among candidate unused phrases
            chosen = random.choice(candidates)
            used_ids.append(chosen["id"])

            return {
                "id": chosen["id"],
                "text": chosen["text"],
                "emotion": chosen["emotion"],
                "category": category,
            }

    def _synthesize_and_play_miss(
        self,
        key: tuple[str, str, float, str],
        chosen: dict[str, str],
        phrase_text: str,
        tool_name: str,
        tts: Any,
        pcm_cb: Callable[[Any, int, str], None] | None,
        player: Any,
        gen: int,
        t_start: float,
    ) -> None:
        with self._lock:
            if key in self._in_flight_keys:
                return
            self._in_flight_keys.add(key)

        try:
            cached = self._get_or_synthesize_pcm(chosen["id"], phrase_text, tts)
            if cached is None:
                return
            audio, sample_rate = cached
            with self._lock:
                still_valid = self._playback_gen == gen
            if not still_valid:
                return
            if pcm_cb is not None:
                pcm_cb(audio, sample_rate, phrase_text)
            elif player is not None and hasattr(player, "play_pcm"):
                player.play_pcm(audio, sample_rate, text=phrase_text)
            if is_benchmark_enabled():
                elapsed = time.perf_counter() - t_start
                logger.info(
                    "[FILLER BENCHMARK] Played async-cached filler [%s / %s] '%s' for tool '%s' in %.4fs",
                    chosen.get("category", "general"),
                    chosen.get("emotion", "neutral"),
                    phrase_text,
                    tool_name,
                    elapsed,
                )
        except Exception as exc:
            logger.warning("Cached filler synthesis failed; falling back to tts.speak: %s", exc)
            with self._lock:
                still_valid = self._playback_gen == gen
            if still_valid and hasattr(tts, "speak"):
                try:
                    tts.speak(phrase_text)
                except Exception as speak_exc:
                    logger.warning("Error dispatching fallback filler phrase to TTSService: %s", speak_exc)
        finally:
            with self._lock:
                self._in_flight_keys.discard(key)

    def play_filler(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        callback: Callable[[str], None] | None = None,
    ) -> dict[str, str] | None:
        """Pick a contextual phrase and generate/speak it on the go using the active TTS pipeline."""
        if not self.enabled:
            return None

        t_start = time.perf_counter()
        chosen = self.select_phrase(tool_name, arguments)
        phrase_text = chosen["text"]

        with self._lock:
            speak_fn = callback or self._speak_callback
            pcm_cb = self._pcm_callback
            player = self._audio_player
            tts = self._tts

        # Prefer cached PCM direct playback when no explicit speak callback is set
        if speak_fn is None and tts is not None and hasattr(tts, "synthesize_direct") and getattr(tts, "_started", True):
            has_pcm_target = pcm_cb is not None or (player is not None and hasattr(player, "play_pcm"))
            if has_pcm_target:
                key = self._build_cache_key(chosen["id"], tts)
                cached = self._lookup_cached_pcm(key)
                if cached is not None:
                    try:
                        audio, sample_rate = cached
                        if pcm_cb is not None:
                            pcm_cb(audio, sample_rate, phrase_text)
                        else:
                            player.play_pcm(audio, sample_rate, text=phrase_text)
                        if is_benchmark_enabled():
                            elapsed = time.perf_counter() - t_start
                            logger.info(
                                "[FILLER BENCHMARK] Played cached filler [%s / %s] '%s' for tool '%s' in %.4fs",
                                chosen.get("category", "general"),
                                chosen.get("emotion", "neutral"),
                                phrase_text,
                                tool_name,
                                elapsed,
                            )
                        return chosen
                    except Exception as exc:
                        logger.warning("Cached filler playback failed; falling back to tts.speak: %s", exc)
                else:
                    with self._lock:
                        gen = self._playback_gen
                    thread = threading.Thread(
                        target=self._synthesize_and_play_miss,
                        args=(key, chosen, phrase_text, tool_name, tts, pcm_cb, player, gen, t_start),
                        name=f"filler-synth-{chosen['id']}",
                        daemon=True,
                    )
                    self._track_thread(thread)
                    thread.start()
                    return chosen

        target_fn: Callable[[str], None] | None = speak_fn
        target_label = "callback"
        if target_fn is None and tts is not None and hasattr(tts, "speak"):
            target_fn = tts.speak
            target_label = "TTSService"

        if target_fn is not None:
            try:
                target_fn(phrase_text)
                if is_benchmark_enabled():
                    elapsed = time.perf_counter() - t_start
                    logger.info(
                        "[FILLER BENCHMARK] Spoke filler phrase [%s / %s] '%s' for tool '%s' via %s in %.4fs",
                        chosen.get("category", "general"),
                        chosen.get("emotion", "neutral"),
                        phrase_text,
                        tool_name,
                        target_label,
                        elapsed,
                    )
            except Exception as exc:
                logger.warning("Error dispatching filler phrase to %s: %s", target_label, exc)
        else:
            logger.debug(
                "No TTS pipeline or speak callback attached; phrase '%s' selected but not spoken.",
                phrase_text,
            )

        return chosen

