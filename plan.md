# Voice Streaming Latency Optimization Plan

> Inspired by real-time voice streaming optimization strategies (e.g., ElevenLabs' latency/compute architecture), adapted for `waffle-audio`'s local in-process pipeline where "cost" means **GPU/CPU cycles, VRAM pressure, and lock contention**.

---

## 1. Objective & Baseline

**Goal:** Reduce end-to-end turn latency, LLM TTFT, TTS TTFA, filler onset delay, barge-in floor, and idle CPU/GPU waste while preserving voice quality and test reliability.

**Measured baseline** (from `docs/benchmarks.md`):

| Metric | Baseline |
| :--- | :--- |
| Conversational fast path E2E | `0.83 s` |
| 10-turn average warm E2E | `1.23 s` |
| LLM TTFT (average) | `0.64 s` (`0.32 s` fast-path / `0.70 s` detailed) |
| Tool filler phrase onset | `~0.50 s` (synthesized on-the-go via TTS) |
| Tool turn E2E (incl. 1.88 s DDG search) | `4.38 s` |

**What does *not* apply directly here:**
- Cloud API per-character pricing, multi-region edge hosting, and multi-context WebSocket multiplexing (the local pipeline runs in-process over NumPy buffers).
- Separate neural turn-taking models (would compete for GPU/CPU with Moonshine, Ollama, and Pocket TTS).
- Eager speculative LLM generation on unstable STT partials (deferred to Tier 3 due to single-GPU Ollama queue contention).

---

## 2. Engineering Workflow (per `AGENTS.md`)

1. **Git branching:** Always work on feature branches off `main`; never push to `main`.
2. **Decomposition & parallelism:** Execute independent tracks in parallel across disjoint files; sequence dependent tracks explicitly.
3. **Strict TDD:** Write failing tests first (`PYTHONPATH=. uv run pytest <target>`), implement the minimal change to pass, then run the full suite (`PYTHONPATH=. uv run pytest tests/`).

---

## 3. Tier 1 — High ROI, Low Risk, Pure Wins

### - [x] 1.1 Fix Ollama KV-Cache Prefix Busting
- **Files:** `services/llm/src/llm_provider.py` (`_build_persona_prefix`, `_build_default_system_prompt`, `_build_tool_system_prompt`, `_build_followup_system_prompt`, `generate`, `_build_request`)
- **Problem:** `_build_persona_prefix()` embeds `Current date and time: ... %I:%M %p` at the start of the system prompt, invalidating Ollama's KV-cache prefix every 60 seconds. Switching among three distinct system prompts breaks prefix sharing further.
- **Design:**
  - Keep the leading system prompt prefix **100% immutable** across turns (static persona + speech rules).
  - Share a single static base prefix across default, tool, and follow-up modes; append mode-specific instructions at the tail.
  - Inject live minute-level date/time at the tail of the latest user/tool turn (or when time/date is queried) so accuracy is preserved without busting the KV cache.
- **TDD tests (`tests/test_llm_service.py`):**
  - System prompt prefix is byte-identical across different minute timestamps.
  - Default, tool, and follow-up prompts share an identical leading static prefix.
  - Live time/date context is still included in the request payload without mutating the static prefix.
- **Expected gain:** `~200–400 ms` faster TTFT after minute boundaries and mode switches + reduced prefill load.

### - [x] 1.2 Cache Static Filler Phrases (PCM Cache)
- **Files:** `services/tools/src/phrases.py`, `services/audio/src/audio_player.py`, `services/pipeline.py`
- **Problem:** ~45 static bridge phrases in `FILLER_PHRASES` are re-synthesized via `tts.speak()` on every tool call (`~0.50 s`), holding `BaseTTSService._engine_lock` and risking contention with follow-up TTS chunks.
- **Design:**
  - Add a PCM audio cache keyed by `(backend, voice, speed, phrase_id)` (in-memory with optional disk persistence).
  - On cache hit, enqueue cached float32 PCM directly onto `AudioPlayer` while respecting barge-in generation counters, bypassing `tts.speak()` and `_engine_lock`.
  - Populate lazily on first miss, with optional background pre-warm during idle startup.
- **TDD tests (`tests/test_tools.py`, `tests/test_audio_player.py`):**
  - Cache hit bypasses `tts.speak()` and enqueues PCM directly.
  - Cache keys isolate entries across different `(backend, voice, speed, phrase_id)` combinations.
  - Barge-in cleanly interrupts and discards queued cached filler audio.
- **Expected gain:** `~450–500 ms` faster filler onset + zero TTS lock contention.

### - [x] 1.3 Shrink the 80-Char Pre-Tool Buffer Stall
- **Files:** `services/llm/src/llm_provider.py` (`_stream_or_collect_tools`)
- **Problem:** `buffer_threshold = 80 if has_tools_config else 0` stalls ~15–20 words before starting TTS on any turn matching the broad `TOOL_RELATED_INTENT_PATTERN` regex (`check`, `find`, `time`, `what is`).
- **Design:**
  - Reduce `buffer_threshold` from `80` to `~16–20` chars—enough to detect inline tool-call prefixes (`<tool_call`, `{"name"`, `{"function"`, `[tool_call`, ```` ```json ````).
  - Keep inline tool-call and tool-promise suppression intact.
- **TDD tests (`tests/test_llm_service.py`):**
  - Normal conversational reply with `tools` attached begins streaming before 25 chars.
  - Inline `<tool_call>` / JSON tool calls are still suppressed and never leak to speech callbacks.
  - `"Let me check..."` style tool promises remain suppressed when tools are attached.
- **Expected gain:** `~300–600 ms` faster TTFA on false-positive tool-intent turns.

### - [x] 1.4 Pre-TTS Text Sanitizer
- **Files:** `services/conversation/src/manager.py` (helper invoked in `_speak()`, optionally defined in `services/conversation/src/sentence_gate.py`)
- **Problem:** Small local models occasionally emit markdown, stage directions, emojis, or raw URLs despite `_VOICE_RULES`.
- **Design:**
  - Lightweight regex sanitizer before `self._tts.speak()` that strips stray markdown (`**`, `*`, `` ` ``, `#`), bracketed/asterisked stage directions (`*laughs*`, `[sighs]`), emojis, and raw URLs.
  - Skip calling `self._tts.speak()` if the sanitized output is empty/whitespace.
- **TDD tests (`tests/test_pipeline_optimizations.py` or `tests/test_conversation_app.py`):**
  - Markdown, stage tags, emojis, and URLs are stripped cleanly.
  - Normal spoken text and conversational punctuation remain unchanged.
  - Empty post-sanitization chunks are not dispatched to TTS.
- **Expected gain:** Eliminates wasted TTS compute and garbled audio artifacts.

---

## 4. Tier 2 — High Impact, Tuning & Live Benchmarking

### - [ ] 2.1 Lower STT `update_interval` + Bounded VAD Silence Gating
- **Files:** `services/stt/src/stt_service.py`, `services/pipeline.py`, `constants.py`
- **Problem:** `STTConfig.update_interval` defaults to `0.5 s`, adding quantization lag before completion fires. `UnifiedPipeline.feed_microphone_audio()` discards `self.vad.process()` output and pushes continuous silence to Moonshine 100% of the time.
- **Design:**
  - Make STT `update_interval` configurable via env/constant with a lower default (`0.15–0.20 s` vs `0.5 s`).
  - Use `self.vad.process()` in `UnifiedPipeline.feed_microphone_audio()` to gate prolonged silence while forwarding speech + pre-roll + a configurable trailing silence tail (`~600–800 ms`) so Moonshine reliably emits `on_line_completed`, then pausing STT pushes during idle silence.
- **TDD tests (`tests/test_stt_service.py`, `tests/test_vad_service.py`):**
  - Silence frames beyond the trailing tail are not pushed to STT.
  - Speech frames, pre-roll, and the trailing silence tail *are* pushed.
  - Resumed speech immediately re-opens forwarding.
- **Caveat:** Verify trailing silence tail duration live against Moonshine finalization.
- **Expected gain:** `~150–300 ms` faster STT finalization + significant idle CPU reduction.

### - [ ] 2.2 Fuse VAD End-of-Speech with `SentenceGate` + Progressive `ClauseChunker` Schedule
- **Files:** `services/conversation/src/sentence_gate.py`, `services/conversation/src/manager.py`, `services/pipeline.py`, `constants.py`
- **Problem:** `SentenceGate` stacks a `0.25–0.75 s` timer after STT already waited to finalize; short unpunctuated replies (`"Yes"`, `"Hello"`) score `0.20` and wait the full delay. `ClauseChunker` has no max-word fallback for unpunctuated openers and keeps splitting later chunks at short 5-word clauses.
- **Design:**
  - Add a configurable turn `eagerness` setting and wire `VADService.on_speech_ended` into `SentenceGate`.
  - Recognize complete short replies (`"Yes"`, `"No"`, `"Hello"`, `"Stop"`, etc.) so finalized turns can fast-fire without double-waiting, while keeping patience for dangling words (`"I want to..."`).
  - Implement a progressive `chunk_length_schedule` in `ClauseChunker`: aggressive chunk 1 (`3–6` words, with a hard word-cap fallback around `~7–8` words if no punctuation arrives), then wider chunks 2+ (`12–20` words or full sentences) for smoother prosody and fewer TTS calls.
- **TDD tests (`tests/test_pipeline_optimizations.py`):**
  - VAD end-of-speech accelerates complete and short affirmative utterances without cutting off dangling words.
  - `eagerness` adjusts delay behavior deterministically.
  - `ClauseChunker` forces chunk 1 at the word cap without punctuation and widens subsequent chunk thresholds.
- **Expected gain:** `~150–500 ms` faster turn-taking + smoother prosody.

### - [ ] 2.3 Warm `AudioPlayer` Stream, 512-Frame Barge-In Slice, Quantized TTS Benchmark, & Kokoro Loop Reuse
- **Files:** `services/audio/src/audio_player.py`, `constants.py`, `services/tts/src/pocket_tts_service.py`, `services/tts/src/kokoro_tts_service.py`
- **Problem:**
  - `AudioPlayer` opens `sd.OutputStream` lazily on the first chunk.
  - `_WRITE_SLICE = 2048` adds an `~85 ms` barge-in floor at 24 kHz.
  - `TTS_QUANTIZE` defaults to `False` despite Pocket TTS supporting quantization.
  - `KokoroTTSService._stream_audio()` spawns a new `Thread` + `asyncio.run()` per chunk.
- **Design:**
  - Pre-open `sd.OutputStream` during `AudioPlayer.start()` (with safe reopen fallback if the synthesized sample rate differs).
  - Reduce `_WRITE_SLICE` from `2048` (`~85 ms`) to `512` (`~21 ms`).
  - Benchmark `VOICECHAT_TTS_QUANTIZE=true` on Pocket TTS (local Flash-tier equivalent).
  - Replace per-chunk `Thread` + `asyncio.run()` in `KokoroTTSService` with a single persistent background event-loop worker cleanly torn down on `stop()`.
- **TDD tests (`tests/test_audio_player.py`, `tests/test_tts_services.py`):**
  - Stream is pre-opened on `start()` and safely reopened on sample-rate change.
  - Playback slices respect `512` frames and abort promptly on `interrupt()`.
  - `KokoroTTSService` reuses one background loop/thread across multiple synthesis calls and exits cleanly on `stop()`.
- **Expected gain:** `~60 ms` faster barge-in, eliminated first-turn output init lag, lower TTS thread/CPU overhead.

---

## 5. Tier 3 — WebRTC & Stretch Optimizations (Deferred Until Tiers 1–2 Benchmarked)

### - [ ] 3.1 WebRTC Resampling Offload & Frame Batching
- **Files:** `services/api/webrtc_handler.py`
- **Design:** Move 48 kHz resampling in `TTSOutputTrack.on_audio_chunk()` off the TTS worker thread (dedicated queue/worker) and reduce per-20 ms-frame `asyncio.to_thread()` dispatch overhead in `_receive_browser_audio()`.
- **TDD tests:** `tests/test_api_service.py`.

### - [ ] 3.2 Speculative Ollama Prompt Prefill on Stable STT Partials
- **Files:** `services/conversation/src/manager.py`, `services/llm/src/llm_provider.py`
- **Design:** Revisit only after Tiers 1–2 are benchmarked. Evaluate whether a single local GPU Ollama instance benefits from early prefill on stable partials or suffers from abort/KV-cache contention.

---

## 6. Parallel & Sequenced Execution Plan

| Wave | Mode | Track | Items | Primary Files |
| :--- | :--- | :--- | :--- | :--- |
| **Wave 1** | Parallel | Track A | `1.1`, `1.3` | `services/llm/src/llm_provider.py`, `tests/test_llm_service.py` |
| **Wave 1** | Parallel | Track B | `1.2` | `services/tools/src/phrases.py`, `tests/test_tools.py` *(audio hook integrated cleanly)* |
| **Wave 1** | Parallel | Track C | `1.4` | `services/conversation/src/manager.py`, `tests/test_pipeline_optimizations.py` |
| **Wave 2** | Parallel | Track D | `2.1` | `services/stt/src/stt_service.py`, `services/pipeline.py`, `tests/test_stt_service.py` |
| **Wave 2** | Parallel | Track E | `2.3` | `services/audio/src/audio_player.py`, `services/tts/src/kokoro_tts_service.py`, `tests/test_audio_player.py`, `tests/test_tts_services.py` |
| **Wave 3** | Sequenced | Track F | `2.2` + `1.2` wire-up | `services/conversation/src/sentence_gate.py`, `services/conversation/src/manager.py`, `services/pipeline.py`, `services/audio/src/audio_player.py` |
| **Wave 4** | Optional | Tier 3 | `3.1`, eval `3.2` | `services/api/webrtc_handler.py`, `tests/test_api_service.py` |

*(Note: Keep edits to `services/audio/src/audio_player.py` serialized—Track E lands the warm stream + 512-frame slice, then Track F wires Track B's direct cached PCM playback helper.)*

---

## 7. Verification & Benchmarking Criteria

- **Deterministic test suite:** `PYTHONPATH=. uv run pytest tests/` passes all existing and new TDD tests.
- **Live latency profiling:** Run `./run.sh --verbose --benchmark` and compare `logs/benchmarks.jsonl` against the baseline in Section 1 for:
  - LLM TTFT (including turns crossing a minute boundary and mode switches)
  - Filler phrase onset latency and absence of TTS lock blocking
  - STT finalization reliability with bounded VAD silence gating
  - Conversational turn E2E latency and barge-in stop latency
  - `VOICECHAT_TTS_QUANTIZE=true` vs `false` trade-off (speed vs voice quality)
