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

### Live Tier 1 Validation Audit (`logs/voicechat.log`, 2026-12-31)

Observed across the two CLI sessions (`15:27–15:33` and `15:58–16:03`):

| Area | Observed Behavior | Evidence |
| :--- | :--- | :--- |
| **Cold startup** | `78 s` total (`15:58:28` → `15:59:46`) | `59.7 s` Pocket TTS load (438 MB under `/mnt/d/` DrvFs) + `9.2 s` sequential MCP discovery (`time`: 3 tools in `7.4 s`, `weather`: 12 tools in `1.8 s`). |
| **Turn 1 cold stall** | `49.1 s` (`16:00:12.594` → `16:01:01.711`) | Occurred even though `_warm_up()` completed at `15:59:56.147` (16 s earlier). Prior run (`15:32:28`) hit the `60 s` `httpx.ReadTimeout` and left `ConversationUI` stuck on `PROCESSING`. |
| **Warm conversational turns** | `0.53 s` (Turn 2), `0.63 s` (Turn 3) | Total LLM generation once warm — confirms KV cache works after Turn 1. |
| **Filler PCM cache regression (`1.2`)** | **`+0.75–1.03 s` synchronous stall** *before* `execute_tool()` on all 5 tool calls | Gaps between `Executing tool` and `[TOOL] Requesting tool execution`: `47.972→48.725`, `07.172→08.022`, `36.081→37.111`, `54.189→55.065`, `14.063→15.081`. Neither `prewarm_cache()` nor `cache_dir` is wired, and cache misses run `tts.synthesize_direct()` synchronously on the LLM thread. |
| **Context compactor churn** | Compaction fired on consecutive tool turns | `16:03:00` (`14→5` msgs) then `16:03:20` (`7→5` msgs) one turn later; 500-char `(Tool context: ...)` notes breach `CONTEXT_COMPACTOR_CHAR_LIMIT = 2500`, rewriting `history[0]` and busting Ollama's KV cache on every tool turn. Launch log also prints after completion. |
| **Tool routing & search regressions** | 12 `weather` MCP tools ignored 3/3 times; `duckduckgo_search` burned `3.5–5.5 s` across 9 engines (`403`/`429` responses) | Location check duplicated `New Delhi, India` (`'current weather New Delhi India in New Delhi, India'`). Past-tense meta-question `"What did you search, by the way?"` re-triggered a redundant search. |
| **SentenceGate wait** | `0.63–0.70 s` on 6 of 8 unpunctuated turns vs `0.25 s` on punctuated turns | Directly validates Tier 2 item `2.2`. |
| **Missing benchmark artifacts** | No `logs/benchmark.log` or `logs/benchmarks.jsonl` | Run did not pass `--benchmark`. |

### Live Tier 1.5 Validation Audit (`logs/voicechat.log` & `logs/benchmarks.jsonl`, 2026-12-31 16:18–16:26, 17 turns)

- **Verified wins:**
  - **Turn 1 TTFT:** Dropped from `49.1 s` → `0.373 s` (`_warm_up()` completed in `0.4 s`).
  - **Filler PCM cache:** Cached filler playback dropped from `~0.9 s` → `0.0001 s` (Turns 6 & 7); cold miss (Turn 9) ran asynchronously with `4 ms` tool start.
  - **Basic conversation averages (14 turns):** E2E `1.136 s`, TTFT `0.432 s`, LLM full `0.863 s`, TTS first `0.687 s`.
  - **Zero regressions:** Zero compactor churn across 17 turns, zero redundant meta-question search (Turn 10), zero duplicate location strings, and parallel MCP discovery (`4 ms` spread between `time` and `weather`).
- **Newly surfaced faults (now tracked in Tier 2):**
  - **User sentence breaking & double LLM turns:** Trailing comma (`"...next word of a text,"` + `"Let the model guess it."` `26 ms` later), dangling contraction (`"That's"`), and `0.25 s` quick-fire split (`"what's the riddle?"` + `"is."` `209 ms` later) caused overlapping double LLM turns and dropped/concatenated replies.
  - **Assistant choppy TTS splitting:** `ClauseChunker` split bare `and`/`but`/`so` mid-phrase (`"exciting | and mystical"`, `"cold | and frosty"`, `"to you | and yours"`).
  - **UI & benchmark turn desync (`benchmarks.jsonl` Turns #4, #12–#16):** `on_playback_completed()` read `self._history[-2]` instead of the active turn, shifting `user_text`, zeroing `speech_duration`, wiping filler onset time on `on_generation_started()`, leaving `filler_emotion`/`filler_category` empty, and marking 0-result DDG searches as `status=SUCCESS`.
  - **Weather MCP chain unusable (0/3 weather turns):** `chuk-mcp-open-meteo`'s `get_weather_forecast` requires `latitude`/`longitude` (needs `geocode_location` + 2-round tool loop), `select_relevant_tools()` excluded `geocode_location` and missed `"temperature"`, and DDG returned 0 results in `4.47–5.44 s` (retrying already-tried engines in `auto` + future date `2026-12-31`).
  - **ASR silence hallucinations:** Continuous un-gated audio caused Moonshine hallucination (`"P.S. 329 words. God bless you. Thank you."`).
  - **Cold startup still `72 s`:** `55.3 s` Pocket TTS load on `/mnt/d/` DrvFs + `7.8 s` MCP discovery still sequential with TTS load.

### Post-2.2/2.4 Live Benchmark (`logs/benchmarks.jsonl`, 2026-12-31 16:43–16:46, 6 turns)

- **Avg Sentence Gate Wait:** `0.39 s` (`-0.01 s` vs `0.40 s` target)
- **Avg LLM TTFT:** `0.30 s` (`-53%` vs `0.64 s` baseline)
- **Avg LLM Full Reply:** `0.71 s` (`-35%` vs `1.10 s` baseline)
- **Avg TTS First Speech:** `0.65 s` (`-32%` vs `0.95 s` baseline)
- **Avg E2E Latency:** `1.04 s` (best turn **`0.76 s`**, Turn 1 **`1.27 s`**)
- **Quality & pairing:** Zero mid-phrase bare `and`/`but` TTS splits and clean 1:1 turn pairing on Turns 1–5; residual Turn 6 edge case where speech arrived `359 ms` after LLM completed while TTS playback was still active (barge-in disabled).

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
- **Live audit note (2026-12-31):** Unit tests pass, but live logs exposed a synchronous cold-miss regression (`+0.75–1.03 s` *before* `execute_tool()` starts) because `prewarm_cache()` / `cache_dir` were unwired and misses run `tts.synthesize_direct()` synchronously on the LLM thread. Tracked for remediation in **Tier 1.5 (`1.5`)**.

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

## 4. Tier 1.5 — Live Validation Remediation (Blocking Before Tier 2)

> Concrete regressions and inconsistencies surfaced by the 2026-12-31 live CLI runs (`logs/voicechat.log`). Resolve and re-verify live before starting Tier 2.

### - [x] 1.5 Non-Blocking Filler PCM Cache + Persistent Disk Cache + Startup Pre-Warm (Fixes `1.2` Regression)
- **Files:** `services/tools/src/phrases.py`, `services/pipeline.py`, `services/conversation/cli.py`, `constants.py`
- **Problem:** `play_filler()` runs `tts.synthesize_direct()` synchronously on cache miss before `tool_manager.execute_tool()`, turning overlapped filler synthesis into a serial `0.75–1.03 s` stall on every cold phrase. Neither `cli.py` nor `UnifiedPipeline` sets `cache_dir` or calls `prewarm_cache()`.
- **Design:**
  - On cache miss, never block the caller/tool thread: dispatch synthesis + `play_pcm` + cache populate on a background worker (or fall back to async `tts.speak()` while populating the cache asynchronously) so `execute_tool()` starts at `t = 0`.
  - Configure a default persistent `cache_dir` (env-overridable, e.g. `.cache/filler_phrases`) and kick off non-blocking background `prewarm_cache()` after `tts.start()` in `cli.py` and `UnifiedPipeline`.
- **TDD tests (`tests/test_tools.py`):**
  - `play_filler()` returns immediately without waiting for slow `synthesize_direct()` on cache miss, populates the cache for subsequent hits, and plays instantaneously on cache hit.
  - `UnifiedPipeline` wires `cache_dir` and triggers background pre-warm.
- **Expected gain:** Eliminates the `0.75–1.03 s` synchronous pre-tool stall on cold misses and ensures warm disk cache hits across restarts.

### - [x] 1.6 Fix First-Turn Cold Stall (49s) & LLM Timeout/Error Recovery (`PROCESSING` Hang)
- **Files:** `services/llm/src/llm_provider.py`, `services/llm/src/llm_service.py`, `services/conversation/src/manager.py`, `services/conversation/src/ui.py`
- **Problem:** `_warm_up()` sends `messages: []` without `think: False` or the static system prefix, leaving Turn 1 to stall for `49.1 s` or hit the `60 s` `httpx.ReadTimeout`. When `LLMProvider.generate()` raises `LLMProviderError`, `LLMService._process_generation_queue()` logs and drops it without notifying listeners, leaving `ConversationUI` stuck in `PROCESSING` and `ConversationManager._pending_generation = True`.
- **Design:**
  - Update `_warm_up()` to send the exact `_build_default_system_prompt()` prefix with `think: False`, `stream: False`, `num_predict: 1`, and matching `options` (`num_ctx`) so Ollama loads the model and prefills the static KV-cache prefix before Turn 1.
  - Add an `on_generation_error(error: str)` hook on `LLMListener` / `LLMService` (default no-op for backward compatibility), implemented in `ConversationManager` (clears `_pending_generation`, resets chunker) and `ConversationUI` (clears `_is_generating`, resets status `PROCESSING` → `READY`).
- **TDD tests (`tests/test_llm_service.py`, `tests/test_cli_ui.py`, `tests/test_pipeline_optimizations.py`):**
  - `_warm_up()` payload includes `think: False` and the static system prefix.
  - `LLMProviderError` notifies listeners and resets `ConversationManager._pending_generation` and `ConversationUI.status` to `"READY"`.
- **Expected gain:** Eliminates the `49 s` Turn 1 cold stall and prevents permanent `PROCESSING` hangs on LLM errors/timeouts.

### - [x] 1.7 Fix Context Compactor Churn & KV-Cache Invalidation
- **Files:** `services/conversation/src/compactor.py`, `services/conversation/src/manager.py`, `services/llm/src/llm_provider.py`, `constants.py`
- **Problem:** 500-char `(Tool context: ...)` notes appended to assistant history breach `CONTEXT_COMPACTOR_CHAR_LIMIT = 2500` on every tool turn, triggering compaction back-to-back (`14→5` then `7→5` one turn later) and rewriting `history[0]` each time (invalidating Ollama's KV cache). Also, `compact_async()` logs `"Launched..."` after `thread.start()`, printing out of order when heuristic compaction finishes in `<1 ms`.
- **Design:**
  - Cap persisted `_tool_notes` excerpts concisely (e.g. `≤150` chars: tool name + key outcome) and/or raise `CONTEXT_COMPACTOR_CHAR_LIMIT` (e.g. `4000–6000`).
  - Require a minimum non-system message delta beyond `preserve_count` (e.g. at least 2 full turns / 4 messages above `preserve_count`) so compaction cannot refire on the very next turn.
  - Log `"Launched background context compactor..."` *before* `thread.start()`.
- **TDD tests (`tests/test_compactor.py`, `tests/test_pipeline_optimizations.py`):**
  - Compaction does not refire one turn after compacting tool-heavy history.
  - Launch log entry precedes completion callback.
- **Expected gain:** Eliminates consecutive-turn KV-cache busts and reduces unnecessary prompt re-prefills.

### - [x] 1.8 Fix Tool Routing, Follow-Up Tool Selection, Meta-Question Guard, & Search Cleanup/Latency
- **Files:** `services/llm/src/llm_provider.py`, `services/tools/src/search.py`, `services/tools/src/manager.py`
- **Problem:**
  1. `select_relevant_tools()` only inspects `last_user_text`, dropping all 12 `weather` MCP tools on short follow-ups (`"Yeah, do that, please."`, `"Yeah please do that"`).
  2. Even on `"can you check the weather"`, `qwen3.5:4b` ignored the `weather` MCP tools and used `duckduckgo_search` (likely because `chuk-mcp-open-meteo` expects lat/lon or multi-step geocoding without clear prompt/schema guidance).
  3. Past-tense meta-questions (`"What did you search, by the way?"`) match `\bsearch\b` in `TOOL_RELATED_INTENT_PATTERN` and re-execute the search.
  4. `DuckDuckGoSearch.search()` duplicates `USER_LOCATION` when commas differ (`"New Delhi, India"` vs `"New Delhi India"` → `"current weather New Delhi India in New Delhi, India"`).
  5. `ddgs` fans out across 9 engines (hitting `403`/`429` responses), taking `3.5–5.5 s`.
- **Design:**
  - Pass prior turn context into `select_relevant_tools()` when the latest user turn is a short follow-up/affirmation (`≤5` words or affirmation match).
  - Add a meta-question guard in `has_tool_intent()` so past-tense queries about prior tool calls (`"what did you search/check/look up"`) do not re-trigger tool intent.
  - Normalize punctuation/tokens when checking whether `USER_LOCATION` is already present in `search.py` before appending `in {USER_LOCATION}`.
  - Inspect `chuk-mcp-open-meteo` tool names/descriptions so weather queries reliably route to MCP (or filter/guide multi-step coordinate tools) and constrain `ddgs` backend/timeout to avoid `4–6 s` multi-engine retries.
- **TDD tests (`tests/test_llm_service.py`, `tests/test_tools.py`):**
  - Follow-up affirmations preserve relevant MCP tools from the prior turn.
  - `"What did you search, by the way?"` does not trigger tool intent.
  - `"current weather New Delhi India"` does not duplicate `"in New Delhi, India"`.
- **Expected gain:** Reliable MCP tool usage, zero redundant meta-question searches, and faster web fallback queries.

### - [x] 1.9 Cold Startup Speedup (Parallel MCP Discovery & WSL2 Cache Path)
- **Files:** `services/tools/src/manager.py`, `services/conversation/cli.py`, `constants.py`
- **Problem:** Startup took `78 s` (`59.7 s` Pocket TTS load on `/mnt/d/` DrvFs + `9.2 s` sequential MCP discovery).
- **Design:**
  - Discover configured MCP servers concurrently (`ThreadPoolExecutor`) and overlap MCP discovery with TTS model loading (or start MCP discovery on a background thread during startup).
  - Document/support setting `VOICECHAT_POCKET_TTS_CACHE_DIR` to a Linux-native path (e.g. `~/.cache/waffle-audio/pocket-tts`) on WSL2 to eliminate the NTFS DrvFs load penalty.
- **TDD tests (`tests/test_tools.py`):**
  - Concurrent MCP discovery preserves deterministic tool registration and error isolation.
- **Expected gain:** Cuts MCP discovery to `max(server)` latency and drastically reduces Pocket TTS cold load on WSL2.

---

## 5. Tier 2 — High Impact, Tuning & Live Benchmarking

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
- **Live log evidence (16:18–16:26):** Continuous un-gated audio produced Moonshine silence hallucinations (`"P.S. 329 words. God bless you. Thank you."`), and `0.5 s` update lag contributed to late trailing fragments (`"is."` at `209 ms`, `"Let the model guess it."` at `26 ms`).
- **Expected gain:** `~150–300 ms` faster STT finalization + significant idle CPU reduction.

### - [x] 2.2 Fix Sentence Breaking: SentenceGate (Trailing Commas, Dangling Contractions, VAD Fusion, Turn Coalescing) + Progressive `ClauseChunker` Schedule
- **Files:** `services/conversation/src/sentence_gate.py`, `services/conversation/src/manager.py`, `services/pipeline.py`, `constants.py`
- **Problem:**
  - `SentenceGate` stacks a `0.25–0.75 s` timer after STT already waited to finalize; short unpunctuated replies (`"Yes"`, `"Hello"`) score `0.20` and wait the full delay.
  - `_completeness_score()` fails to penalize trailing `,` / `;` / `:` and strips apostrophes so dangling contractions (`"That's"` → `"thats"`) miss `_DANGLING_WORDS`.
  - Overlapping continuation fragments arriving milliseconds after firing trigger a second LLM turn (double replies / silently dropped second turn).
  - `ClauseChunker` has no max-word fallback for unpunctuated openers and keeps splitting chunks 2+ at bare `and`/`but`/`so` after only 5 words (`"exciting | and mystical"`, `"cold | and frosty"`, `"to you | and yours"`).
- **Design:**
  - Penalize trailing `,` / `;` / `:` and add dangling contractions (`that's`, `it's`, `i'm`, `we're`, `don't`, `let's`, `there's`, `what's`) in `_completeness_score()` so mid-sentence fragments never fire early.
  - Coalesce or supersede/cancel overlapping turns cleanly in `ConversationManager` when a continuation fragment arrives while an in-flight turn is still generating (preventing double LLM replies and dropped second turns).
  - Add a configurable turn `eagerness` setting, wire `VADService.on_speech_ended` into `SentenceGate`, and recognize complete short replies (`"Yes"`, `"No"`, `"Hello"`, `"Stop"`, etc.) so finalized turns can fast-fire without double-waiting.
  - Implement a progressive `chunk_length_schedule` in `ClauseChunker`: aggressive chunk 1 (`3–6` words, with a hard word-cap fallback around `~7–8` words if no punctuation arrives, without bare `and`/`or` splitting through compound phrases), then wider chunks 2+ (`12–20` words or full sentence boundaries `.!?`) for smoother prosody and fewer TTS calls.
- **TDD tests (`tests/test_pipeline_optimizations.py`):**
  - Trailing commas and dangling contractions (`"That's"`, `"it's"`) hold the gate instead of firing early.
  - Continuation fragment arriving during an in-flight turn coalesces/supersedes cleanly without double replies or dropped second turns.
  - VAD end-of-speech accelerates complete and short affirmative utterances without cutting off dangling words; `eagerness` adjusts delay behavior deterministically.
  - `ClauseChunker` forces chunk 1 at the word cap without punctuation, avoids bare `and`/`or` mid-phrase splits, and widens subsequent chunk thresholds.
- **Live log evidence (2026-12-31):** 6 of 8 unpunctuated turns waited `0.63–0.70 s` before firing vs `0.25 s` on punctuated turns; Turns #4 (`"is."` at `209 ms`), #15 (`"That's"`), and #16 (comma split + `"Let the model guess it."` at `26 ms`) triggered broken/overlapping turns; bare `and`/`but` splits chopped assistant TTS across turns.
- **Expected gain:** `~150–500 ms` faster turn-taking, zero mid-sentence breaks or double turns, and smoother prosody.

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

### - [x] 2.4 Fix `ConversationUI` Turn Desync & Tool-Turn Benchmark Metrics
- **Files:** `services/conversation/src/ui.py`, `services/conversation/src/benchmark.py`, `services/llm/src/llm_provider.py`, `services/llm/src/llm_service.py`
- **Problem:** `on_playback_completed()` indexes `self._history[-2]["text"]` (shifting `user_text` whenever turns overlap), wipes `_t_speech_start`/`_t_speech_end` for an incoming next turn, resets `_t_playback_start` in `on_generation_started()` (discarding cached filler onset), leaves `filler_emotion`/`filler_category` blank, and records `"No search results found"` as `status=SUCCESS`.
- **Design:**
  - Bind `user_text`, speech/gate timestamps, and tool/filler metadata to an explicit active turn state object captured in `on_user_turn()` (instead of `self._history[-2]`).
  - Track filler onset separately from answer onset, and propagate `filler_emotion` / `filler_category`.
  - Classify `"no search results found"` as `NO_RESULTS` (not `SUCCESS`).
- **TDD tests (`tests/test_cli_ui.py`, `tests/test_benchmark_logging.py`):**
  - Overlapping user turn during playback still pairs the completing audio with its original `user_text`.
  - Tool turn preserves filler onset plus `filler_emotion`/`filler_category`.
  - 0-result search logs `status="NO_RESULTS"`.
- **Expected gain:** Accurate 1:1 turn pairing and trustworthy benchmark metrics in `logs/benchmarks.jsonl`.

### - [ ] 2.5 Multi-Step MCP Weather Chain (`geocode_location` → `get_weather_forecast`) + Smarter DDG Fallback
- **Files:** `services/llm/src/llm_provider.py`, `services/tools/src/search.py`, `services/tools/src/manager.py`
- **Problem:** `chuk-mcp-open-meteo` needs `geocode_location` → `get_weather_forecast` (2 steps), but `_execute_tools_and_stream_reply()` only executes 1 tool round and `select_relevant_tools()` omits `geocode_location` and misses `"temperature"`/`"rain"`/`"cold"`. Meanwhile DDG fallback retries already-tried engines (`startpage`, `yahoo`, `duckduckgo`) under `auto`, burning `4.5–5.4 s` for 0 results.
- **Design:**
  - Support bounded multi-round tool calling (`max_tool_rounds=2`) in `LLMProvider`.
  - Expand `select_relevant_tools()` with weather/location synonym mapping so `geocode_location` + `get_weather_forecast` are co-selected for weather/temperature/rain queries (or inject/cache `USER_LOCATION` coordinates).
  - Deduplicate engines on DDG fallback (do not re-hit already-failed engines) and avoid forcing stale/future dates into `"current"` weather queries.
- **TDD tests (`tests/test_llm_service.py`, `tests/test_tools.py`):**
  - Verify 2-round tool chaining (`geocode_location` → `get_weather_forecast` → final spoken reply).
  - Verify `"check the temperature"` selects both `get_weather_forecast` and `geocode_location`.
  - Verify DDG fallback does not re-query already-attempted backends.
- **Expected gain:** Reliable live MCP weather answers and elimination of `4.5–5.4 s` 0-result DDG fallback stalls.

### - [ ] 2.6 Overlapped Startup (MCP Discovery Parallel With TTS Load) + WSL2 Cache Path
- **Files:** `services/conversation/cli.py`, `services/pipeline.py`
- **Problem:** Cold startup still takes `72 s` (`55.3 s` Pocket TTS load on `/mnt/d/` DrvFs + `7.8 s` MCP discovery running sequentially before TTS load).
- **Design:**
  - Overlap MCP server discovery (`tool_manager.initialize()`) on a background thread during TTS model loading (joining before `llm.start()` or ready state).
  - Recommend setting `VOICECHAT_POCKET_TTS_CACHE_DIR=~/.cache/waffle-audio/pocket-tts` in `.env` on WSL2.
- **TDD tests (`tests/test_tools.py` or `tests/test_pipeline_optimizations.py`):**
  - Verify startup overlaps initialization safely and exposes all discovered tools before the first turn.
- **Expected gain:** Eliminates sequential MCP discovery time from startup and cuts WSL2 Pocket TTS cold load sharply.

---

## 6. Tier 3 — WebRTC & Stretch Optimizations (Deferred Until Tiers 1–2 Benchmarked)

### - [ ] 3.1 WebRTC Resampling Offload & Frame Batching
- **Files:** `services/api/webrtc_handler.py`
- **Design:** Move 48 kHz resampling in `TTSOutputTrack.on_audio_chunk()` off the TTS worker thread (dedicated queue/worker) and reduce per-20 ms-frame `asyncio.to_thread()` dispatch overhead in `_receive_browser_audio()`.
- **TDD tests:** `tests/test_api_service.py`.

### - [ ] 3.2 Speculative Ollama Prompt Prefill on Stable STT Partials
- **Files:** `services/conversation/src/manager.py`, `services/llm/src/llm_provider.py`
- **Design:** Revisit only after Tiers 1–2 are benchmarked. Evaluate whether a single local GPU Ollama instance benefits from early prefill on stable partials or suffers from abort/KV-cache contention.

---

## 7. Parallel & Sequenced Execution Plan

| Wave | Mode | Track | Items | Primary Files |
| :--- | :--- | :--- | :--- | :--- |
| **Wave 1** | Parallel | Track A | `1.1`, `1.3` | `services/llm/src/llm_provider.py`, `tests/test_llm_service.py` |
| **Wave 1** | Parallel | Track B | `1.2` | `services/tools/src/phrases.py`, `tests/test_tools.py` *(audio hook integrated cleanly)* |
| **Wave 1** | Parallel | Track C | `1.4` | `services/conversation/src/manager.py`, `tests/test_pipeline_optimizations.py` |
| **Wave 1.5** | Parallel | Track A | `1.5` | `services/tools/src/phrases.py`, `services/pipeline.py`, `services/conversation/cli.py`, `tests/test_tools.py` |
| **Wave 1.5** | Parallel | Track B | `1.6` | `services/llm/src/llm_provider.py`, `services/llm/src/llm_service.py`, `services/conversation/src/manager.py`, `services/conversation/src/ui.py`, `tests/test_llm_service.py`, `tests/test_cli_ui.py` |
| **Wave 1.5** | Parallel | Track C | `1.7` | `services/conversation/src/compactor.py`, `tests/test_compactor.py` *(`manager.py` note cap serialized with Track B)* |
| **Wave 1.5** | Mixed | Track D | `1.8`, `1.9` | Parallel: `services/tools/src/search.py`, `services/tools/src/manager.py`, `tests/test_tools.py`; Sequenced after Track B: `services/llm/src/llm_provider.py`, `tests/test_llm_service.py` |
| **Wave 2** | Parallel | Track E | `2.1` | `services/stt/src/stt_service.py`, `services/pipeline.py`, `tests/test_stt_service.py` |
| **Wave 2** | Parallel | Track F | `2.3` | `services/audio/src/audio_player.py`, `services/tts/src/kokoro_tts_service.py`, `tests/test_audio_player.py`, `tests/test_tts_services.py` |
| **Wave 2** | Parallel | Track G | `2.4` | `services/conversation/src/ui.py`, `services/conversation/src/benchmark.py`, `services/llm/src/llm_service.py`, `tests/test_cli_ui.py`, `tests/test_benchmark_logging.py` *(filler metadata hook sequenced with Track I on `llm_provider.py`)* |
| **Wave 2** | Parallel | Track H | `2.2` | `services/conversation/src/sentence_gate.py`, `services/conversation/src/manager.py`, `tests/test_pipeline_optimizations.py` |
| **Wave 3** | Sequenced | Track I | `2.5` | `services/llm/src/llm_provider.py`, `services/tools/src/search.py`, `services/tools/src/manager.py`, `tests/test_llm_service.py`, `tests/test_tools.py` |
| **Wave 3** | Sequenced | Track J | `2.6` + `2.1`/`2.2` wire-up | `services/conversation/cli.py`, `services/pipeline.py`, `services/audio/src/audio_player.py` |
| **Wave 4** | Optional | Tier 3 | `3.1`, eval `3.2` | `services/api/webrtc_handler.py`, `tests/test_api_service.py` |

*(Note: Serialize edits to shared files—in Wave 1.5 keep `services/llm/src/llm_provider.py` and `services/conversation/src/manager.py` ordered across Tracks B → C/D; in Waves 2–3 serialize `services/llm/src/llm_provider.py` across Track G → Track I, `services/pipeline.py` across Track E → Track J, and `services/audio/src/audio_player.py` across Track F → Track J.)*

---

## 8. Verification & Benchmarking Criteria

- **Deterministic test suite:** `PYTHONPATH=. uv run pytest tests/` passes all existing and new TDD tests.
- **Wave 1.5 remediation checks:**
  - Zero synchronous pre-tool filler stall on cold miss (`execute_tool()` starts immediately without blocking on `synthesize_direct()`).
  - Turn 1 warm TTFT with no `49 s` cold stall after `_warm_up()`.
  - Clean `PROCESSING` → `READY` UI and `_pending_generation` recovery on simulated LLM timeout/error.
  - Zero back-to-back context compaction churn across consecutive tool turns.
  - No duplicated location tokens in search queries and no redundant search on past-tense meta-questions.
- **Tier 2 live checks (`2.1`–`2.6`):**
  - `2.2`: Zero mid-sentence trailing-comma/dangling-contraction splits, zero overlapping double LLM turns, and zero bare `and`/`or` mid-phrase splits in assistant TTS logs.
  - `2.4`: Exact 1:1 `user_text` ↔ `assistant_text` turn pairing in `logs/benchmarks.jsonl`, preserved filler onset + emotion/category, and `status="NO_RESULTS"` for empty searches.
  - `2.5`: Working 2-step MCP weather lookup (`geocode_location` → `get_weather_forecast`) with no duplicate-engine DDG retries.
- **Live latency profiling:** Run `./run.sh --verbose --benchmark` (required to generate `logs/benchmark.log` and `logs/benchmarks.jsonl`) and compare `logs/benchmarks.jsonl` against the baseline in Section 1 for:
  - LLM TTFT (including Turn 1, turns crossing a minute boundary, and mode switches)
  - Filler phrase onset latency and absence of TTS lock blocking
  - STT finalization reliability with bounded VAD silence gating
  - Conversational turn E2E latency and barge-in stop latency
  - `VOICECHAT_TTS_QUANTIZE=true` vs `false` trade-off (speed vs voice quality)
