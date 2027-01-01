# Latency Profiling & Performance Benchmarks

Waffle Audio is designed and profiled to achieve human-like, real-time conversational latencies on consumer hardware.

---

## 1. Measured Live Session Benchmarks

Measurements recorded directly from live two-turn user interaction on the standard local stack:
- **Speech Recognition**: Moonshine STT (local ONNX)
- **Language Model**: Ollama `qwen3.5:4b`
- **Text-to-Speech**: Pocket TTS (`anna` voice)
- **Audio Pipeline**: Unified in-process async event loop with raw NumPy array buffers

### End-to-End Latency (End of User Speech -> Assistant First Audio):

| Mode / Turn Type | Baseline | Initial Target | Measured Live | Improvement vs Baseline |
|---|---|---|---|---|
| **Conversational Fast Path** (Short turn) | 3.30 s | 1.60 s | **0.76 s** | **~77% faster (sub-second!)** |
| **Average Warm Turn** (Multi-sentence) | 3.30 s | 2.10 s | **1.04 s** | **~68% faster** |
| **First Turn (Warm-Up Prefilled)** | 15.00 s | 6.80 s | **1.27 s** | **~92% faster (TTFT 0.34 s)** |

---

## 2. Stage-by-Stage Turn Breakdown

Detailed pipeline profiling output from `./run.sh --verbose --benchmark` (`2026-12-31 16:43–16:46`):

| Pipeline Stage | Turn 1 ("Hey, what's up?") | Turn 3 ("Not really, but thanks for asking.") | Target Reference | Delta vs Target |
|---|---|---|---|---|
| **1. Sentence Gate** | 0.25 s | 0.25 s | 0.40 s | **-0.15 s (Faster!)** |
| **2. LLM Time To First Token (TTFT)** | 0.34 s | 0.34 s | 0.45 s | **-0.11 s (Faster!)** |
| **3. LLM Full Response** | 0.76 s | 0.67 s | 1.47 s | **-0.71 s to -0.80 s (Faster!)** |
| **4. TTS Time To First Audio (TTFB)** | 1.02 s | 0.51 s | 1.82 s | **-0.80 s to -1.31 s (Faster!)** |
| **★ 5. Total End-to-End Latency** | **1.27 s** | **0.76 s** | **2.10 s** | **-0.83 s to -1.34 s (Sub-Second! ✓)** |

---

## 3. Cumulative Session Averages (2026-12-31 Live Runs)

Recorded from `logs/benchmarks.jsonl`:

### A. Basic Voice Conversation (6 Turns, `16:43–16:46` post-Tier 1.5 / 2.2 / 2.4):
- **Sentence Gate Wait**: `0.39 s` (Target: 0.40s | Delta: -0.01s, Faster! ✓)
- **LLM First Token (TTFT)**: `0.30 s` (Target: 0.45s | Delta: -0.15s, Faster! ✓)
- **LLM Full Reply**: `0.71 s` (Target: 1.47s | Delta: -0.76s, Faster! ✓)
- **TTS First Audio (TTFB)**: `0.65 s` (Target: 1.82s | Delta: -1.17s, Faster! ✓)
- **End-to-End Latency (E2E)**: `1.04 s` (Target: 2.10s | Delta: -1.06s, Faster! ✓)
- **Average Total Turn Duration**: `13.75 s`

### B. Tool Calling & Real-Time Search (3 Turns, `16:18–16:26`):
- **Intent Analysis**: `<25 ms`
- **Cached Filler Dispatch**: `0.0001 s (0.1 ms)` on cache hit (vs `~0.50 s` uncached; cold miss runs async)
- **Fast-Backend DuckDuckGo Search**: `1.98 s` on successful query (0-result future-dated/weather queries averaged `3.96 s` overall; tracked in `plan.md` item `2.5`)
- **Follow-Up LLM TTFT**: `0.39 s`
- **Follow-Up LLM Full**: `0.86 s`


## 4. Real-Time Profiling in the CLI

To view stage-by-stage latency breakdowns live in your terminal as you speak, pass the `--verbose` flag:

```bash
./run.sh --verbose
```

To enable structured JSONL logging of all turn metrics and session summaries:

```bash
./run.sh --verbose --benchmark
```

Structured benchmark logs are written directly to:
- `logs/benchmarks.jsonl` (per-turn structured JSON entries)
- `logs/benchmark.log` (human-readable formatting)

---

## 5. Architectural Optimizations Behind the Speed

1. **Clause-Gated Fast Path**: Rather than waiting for full sentences, `ClauseChunker` splits streaming LLM tokens on clause boundaries. The very first chunk requires only ~3–4 words, dispatching TTS synthesis in <200 ms TTFB.
2. **Unified In-Process Event Loop**: Eliminates TCP network serialization and JSON marshaling latency between VAD, STT, LLM, and TTS services by passing raw NumPy arrays in memory.
3. **Capped Ollama Context (`OLLAMA_NUM_CTX=4096`)**: Prevents the context window from growing into CPU system RAM, keeping model weights and KV-cache 100% inside GPU VRAM.
4. **Ollama Keep-Alive (`OLLAMA_KEEP_ALIVE=30m`)**: Keeps the LLM loaded in memory across turns, completely avoiding cold-load delays.
5. **Acoustic Echo Cancellation (NLMS)**: Removes speaker feedback so the assistant never interrupts itself or loops back audio.
6. **SIMD Audio Resampling**: Uses `soxr` / `scipy.signal.resample_poly` polyphase FIR filters for polyphase downsampling with near-zero CPU overhead.

---

## 6. Unit Test Verification

Benchmark logging calculations and pipeline latency optimizations are tested in:
- `tests/test_benchmark_logging.py`: Metrics tracking, JSONL file appending, immediate flush, turn metrics calculation.
- `tests/test_pipeline_optimizations.py`: `ClauseChunker` fast-path early dispatch and latency threshold validation.

```bash
PYTHONPATH=. uv run pytest tests/test_benchmark_logging.py tests/test_pipeline_optimizations.py
```
