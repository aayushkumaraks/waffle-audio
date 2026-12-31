"""Rich-based terminal UI for Waffle Audio CLI with synchronized playback and latency benchmarking."""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Literal

from rich.align import Align
from rich.console import Console
from rich.layout import Layout
from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from services.audio.src import AudioPlaybackListener
from services.llm.src import LLMListener
from services.stt.src import STTListener
from .benchmark import (
    BenchmarkTracker,
    README_TARGET_E2E,
    README_TARGET_FIRST_TOKEN,
    README_TARGET_GATE,
    README_TARGET_LLM_FULL,
    README_TARGET_TTS_FIRST,
    get_benchmark_tracker,
)

StatusType = Literal["READY", "LISTENING", "PROCESSING"]


def _format_diff(observed: float, target: float) -> str:
    diff = observed - target
    if diff <= 0.05:
        return f"[bold green]{diff:+.2f}s (Faster! ✓)[/bold green]"
    elif diff <= 0.35:
        return f"[green]{diff:+.2f}s (On Target)[/green]"
    else:
        return f"[yellow]{diff:+.2f}s (Slower)[/yellow]"


class ConversationUI(STTListener, LLMListener, AudioPlaybackListener):
    """Thread-safe UI controller and renderer for the terminal voice interface."""

    def __init__(
        self,
        verbose: bool = False,
        trigger_mode: bool = False,
        assistant_name: str = "Waffle",
        benchmark_tracker: BenchmarkTracker | None = None,
        benchmark_enabled: bool | None = None,
    ) -> None:
        self._verbose = verbose
        self._trigger_mode = trigger_mode
        self._assistant_name = assistant_name.strip() if assistant_name else "Waffle"
        if benchmark_tracker is not None:
            self._benchmark_tracker = benchmark_tracker
            if benchmark_enabled is not None:
                self._benchmark_tracker.enabled = bool(benchmark_enabled)
        else:
            self._benchmark_tracker = get_benchmark_tracker(enabled=benchmark_enabled)
        self._lock = threading.Lock()
        self._status: StatusType = "READY"
        self._history: deque[dict[str, str]] = deque(maxlen=200)
        self._current_user: str = ""
        self._current_assistant: str = ""
        self._pending_user_turn: str = ""
        self._user_fragments: list[str] = []
        self._llm_generated_text: str = ""
        self._is_generating: bool = False
        self._active_tool: str | None = None
        self._active_tools: dict[str, tuple[dict, float]] = {}
        self._active_phrase: str | None = None

        # Latency tracking timestamps
        self._t_speech_start: float | None = None
        self._t_speech_end: float | None = None
        self._t_gate_fired: float | None = None
        self._t_first_token: float | None = None
        self._t_llm_done: float | None = None
        self._t_playback_start: float | None = None
        self._t_playback_end: float | None = None

        # Explicit active-turn snapshot prevents overlapping STT from shifting metrics
        self._active_turn_user_text: str = ""
        self._active_turn_speech_start: float | None = None
        self._active_turn_speech_end: float | None = None
        self._active_turn_gate_fired: float | None = None
        self._active_turn_first_token: float | None = None
        self._active_turn_llm_done: float | None = None
        self._active_turn_filler_playback_start: float | None = None
        self._active_turn_answer_playback_start: float | None = None
        self._active_turn_has_tools: bool = False
        self._active_turn_tool_decision_dur: float | None = None

        self._latest_benchmark: dict | None = None
        self._benchmarks: deque[dict] = deque(maxlen=200)

        # ASCII animation frames
        self._wave_frames = [
            " ▂▃▅▆▇▆▅▃ ",
            "▃▅▆▇█▇▆▅▃ ",
            "▅▆▇███▇▆▅ ",
            "▇███▓▒░▒▓█",
            "▅▆▇███▇▆▅ ",
            "▃▅▆▇█▇▆▅▃ ",
            " ▂▃▅▆▇▆▅▃ ",
            "  ▂▃▄▅▄▃▂ ",
        ]
        self._spinner_frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

    # ------------------------------------------------------------------
    # State inspection & mutation (Thread-safe)
    # ------------------------------------------------------------------

    @property
    def status(self) -> StatusType:
        with self._lock:
            return self._status

    def set_status(self, status: StatusType) -> None:
        with self._lock:
            self._status = status

    @property
    def is_generating(self) -> bool:
        with self._lock:
            return self._is_generating

    @property
    def history(self) -> list[dict[str, str]]:
        with self._lock:
            return list(self._history)

    @property
    def benchmarks(self) -> list[dict]:
        with self._lock:
            return list(self._benchmarks)

    @property
    def latest_benchmark(self) -> dict | None:
        with self._lock:
            return self._latest_benchmark.copy() if self._latest_benchmark else None

    @property
    def benchmark_tracker(self) -> BenchmarkTracker:
        return self._benchmark_tracker

    def sync_audio_playback(self, is_playing: bool) -> None:
        """Called by the main loop to reconcile status when audio is playing or done."""
        with self._lock:
            if is_playing or self._is_generating:
                if self._status != "LISTENING":
                    self._status = "PROCESSING"
            elif self._status == "PROCESSING":
                self._status = "READY"

    # ------------------------------------------------------------------
    # STT Listener callbacks
    # ------------------------------------------------------------------

    def on_transcript_started(self, text: str) -> None:
        with self._lock:
            if self._status == "READY":
                self._user_fragments.clear()
                self._pending_user_turn = ""
            self._status = "LISTENING"
            prefix = " ".join(self._user_fragments)
            clean_text = text.strip()
            self._current_user = f"{prefix} {clean_text}".strip() if prefix else clean_text
            if self._t_speech_start is None:
                self._t_speech_start = time.perf_counter()

    def on_transcript_updated(self, text: str) -> None:
        with self._lock:
            self._status = "LISTENING"
            prefix = " ".join(self._user_fragments)
            clean_text = text.strip()
            self._current_user = f"{prefix} {clean_text}".strip() if prefix else clean_text

    def on_transcript_completed(self, text: str) -> None:
        clean_text = text.strip()
        with self._lock:
            if clean_text:
                self._user_fragments.append(clean_text)
                self._current_user = " ".join(self._user_fragments)
                self._pending_user_turn = self._current_user
                self._t_speech_end = time.perf_counter()

    def on_user_turn(self, text: str) -> None:
        """Called when SentenceGate triggers the finalized user utterance."""
        clean_text = text.strip()
        with self._lock:
            if clean_text:
                now = time.perf_counter()
                is_coalesced = (
                    self._is_generating
                    and bool(self._history)
                    and self._history[-1].get("role") == "user"
                )
                self._status = "PROCESSING"
                self._is_generating = True
                if is_coalesced:
                    self._history[-1]["text"] = clean_text
                    self._active_turn_user_text = clean_text
                else:
                    self._benchmark_tracker.clear_turn_tools()
                    self._history.append({"role": "user", "text": clean_text})
                    self._active_turn_user_text = clean_text
                    self._active_turn_speech_start = self._t_speech_start
                    self._active_turn_speech_end = self._t_speech_end
                    self._t_speech_start = None
                    self._t_speech_end = None
                    self._active_turn_has_tools = False
                    self._active_turn_tool_decision_dur = None
                    self._active_turn_filler_playback_start = None
                    self._active_turn_answer_playback_start = None
                    self._t_playback_start = None
                self._t_gate_fired = now
                self._active_turn_gate_fired = now
                self._active_turn_first_token = None
                self._active_turn_llm_done = None
                self._t_first_token = None
                self._t_llm_done = None
                self._pending_user_turn = ""
                self._user_fragments.clear()
                self._current_user = ""
                self._current_assistant = ""
                self._llm_generated_text = ""

    def on_user_turn_ignored(self, text: str) -> None:
        """Called when an utterance is ignored (e.g. trigger word missing in trigger mode)."""
        with self._lock:
            self._status = "READY"
            self._is_generating = False
            self._pending_user_turn = ""
            self._user_fragments.clear()
            self._current_user = ""
            self._current_assistant = ""
            self._t_speech_start = None
            self._t_speech_end = None

    # ------------------------------------------------------------------
    # LLM Listener callbacks
    # ------------------------------------------------------------------

    def on_generation_started(self) -> None:
        with self._lock:
            now = time.perf_counter()
            self._status = "PROCESSING"
            self._is_generating = True
            if self._t_gate_fired is None:
                self._t_gate_fired = now
            self._t_first_token = None
            self._t_llm_done = None
            self._active_turn_llm_done = None
            self._active_turn_answer_playback_start = None
            self._t_playback_end = None

            # Fallback if on_user_turn was not invoked (e.g. direct LLM test)
            final_user = (
                self._pending_user_turn.strip()
                or " ".join(self._user_fragments).strip()
                or self._current_user.strip()
            )
            if final_user and (not self._history or self._history[-1].get("text") != final_user):
                self._history.append({"role": "user", "text": final_user})
            if not self._active_turn_user_text:
                self._active_turn_user_text = final_user
                self._active_turn_speech_start = self._t_speech_start
                self._active_turn_speech_end = self._t_speech_end
                self._active_turn_gate_fired = self._t_gate_fired
                self._t_speech_start = None
                self._t_speech_end = None
            self._pending_user_turn = ""
            self._user_fragments.clear()
            self._current_user = ""
            self._current_assistant = ""
            self._llm_generated_text = ""

    def on_generation_updated(self, text: str) -> None:
        with self._lock:
            now = time.perf_counter()
            if self._t_first_token is None:
                self._t_first_token = now
            if self._active_turn_first_token is None:
                self._active_turn_first_token = now
            self._status = "PROCESSING"
            self._llm_generated_text = text

    def on_generation_completed(self, text: str) -> None:
        with self._lock:
            now = time.perf_counter()
            self._is_generating = False
            self._active_tool = None
            self._t_llm_done = now
            self._active_turn_llm_done = now
            self._llm_generated_text = text.strip() or self._llm_generated_text.strip()

    def on_generation_error(self, error: str) -> None:
        with self._lock:
            self._is_generating = False
            self._active_tool = None
            self._active_tools.clear()
            self._active_phrase = None
            self._current_assistant = ""
            self._active_turn_user_text = ""
            self._active_turn_speech_start = None
            self._active_turn_speech_end = None
            self._active_turn_gate_fired = None
            self._active_turn_first_token = None
            self._active_turn_llm_done = None
            self._active_turn_filler_playback_start = None
            self._active_turn_answer_playback_start = None
            self._active_turn_has_tools = False
            self._active_turn_tool_decision_dur = None
            if self._status == "PROCESSING":
                self._status = "READY"

    def on_tool_started(
        self,
        tool_name: str,
        arguments: dict,
        phrase: str | None = None,
        filler_category: str = "",
        filler_emotion: str = "",
    ) -> None:
        now = time.perf_counter()
        with self._lock:
            self._active_tool = tool_name
            self._active_tools[tool_name] = (dict(arguments or {}), now)
            self._active_phrase = phrase
            self._active_turn_has_tools = True
            if self._active_turn_tool_decision_dur is None and self._active_turn_gate_fired is not None:
                self._active_turn_tool_decision_dur = max(0.0, now - self._active_turn_gate_fired)
            self._status = "PROCESSING"
        if phrase:
            self._benchmark_tracker.record_filler_phrase(
                phrase,
                category=filler_category,
                emotion=filler_emotion,
            )

    def on_tool_completed(
        self,
        tool_name: str,
        result: str,
        duration: float = 0.0,
        fallback: bool = False,
        server: str = "mcp",
    ) -> None:
        result_str = str(result or "")
        with self._lock:
            args, t_start = self._active_tools.pop(tool_name, ({}, None))
            if self._active_tool == tool_name:
                self._active_tool = next(iter(self._active_tools), None)
            self._active_phrase = None
        now = time.perf_counter()
        tool_dur = duration if duration > 0.0 else ((now - t_start) if t_start else 0.0)
        result_lower = result_str.lower()
        if "error" in result_lower and "no error" not in result_lower:
            status = "ERROR"
        elif (
            not result_str.strip()
            or "no search results found" in result_lower
            or "no results found" in result_lower
        ):
            status = "NO_RESULTS"
        else:
            status = "SUCCESS"
        self._benchmark_tracker.record_tool_execution(
            name=tool_name,
            arguments=args,
            duration=tool_dur,
            fallback=fallback,
            server=server,
            status=status,
            result_len=len(result_str),
            result_preview=result_str[:120],
        )

    def record_followup_llm(self, first_token_dur: float, full_dur: float) -> None:
        self._benchmark_tracker.record_followup_llm(first_token_dur, full_dur)

    # ------------------------------------------------------------------
    # Audio Playback Listener callbacks
    # ------------------------------------------------------------------

    def on_playback_started(self) -> None:
        with self._lock:
            now = time.perf_counter()
            if self._active_turn_has_tools and self._active_turn_first_token is None:
                if self._active_turn_filler_playback_start is None:
                    self._active_turn_filler_playback_start = now
            elif self._active_turn_answer_playback_start is None:
                self._active_turn_answer_playback_start = now
            if self._t_playback_start is None:
                self._t_playback_start = now
            self._status = "PROCESSING"

    def on_playback_text_updated(self, text: str) -> None:
        with self._lock:
            self._status = "PROCESSING"
            self._current_assistant = text

    def on_playback_completed(self) -> None:
        bm_payload: dict | None = None
        with self._lock:
            if self._is_generating:
                # Playback drained while the LLM is still streaming the next
                # clause; the response turn is not over yet.
                return
            now = time.perf_counter()
            self._t_playback_end = now
            full_text = self._current_assistant.strip() or self._llm_generated_text.strip()
            t_play_start = (
                self._active_turn_filler_playback_start
                or self._active_turn_answer_playback_start
                or self._t_playback_start
            )
            if full_text:
                self._history.append({"role": "assistant", "text": full_text})

                # Snapshot timing data for benchmark recording outside self._lock
                if t_play_start is not None:
                    last_user_text = (
                        self._active_turn_user_text
                        or (self._history[-2]["text"] if len(self._history) >= 2 else "Unknown")
                    )

                    snap_speech_start = (
                        self._active_turn_speech_start
                        if self._active_turn_speech_start is not None
                        else self._t_speech_start
                    )
                    snap_speech_end = (
                        self._active_turn_speech_end
                        if self._active_turn_speech_end is not None
                        else self._t_speech_end
                    )
                    snap_gate = (
                        self._active_turn_gate_fired
                        if self._active_turn_gate_fired is not None
                        else self._t_gate_fired
                    )

                    t_speech_end = snap_speech_end or (snap_gate or now)
                    t_gate = snap_gate or t_speech_end
                    gate_dur = max(0.0, t_gate - t_speech_end)

                    t_first_tok = (
                        self._active_turn_first_token
                        or self._t_first_token
                        or t_gate
                    )
                    if (
                        self._active_turn_has_tools
                        and self._active_turn_tool_decision_dur is not None
                    ):
                        first_tok_dur = self._active_turn_tool_decision_dur
                    else:
                        first_tok_dur = max(0.0, t_first_tok - t_gate)

                    t_llm_done = (
                        self._active_turn_llm_done
                        or self._t_llm_done
                        or (t_first_tok + 1.0)
                    )
                    llm_full_dur = max(0.0, t_llm_done - t_gate)

                    tts_first_dur = max(0.0, t_play_start - t_gate)
                    e2e_dur = max(0.0, t_play_start - t_speech_end)
                    total_dur = max(0.0, now - t_speech_end)

                    speech_dur = (
                        max(0.0, snap_speech_end - snap_speech_start)
                        if (snap_speech_end and snap_speech_start)
                        else 0.0
                    )

                    bm_payload = {
                        "user_text": last_user_text,
                        "assistant_text": full_text,
                        "gate_dur": gate_dur,
                        "first_token_dur": first_tok_dur,
                        "full_llm_dur": llm_full_dur,
                        "tts_first_dur": tts_first_dur,
                        "e2e_dur": e2e_dur,
                        "total_dur": total_dur,
                        "speech_duration": speech_dur,
                    }

            self._current_assistant = ""
            self._llm_generated_text = ""
            self._t_playback_start = None
            self._active_turn_user_text = ""
            self._active_turn_speech_start = None
            self._active_turn_speech_end = None
            self._active_turn_gate_fired = None
            self._active_turn_first_token = None
            self._active_turn_llm_done = None
            self._active_turn_filler_playback_start = None
            self._active_turn_answer_playback_start = None
            self._active_turn_has_tools = False
            self._active_turn_tool_decision_dur = None
            has_next_user = bool(self._current_user or self._user_fragments)
            if not has_next_user:
                self._t_speech_start = None
                self._t_speech_end = None
                self._user_fragments.clear()
                self._pending_user_turn = ""
                self._current_user = ""
            if self._status != "LISTENING":
                self._status = "READY"

        # Perform disk benchmark logging outside self._lock so render loop never stalls
        if bm_payload is not None:
            metric = self._benchmark_tracker.record_turn(**bm_payload)
            benchmark = {
                "user_text": bm_payload["user_text"],
                "assistant_text": bm_payload["assistant_text"],
                "gate_dur": bm_payload["gate_dur"],
                "first_token_dur": bm_payload["first_token_dur"],
                "full_llm_dur": bm_payload["full_llm_dur"],
                "tts_first_dur": bm_payload["tts_first_dur"],
                "e2e_dur": bm_payload["e2e_dur"],
                "total_dur": bm_payload["total_dur"],
                "turn_type": metric.turn_type,
                "total_tool_dur": metric.total_tool_dur,
                "tools": [
                    {
                        "name": t.name,
                        "duration": t.duration,
                        "fallback": t.fallback,
                        "server": t.server,
                        "status": t.status,
                    }
                    for t in metric.tools
                ],
                "filler_phrase": metric.filler_phrase,
            }
            with self._lock:
                self._latest_benchmark = benchmark
                self._benchmarks.append(benchmark)

    def on_barge_in(self) -> None:
        """Called when the user interrupts the assistant mid-response.

        Commits whatever was already spoken (marked as cut off), clears the
        in-flight response state, and does not record a benchmark entry.
        """
        with self._lock:
            spoken = self._current_assistant.strip()
            if spoken:
                self._history.append({"role": "assistant", "text": f"{spoken} …"})
            self._current_assistant = ""
            self._llm_generated_text = ""
            self._is_generating = False
            self._benchmark_tracker.clear_turn_tools()
            self._t_gate_fired = None
            self._t_first_token = None
            self._t_llm_done = None
            self._t_playback_start = None
            self._t_playback_end = None
            self._t_speech_start = None
            self._t_speech_end = None
            self._status = "LISTENING"


    # ------------------------------------------------------------------
    # Rich Layout Renderer
    # ------------------------------------------------------------------

    def render(self, anim_frame: int = 0, console: Console | None = None) -> Layout:
        with self._lock:
            status = self._status
            history = list(self._history)
            current_user = self._current_user
            current_assistant = self._current_assistant
            is_generating = self._is_generating
            latest_bm = self._latest_benchmark.copy() if self._latest_benchmark else None
            verbose = self._verbose
            active_tool = self._active_tool
            active_phrase = self._active_phrase
            trigger_mode = self._trigger_mode
            assistant_name = self._assistant_name

        layout = Layout()
        if verbose:
            layout.split_column(
                Layout(name="header", size=5),
                Layout(name="body"),
                Layout(name="benchmark", size=9),
                Layout(name="footer", size=3),
            )
        else:
            layout.split_column(
                Layout(name="header", size=5),
                Layout(name="body"),
                Layout(name="footer", size=3),
            )

        # Header split: Title banner on left, Status Panel fixed on top right
        layout["header"].split_row(
            Layout(name="title"),
            Layout(name="status_box", size=26),
        )

        current_wave = self._wave_frames[anim_frame % len(self._wave_frames)]
        spin = self._spinner_frames[anim_frame % len(self._spinner_frames)]

        # --- Left Header: App title & ASCII wave ---
        title_text = Text()
        title_text.append(" 🧇 WAFFLE AUDIO CLI ", style="bold bright_white on dark_blue")
        title_text.append(f"  {current_wave}\n", style="bold cyan")
        title_text.append(" Real-Time Voice Assistant • Local & Private", style="dim italic")
        if trigger_mode:
            title_text.append(f"  [TRIGGER: Hey {assistant_name}]", style="bold yellow")
        if verbose:
            title_text.append("  [VERBOSE TIMELINE ACTIVE]", style="bold magenta")
        layout["title"].update(Panel(title_text, border_style="blue", padding=(0, 1)))

        # --- Right Header: Status box (Pinned Top-Right Corner) ---
        safe_assistant_name = escape_markup(assistant_name)
        if status == "READY":
            ready_sub = f"Say 'Hey {safe_assistant_name}'..." if trigger_mode else "Awaiting speech..."
            status_panel = Panel(
                Align.center(
                    Text.from_markup(
                        "[bold bright_white on dark_green]   ● READY   [/]\n"
                        f"[dim green]{ready_sub}[/dim green]"
                    )
                ),
                border_style="bright_green",
                title="[bold green]STATUS[/]",
                title_align="right",
            )
        elif status == "LISTENING":
            status_panel = Panel(
                Align.center(
                    Text.from_markup(
                        f"[bold bright_white on dark_blue] 🎤 LISTENING [/]\n"
                        f"[bright_cyan]{current_wave}[/]"
                    )
                ),
                border_style="bright_cyan",
                title="[bold cyan]STATUS[/]",
                title_align="right",
            )
        else:  # PROCESSING
            if active_phrase:
                subtext = f"[bold magenta]⚡ {escape_markup(active_phrase)}[/]"
            elif active_tool:
                subtext = f"[bold magenta]⚡ {escape_markup(active_tool)}[/]"
            else:
                subtext = "[bold yellow]Thinking & speaking[/]"

            status_panel = Panel(
                Align.center(
                    Text.from_markup(
                        f"[bold black on dark_orange] {spin} PROCESSING [/]\n"
                        f"{subtext}"
                    )
                ),
                border_style="bright_yellow",
                title="[bold yellow]STATUS[/]",
                title_align="right",
            )



        layout["status_box"].update(status_panel)

        # Available dimensions for body panel
        if console is None:
            console = getattr(self, "_cached_console", None)
            if console is None:
                console = Console()
                self._cached_console = console

        term_width = console.size.width
        term_height = console.size.height

        # --- Body: Real-time Conversation History & Current Utterance ---
        body_content = Text()

        if not history and not current_user and not current_assistant and status == "READY":
            body_content.append(
                "\n  ✨ Microphone is active. Speak naturally, and Waffle will answer out loud!\n\n",
                style="dim italic",
            )

        # Retain dialogue history (up to last 100 turns in memory)
        for item in history[-100:]:
            if item["role"] == "user":
                body_content.append("👤 You: ", style="bold bright_cyan")
                body_content.append(f"{item['text']}\n\n", style="white")
            else:
                body_content.append("🧇 Waffle: ", style="bold bright_yellow")
                body_content.append(f"{item['text']}\n\n", style="bright_white")

        # In-progress user speech
        if current_user:
            body_content.append("👤 You (speaking): ", style="bold cyan")
            body_content.append(f"{current_user} ▌\n\n", style="italic bright_cyan")

        # In-progress assistant response (streams as audio plays) or loader
        if current_assistant:
            body_content.append("🧇 Waffle: ", style="bold bright_yellow")
            body_content.append(f"{current_assistant} ▌\n\n", style="bright_white")
        elif (status == "PROCESSING" or is_generating) and not current_assistant:
            body_content.append("🧇 Waffle: ", style="bold bright_yellow")
            body_content.append(
                f"{spin} Thinking and preparing speech...\n\n",
                style="italic yellow",
            )

        # Calculate usable vertical lines inside body panel
        # Header (5) + Footer (3) + Benchmark (9 if verbose) + Panel top/bottom borders (2)
        fixed_vertical = 5 + 3 + (9 if verbose else 0) + 2
        avail_body_lines = max(3, term_height - fixed_vertical)
        # Panel left/right borders and padding
        avail_body_width = max(20, term_width - 4)

        wrapped_lines = list(body_content.wrap(console, width=avail_body_width))
        # Strip trailing blank lines so the latest utterance hugs the bottom
        while wrapped_lines and not wrapped_lines[-1].plain.strip():
            wrapped_lines.pop()

        total_lines = len(wrapped_lines)
        if total_lines > avail_body_lines:
            visible_lines = wrapped_lines[-avail_body_lines:]
            hidden_lines = total_lines - avail_body_lines
            subtitle = f"[dim]↑ {hidden_lines} older line{'s' if hidden_lines != 1 else ''} hidden[/dim]"
        else:
            visible_lines = wrapped_lines
            subtitle = None

        visible_content = Text("\n").join(visible_lines) if visible_lines else Text()

        layout["body"].update(
            Panel(
                visible_content,
                title="💬 Real-Time Conversation",
                subtitle=subtitle,
                subtitle_align="right",
                border_style="dim white",
            )
        )

        # --- Verbose Timeline Panel (if enabled) ---
        if verbose:
            if latest_bm:
                tb = Table(box=None, padding=(0, 2), expand=True)
                tb.add_column("Pipeline Stage", style="bold cyan")
                tb.add_column("Observed", justify="right", style="bold white")
                tb.add_column("README Benchmark", justify="right", style="dim white")
                tb.add_column("Performance vs Benchmark", justify="left")

                tb.add_row(
                    "1. Sentence Gate",
                    f"{latest_bm['gate_dur']:.2f} s",
                    f"{README_TARGET_GATE:.2f} s",
                    _format_diff(latest_bm['gate_dur'], README_TARGET_GATE),
                )
                tb.add_row(
                    "2. LLM First Token",
                    f"{latest_bm['first_token_dur']:.2f} s",
                    f"{README_TARGET_FIRST_TOKEN:.2f} s",
                    _format_diff(latest_bm['first_token_dur'], README_TARGET_FIRST_TOKEN),
                )
                tb.add_row(
                    "3. LLM Full Reply",
                    f"{latest_bm['full_llm_dur']:.2f} s",
                    f"{README_TARGET_LLM_FULL:.2f} s",
                    _format_diff(latest_bm['full_llm_dur'], README_TARGET_LLM_FULL),
                )
                tb.add_row(
                    "4. TTS First Speech",
                    f"{latest_bm['tts_first_dur']:.2f} s",
                    f"{README_TARGET_TTS_FIRST:.2f} s",
                    _format_diff(latest_bm['tts_first_dur'], README_TARGET_TTS_FIRST),
                )
                if latest_bm.get("turn_type") == "tool_call" and latest_bm.get("total_tool_dur"):
                    tools_summary = ", ".join(t.get("name", "tool") for t in latest_bm.get("tools", [])) or "tool"
                    tb.add_row(
                        f"  ↳ Tool ({tools_summary[:22]})",
                        f"{latest_bm['total_tool_dur']:.2f} s",
                        "~0.50 s",
                        _format_diff(latest_bm['total_tool_dur'], 0.50),
                    )
                tb.add_row(
                    "5. Total E2E Latency",
                    f"{latest_bm['e2e_dur']:.2f} s",
                    f"{README_TARGET_E2E:.2f} s",
                    _format_diff(latest_bm['e2e_dur'], README_TARGET_E2E),
                )

                bm_panel = Panel(
                    tb,
                    title=f"⏱️ Turn Latency Timeline (Last Turn E2E: {latest_bm['e2e_dur']:.2f}s | Type: {latest_bm.get('turn_type', 'conv')})",
                    border_style="magenta",
                )
            else:
                waiting_text = Text.from_markup(
                    "  [dim italic]Awaiting first voice interaction... "
                    f"Target benchmarks from README: E2E ~{README_TARGET_E2E}s | Gate ~{README_TARGET_GATE}s | "
                    f"LLM Token ~{README_TARGET_FIRST_TOKEN}s | TTS Speech ~{README_TARGET_TTS_FIRST}s[/dim italic]"
                )
                bm_panel = Panel(
                    Align.center(waiting_text),
                    title="⏱️ Turn Latency Timeline (vs README Benchmarks)",
                    border_style="magenta",
                )
            layout["benchmark"].update(bm_panel)

        # --- Footer ---
        footer_msg = (
            "[dim]Press [bold red]Ctrl+C[/bold red] to stop • Local AI pipeline active • "
            "Verbose benchmark logging enabled[/dim]"
            if verbose
            else "[dim]Press [bold red]Ctrl+C[/bold red] to stop • Local AI pipeline active[/dim]"
        )
        layout["footer"].update(Align.center(Text.from_markup(footer_msg)))

        return layout
