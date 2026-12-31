"""
Adaptive sentence-completion gate.

Accumulates STT fragments and holds them until the user has genuinely
finished speaking, then forwards the joined text as a single utterance.

Strategy
--------
Every ``submit()`` call appends the new fragment to a running buffer and
resets a silence timer.  Two timeout values control when the gate fires:

* ``gap_timeout``  — how long to wait after the *last* fragment before
  treating the user as done speaking.  This is the primary knob; it
  adapts linearly based on recent behaviour.
* ``quick_fire_timeout`` — if the *accumulated* text already looks
  clearly complete (high completeness score) the gate fires after this
  shorter delay instead, giving snappier responses for clean sentences.

Adaptation (linear, never exponential)
---------------------------------------
A rolling window of recent completeness scores produces an
``adaptive_factor`` in [1.0, 1.5].  When the user tends to trail off in
fragments the factor pushes ``gap_timeout`` upward; fluent speakers keep
the base value.
"""

from __future__ import annotations

import logging
import re
import threading
from collections import deque
from typing import Callable

from constants import SENTENCE_GATE_EAGERNESS, is_benchmark_enabled

logger = logging.getLogger(__name__)

# Words that strongly suggest the utterance has not yet ended.
_DANGLING_WORDS = frozenset({
    "a", "an", "the",
    "and", "but", "or", "nor", "so", "yet",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "into",
    "about", "over", "under", "after", "before", "between",
    "i", "you", "he", "she", "we", "they", "it",
    "is", "are", "was", "were", "be", "been",
    "that", "which", "who", "what", "when", "where", "how",
    "not", "just", "also", "then", "than",
    "will", "would", "could", "should", "can", "may", "might",
})

_TERMINAL_PUNCT = frozenset(".!?")
_CONTINUATION_PUNCT = frozenset(",;:\u2014-")
_DANGLING_CONTRACTIONS = frozenset({
    "that's", "it's", "i'm", "i've", "i'd", "i'll",
    "you're", "you've", "you'd", "you'll",
    "he's", "she's", "we're", "we've", "we'd", "we'll",
    "they're", "they've", "they'd", "they'll",
    "don't", "doesn't", "didn't", "can't", "couldn't",
    "wouldn't", "shouldn't", "won't", "isn't", "aren't",
    "wasn't", "weren't", "hasn't", "haven't", "hadn't",
    "let's", "there's", "here's", "what's", "who's",
    "where's", "when's", "why's", "how's",
})
_SHORT_COMPLETE_REPLIES = frozenset({
    "yes", "yeah", "yep", "yup", "no", "nope", "nah", "sure",
    "okay", "ok", "hello", "hi", "hey", "thanks", "thank you",
    "stop", "cancel", "goodbye", "bye", "please", "exactly",
    "correct", "right", "agreed", "definitely", "absolutely",
    "go ahead", "do it", "do that",
})

_FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(https?://[^)\s]+\)")
_RAW_URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", re.IGNORECASE)
_MD_BOLD_RE = re.compile(r"\*\*(.*?)\*\*|__(.*?)__")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_BRACKET_ACTION_RE = re.compile(r"\[[^\[\]]{1,40}\]")
_SINGLE_ASTERISK_RE = re.compile(r"\*([^*]+)\*")
_STAGE_ACTION_WORDS = frozenset({
    "laughs", "laughing", "laugh",
    "smiles", "smiling", "smile",
    "sighs", "sighing", "sigh",
    "chuckles", "chuckling", "chuckle",
    "giggles", "giggling", "giggle",
    "nods", "nodding", "winks", "grins", "grinning",
    "shrugs", "pauses", "pause", "whispers", "whispering",
    "clears throat", "coughs", "coughing", "applause",
    "music", "gasps", "gasping", "snickers", "yawns", "cheering",
})
_MD_HEADING_RE = re.compile(r"(?m)^\s*#{1,6}\s+")
_MD_BULLET_RE = re.compile(r"(?m)^\s*[-*\u2022]\s+")
_EMOJI_RE = re.compile(
    r"[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0E-\uFE0F\u200D]+"
)


def sanitize_for_tts(text: str) -> str:
    """Strip markdown, stage directions, emojis, and raw URLs before TTS synthesis."""
    if not text:
        return ""
    cleaned = _FENCED_CODE_RE.sub(" ", text)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _RAW_URL_RE.sub(" ", cleaned)
    cleaned = _MD_BOLD_RE.sub(lambda m: m.group(1) if m.group(1) is not None else m.group(2), cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _BRACKET_ACTION_RE.sub(" ", cleaned)
    cleaned = _SINGLE_ASTERISK_RE.sub(
        lambda m: " " if m.group(1).strip().lower() in _STAGE_ACTION_WORDS else m.group(1),
        cleaned,
    )
    cleaned = _MD_HEADING_RE.sub("", cleaned)
    cleaned = _MD_BULLET_RE.sub("", cleaned)
    cleaned = cleaned.replace("#", "").replace("*", "").replace("`", "")
    cleaned = _EMOJI_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned)
    return cleaned


def _last_token_normalized(text: str) -> str:
    words = text.strip().split()
    if not words:
        return ""
    raw = words[-1].replace("\u2019", "'")
    return re.sub(r"^[^\w']+|[^\w']+$", "", raw).lower()


def _is_continuation_fragment(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if stripped[-1] in _CONTINUATION_PUNCT:
        return True
    last_tok = _last_token_normalized(stripped)
    if last_tok in _DANGLING_CONTRACTIONS:
        return True
    last_alpha = re.sub(r"[^\w]", "", last_tok).lower()
    return bool(last_alpha and last_alpha in _DANGLING_WORDS)


def _completeness_score(text: str) -> float:
    """
    Return a score in [0.0, 1.0] estimating how complete the sentence is.

    Scoring breakdown:
    - Trailing continuation punctuation (, ; : — -) -> 0.15 (hold for next clause)
    - Recognized short complete reply ("Yes", "Hello", "Stop") -> 0.80 (fast-fire)
    - 0.50  ends with sentence-ending punctuation  (strong signal)
    - 0.20  last word is not a dangling/incomplete word or contraction
    - 0.30  length bucket  (>=8 words → 0.30, >=4 words → 0.15)
    """
    text = text.strip()
    if not text:
        return 0.0

    if text[-1] in _CONTINUATION_PUNCT:
        return 0.15

    norm_phrase = re.sub(r"[^\w\s']", "", text.replace("\u2019", "'")).strip().lower()
    if norm_phrase in _SHORT_COMPLETE_REPLIES:
        return 0.80

    score = 0.0

    if text[-1] in _TERMINAL_PUNCT:
        score += 0.50

    words = text.split()

    word_count = len(words)
    if word_count >= 8:
        score += 0.30
    elif word_count >= 4:
        score += 0.15

    last_tok = _last_token_normalized(text)
    last_word = re.sub(r"[^\w]", "", last_tok).lower()
    if last_word and last_word not in _DANGLING_WORDS and last_tok not in _DANGLING_CONTRACTIONS:
        score += 0.20

    return min(score, 1.0)


class SentenceGate:
    """
    Adaptive silence-gap gate that accumulates STT fragments.

    Usage::

        gate = SentenceGate(callback=my_llm_call)
        # Each STT completion calls submit(); the gate joins them and
        # fires once the user has been silent for gap_timeout seconds.
        gate.submit("Hello I was thinking of a")     # fragment — wait
        gate.submit("dinosaur but I'm not sure")     # still open — reset timer
        # … 2 s of silence …
        # → callback("Hello I was thinking of a dinosaur but I'm not sure")

    Adaptive logic
    --------------
    ``adaptive_factor`` ∈ [1.0, 1.5] scales ``gap_timeout`` linearly
    based on the rolling average of recent completeness scores.  Fragment-
    heavy speakers get a longer patience window; fluent speakers get snappier
    responses.
    """

    _COMPLETE_THRESHOLD = 0.7  # score at/above which quick_fire_timeout is used
    _EAGERNESS_MULTIPLIERS = {"high": 0.75, "normal": 1.0, "low": 1.35}
    _VAD_END_DELAYS = {"high": 0.05, "normal": 0.10, "low": 0.20}

    def __init__(
        self,
        callback: Callable[[str], None],
        *,
        gap_timeout: float = 2.0,
        quick_fire_timeout: float = 0.8,
        history_size: int = 8,
        eagerness: str = SENTENCE_GATE_EAGERNESS,
    ) -> None:
        self._callback = callback
        self._gap_timeout = gap_timeout
        self._quick_fire_timeout = quick_fire_timeout
        norm_eagerness = (eagerness or "normal").strip().lower()
        self._eagerness = (
            norm_eagerness if norm_eagerness in self._EAGERNESS_MULTIPLIERS else "normal"
        )

        # Rolling history of completeness scores at fire-time for adaptation.
        self._history: deque[float] = deque(maxlen=history_size)

        self._buffer: list[str] = []
        self._pending_timer: threading.Timer | None = None
        self._timer_gen: int = 0
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def notify_speech_active(self) -> None:
        """Called when new speech is detected or actively streaming.

        Postpones the silence timer so the gate never interrupts the
        user while speech is actively in progress, but ensures any buffered
        utterance is still dispatched once speech ceases.
        """
        with self._lock:
            self._timer_gen += 1
            if self._pending_timer is not None:
                self._pending_timer.cancel()
                self._pending_timer = None

            if self._buffer:
                accumulated = " ".join(self._buffer)
                delay = self._compute_delay(accumulated)
                gen = self._timer_gen
                timer = threading.Timer(delay, self._fire, args=(gen,))
                timer.daemon = True
                timer.start()
                self._pending_timer = timer
                logger.debug("[GATE] Speech active; postponed silence timer (delay=%.2fs, buffer='%s')", delay, accumulated)

    def submit(self, text: str) -> None:
        """Append a new fragment and reset the silence timer."""
        text = text.strip()
        with self._lock:
            if text:
                self._buffer.append(text)
            if not self._buffer:
                return

            accumulated = " ".join(self._buffer)

            self._timer_gen += 1
            if self._pending_timer is not None:
                self._pending_timer.cancel()

            score = _completeness_score(accumulated)
            delay = self._compute_delay(accumulated)
            gen = self._timer_gen
            timer = threading.Timer(delay, self._fire, args=(gen,))
            timer.daemon = True
            timer.start()
            self._pending_timer = timer
            logger.debug(
                "[GATE] Fragment '%s' buffered -> accumulated='%s' (completeness=%.2f, delay=%.2fs)",
                text,
                accumulated,
                score,
                delay,
            )

    def cancel(self) -> None:
        """Cancel any pending callback and clear the buffer (call on shutdown)."""
        with self._lock:
            self._timer_gen += 1
            if self._pending_timer is not None:
                self._pending_timer.cancel()
                self._pending_timer = None
            self._buffer.clear()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _fire(self, gen: int | None = None) -> None:
        with self._lock:
            if gen is not None and gen != self._timer_gen:
                return
            if not self._buffer:
                self._pending_timer = None
                return
            text = " ".join(self._buffer)
            self._buffer.clear()
            self._pending_timer = None
            score = _completeness_score(text)
            self._history.append(score)

        if is_benchmark_enabled():
            logger.info(
                "[GATE BENCHMARK] SentenceGate silence timer fired (score=%.2f, words=%d): '%s'",
                score,
                len(text.split()),
                text,
            )
        try:
            self._callback(text)
        except Exception:
            logger.exception("SentenceGate callback failed.")

    def notify_speech_ended(self) -> None:
        """Called when VAD detects end of speech; accelerates complete utterances only."""
        with self._lock:
            if not self._buffer:
                return
            accumulated = " ".join(self._buffer)
            if (
                _is_continuation_fragment(accumulated)
                or _completeness_score(accumulated) < self._COMPLETE_THRESHOLD
            ):
                return
            delay = min(
                self._compute_delay(accumulated),
                self._VAD_END_DELAYS[self._eagerness],
            )
            self._timer_gen += 1
            if self._pending_timer is not None:
                self._pending_timer.cancel()
            gen = self._timer_gen
            timer = threading.Timer(delay, self._fire, args=(gen,))
            timer.daemon = True
            timer.start()
            self._pending_timer = timer
            logger.debug(
                "[GATE] VAD speech ended; accelerating complete turn (delay=%.2fs, buffer='%s')",
                delay,
                accumulated,
            )

    def _compute_delay(self, accumulated_text: str) -> float:
        """Return the silence timeout to use given the current buffer state."""
        mult = self._EAGERNESS_MULTIPLIERS[self._eagerness]

        # Trailing continuation punctuation or dangling word/contraction -> extra patience.
        if _is_continuation_fragment(accumulated_text):
            return self._gap_timeout * 1.5 * mult

        score = _completeness_score(accumulated_text)

        # Looks clearly complete → use quick fire path.
        if score >= self._COMPLETE_THRESHOLD:
            return self._quick_fire_timeout * mult

        # Otherwise wait for a real silence gap, scaled by adaptation.
        avg_score = (
            sum(self._history) / len(self._history) if self._history else 0.5
        )

        # Linear adaptation: patient with habitual fragment speakers.
        # adaptive_factor ∈ [1.0, 1.5]
        adaptive_factor = 1.0 + (1.0 - avg_score) * 0.5

        return self._gap_timeout * adaptive_factor * mult


class ClauseChunker:
    """Adaptive clause and sentence boundary chunker for streaming LLM tokens.

    Provides:
    1. First-Chunk Fast Path: Allows the very first chunk of an assistant
       response to be short (3–5 words: e.g., "Sure, I can help...") to dispatch
       immediately to TTS for under 200ms audio latency.
    2. Adaptive Clause Chunking: Triggers synthesis on intermediate clause markers
       (',', ';', ':', '—', '--') or coordinating conjunctions ('and', 'but',
       'because', 'however', 'although', 'since') once a minimum token count
       (4–6 words) is reached.
    3. Full Sentence Boundaries: Triggers on '.', '!', '?' as terminal boundaries.
    """

    _CLAUSE_PUNCT_RE = re.compile(r"([,;:\u2014]|\s--\s)[\"')\]]*\s")
    _SENTENCE_END_RE = re.compile(r"[.!?][\"')\]]*\s")
    _SUBORDINATING_CONJUNCTION_RE = re.compile(
        r"\s+(because|however|although|since|whereas|while)\s+",
        re.IGNORECASE,
    )

    def __init__(
        self,
        *,
        first_chunk_min_words: int = 3,
        first_chunk_max_words: int = 12,
        clause_min_words: int = 5,
        subsequent_clause_min_words: int = 12,
        sentence_min_words: int = 3,
    ) -> None:
        self._first_chunk_min_words = first_chunk_min_words
        self._first_chunk_max_words = first_chunk_max_words
        self._clause_min_words = clause_min_words
        self._subsequent_clause_min_words = subsequent_clause_min_words
        self._sentence_min_words = sentence_min_words
        self._cursor = 0
        self._is_first_chunk = True
        self._chunk_index = 0

    def reset(self) -> None:
        self._cursor = 0
        self._is_first_chunk = True
        self._chunk_index = 0

    @property
    def spoken_chars(self) -> int:
        return self._cursor

    def process_stream(self, text: str) -> list[str]:
        """Process incremental LLM stream text and return any newly ready chunks."""
        chunks: list[str] = []
        while self._cursor < len(text):
            unprocessed = text[self._cursor:]
            boundary = self._find_next_boundary(unprocessed, is_first=self._is_first_chunk)
            if boundary is None:
                break

            chunk = unprocessed[:boundary].strip()
            self._cursor += boundary
            if chunk:
                chunks.append(chunk)
                self._is_first_chunk = False
                self._chunk_index += 1

        return chunks

    def finalize(self, text: str) -> str | None:
        """Finalize stream at completion, returning any remaining unspoken text."""
        remainder = text[self._cursor:].strip()
        self._cursor = len(text)
        self._is_first_chunk = True
        self._chunk_index = 0
        return remainder if remainder else None

    def _find_next_boundary(self, subtext: str, is_first: bool) -> int | None:
        words = subtext.split()
        if not words:
            return None

        # 1. Check sentence terminal boundaries first (iterate all matches so short openers don't stall)
        sent_min_w = self._first_chunk_min_words if is_first else self._sentence_min_words
        for sent_match in self._SENTENCE_END_RE.finditer(subtext):
            if len(subtext[:sent_match.end()].split()) >= sent_min_w:
                return sent_match.end()

        # 2. Check intermediate clause punctuation: , ; : — --
        if is_first:
            clause_min_w = self._first_chunk_min_words
        elif self._chunk_index >= 2:
            clause_min_w = max(self._subsequent_clause_min_words, 16)
        else:
            clause_min_w = self._subsequent_clause_min_words
        for clause_match in self._CLAUSE_PUNCT_RE.finditer(subtext):
            if len(subtext[:clause_match.end()].split()) >= clause_min_w:
                return clause_match.end()

        # 3. On the first chunk only, allow splitting before subordinating conjunctions
        #    (never bare "and"/"but"/"so", which chop compound phrases mid-thought).
        if is_first and len(words) >= self._clause_min_words + 2:
            for conj_match in self._SUBORDINATING_CONJUNCTION_RE.finditer(subtext):
                if len(subtext[:conj_match.start()].split()) >= self._clause_min_words:
                    return conj_match.start()

        # 4. Hard word-cap fallback on unpunctuated first chunk for low TTFA
        if is_first and self._first_chunk_max_words > 0 and len(words) > self._first_chunk_max_words:
            matches = list(re.finditer(r"\S+", subtext))
            if len(matches) >= self._first_chunk_max_words:
                return matches[self._first_chunk_max_words - 1].end()

        return None

