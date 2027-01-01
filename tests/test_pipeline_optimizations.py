"""Unit tests for low-latency voice pipeline improvements.

Covers:
1. Unified In-Process Pipeline & Zero-Copy Shared Memory
2. Sentence Gating Strategy (First-Chunk Fast Path & Adaptive Clause Chunking)
3. VAD Thresholds, Pre-Roll Ring Buffer & Resampling Efficiency
4. LLM Sliding Context Window & Voice Formatting Prompt
5. Instant Interruption (Barge-In) & Acoustic Echo Cancellation
"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

import numpy as np

from models import Message
from services.audio_processing.src import (
    AcousticEchoCanceller,
    AECConfig,
    BargeInController,
    VADConfig,
    VADService,
    resample_audio,
)
from services.conversation.src.manager import ConversationManager
from services.conversation.src.sentence_gate import ClauseChunker
from services.llm.src.llm_provider import LLMProvider, LLMProviderConfig
from services.shared_memory import SharedAudioBuffer


class TestSentenceGatingAndClauseChunker(unittest.TestCase):
    def test_clause_chunker_first_chunk_fast_path(self):
        """First chunk of an assistant response should fire on 3-5 words."""
        chunker = ClauseChunker(first_chunk_min_words=3, clause_min_words=5)

        # First incoming tokens: "Sure, here are three things, and we will begin."
        text = "Sure, here are three things, and we will begin."
        chunks = chunker.process_stream(text)

        # Must fire immediately on first clause comma (5 words)
        self.assertGreaterEqual(len(chunks), 1)
        self.assertEqual(chunks[0], "Sure, here are three things,")

    def test_clause_chunker_intermediate_clause_markers(self):
        """Should trigger on intermediate punctuation (, ; : —) and coordinating conjunctions."""
        chunker = ClauseChunker(first_chunk_min_words=3, clause_min_words=5)

        text = "First we will analyze the data; then we will review the charts."
        chunks = chunker.process_stream(text)
        self.assertGreaterEqual(len(chunks), 1)
        self.assertEqual(chunks[0], "First we will analyze the data;")

        # Finalize returns remainder
        remainder = chunker.finalize(text)
        self.assertEqual(remainder, "then we will review the charts.")

    def test_clause_chunker_conjunction_split(self):
        """Should trigger before conjunction words (because, but, and) after sufficient words."""
        chunker = ClauseChunker(first_chunk_min_words=3, clause_min_words=5)
        text = "I am very pleased to assist you because this is an important topic."
        chunks = chunker.process_stream(text)

        self.assertGreaterEqual(len(chunks), 1)
        self.assertEqual(chunks[0], "I am very pleased to assist you")

        remainder = chunker.finalize(text)
        self.assertEqual(remainder, "because this is an important topic.")

    def test_sentence_gate_holds_trailing_comma_and_dangling_contractions(self):
        from services.conversation.src.sentence_gate import SentenceGate, _completeness_score

        self.assertLess(
            _completeness_score("When we pre-train a language model, where we hide the next word of a text,"),
            0.30,
        )
        self.assertLess(_completeness_score("That's not my goal. That's"), 0.40)
        self.assertLess(_completeness_score("I think it's"), 0.40)

        gate = SentenceGate(callback=lambda _: None, gap_timeout=0.5, quick_fire_timeout=0.25)
        self.assertGreater(gate._compute_delay("where we hide the next word of a text,"), gate._gap_timeout)
        self.assertGreater(gate._compute_delay("That's not my goal. That's"), gate._gap_timeout)

    def test_sentence_gate_fast_fires_short_complete_replies_and_vad_end(self):
        import time
        from services.conversation.src.sentence_gate import SentenceGate, _completeness_score

        for reply in ("Hello", "Yes", "Stop"):
            self.assertGreaterEqual(_completeness_score(reply), 0.70)

        gate_high = SentenceGate(callback=lambda _: None, gap_timeout=0.5, quick_fire_timeout=0.25, eagerness="high")
        gate_normal = SentenceGate(callback=lambda _: None, gap_timeout=0.5, quick_fire_timeout=0.25, eagerness="normal")
        gate_low = SentenceGate(callback=lambda _: None, gap_timeout=0.5, quick_fire_timeout=0.25, eagerness="low")
        self.assertLess(gate_high._compute_delay("Hello"), gate_normal._compute_delay("Hello"))
        self.assertLess(gate_normal._compute_delay("Hello"), gate_low._compute_delay("Hello"))

        calls: list[str] = []
        gate = SentenceGate(callback=calls.append, gap_timeout=0.8, quick_fire_timeout=0.5, eagerness="high")
        gate.submit("Hello")
        gate.notify_speech_ended()
        time.sleep(0.15)
        self.assertEqual(calls, ["Hello"])

        calls_hold: list[str] = []
        hold_gate = SentenceGate(callback=calls_hold.append, gap_timeout=0.8, quick_fire_timeout=0.5, eagerness="high")
        hold_gate.submit("where we hide a word,")
        hold_gate.notify_speech_ended()
        time.sleep(0.15)
        self.assertEqual(calls_hold, [])
        hold_gate.cancel()

    def test_clause_chunker_progressive_schedule_and_no_bare_and_split(self):
        # 1. Bare "and" must not split mid-phrase
        for sentence in (
            "That sounds like an exciting and mystical scene you're describing.",
            "Happy New Year to you and yours on this special day!",
        ):
            chunker = ClauseChunker()
            self.assertEqual(chunker.process_stream(sentence), [])
            self.assertEqual(chunker.finalize(sentence), sentence)

        # 2. Hard word-cap fallback on unpunctuated chunk 1
        chunker_cap = ClauseChunker(first_chunk_max_words=7)
        cap_chunks = chunker_cap.process_stream("one two three four five six seven eight nine ten")
        self.assertGreaterEqual(len(cap_chunks), 1)
        self.assertEqual(cap_chunks[0], "one two three four five six seven")

        # 3. Wider subsequent chunk threshold on chunks 2+
        chunker_prog = ClauseChunker(
            first_chunk_min_words=3,
            clause_min_words=5,
            subsequent_clause_min_words=12,
        )
        stream_text = "The answer is a piano. It has keys, spaces between them, and you play on it."
        chunks = chunker_prog.process_stream(stream_text)
        self.assertEqual(chunks, ["The answer is a piano."])

    def test_conversation_manager_coalesces_overlapping_turn_while_generating(self):
        mock_stt = MagicMock()
        mock_llm = MagicMock()
        mock_tts = MagicMock()
        manager = ConversationManager(stt=mock_stt, llm=mock_llm, tts=mock_tts)

        manager._trigger_llm("When we pre-train a language model,")
        self.assertTrue(manager._pending_generation)
        self.assertEqual(len(manager.history), 1)

        manager._trigger_llm("let the model guess it.")
        mock_llm.abort.assert_called_once()
        mock_tts.interrupt.assert_called_once()
        self.assertEqual(len(manager.history), 1)
        self.assertEqual(
            manager.history[0].content,
            "When we pre-train a language model, let the model guess it.",
        )
        self.assertEqual(mock_llm.generate.call_count, 2)
        self.assertEqual(
            mock_llm.generate.call_args_list[1][0][0][-1].content,
            "When we pre-train a language model, let the model guess it.",
        )


class TestVADAndResampling(unittest.TestCase):
    def test_vad_config_tuned_defaults(self):
        """VADConfig should default to 200ms silence timeout (180-220ms range) and 200ms pre-roll."""
        config = VADConfig()
        self.assertGreaterEqual(config.min_silence_duration_ms, 180)
        self.assertLessEqual(config.min_silence_duration_ms, 220)
        self.assertEqual(config.pre_speech_padding_ms, 200)

    def test_vad_listener_notifications(self):
        """VADService should dispatch on_speech_started and on_speech_ended."""
        class MockBackend:
            def __init__(self, events):
                self.events = iter(events)

            def process(self, frame):
                return next(self.events, None)

            def reset(self):
                pass

        class MockListener:
            def __init__(self):
                self.started = 0
                self.ended = 0

            def on_speech_started(self):
                self.started += 1

            def on_speech_ended(self):
                self.ended += 1

        listener = MockListener()
        backend = MockBackend([None, {"start": 512}, None, {"end": 1024}])
        service = VADService(backend=backend)
        service.add_listener(listener)
        service.start()

        frame = np.ones(512, dtype=np.float32)
        service.process(frame, 16000)
        self.assertEqual(listener.started, 0)

        # Second frame triggers start
        service.process(frame, 16000)
        self.assertEqual(listener.started, 1)

        # Third frame active speech
        service.process(frame, 16000)
        self.assertEqual(listener.ended, 0)

        # Fourth frame triggers end
        service.process(frame, 16000)
        self.assertEqual(listener.ended, 1)

    def test_resample_audio_polyphase(self):
        """resample_audio should preserve sample length and frequency ratio accurately."""
        # 48 kHz to 16 kHz (ratio 1/3)
        audio_48k = np.ones(4800, dtype=np.float32)
        resampled_16k = resample_audio(audio_48k, 48000, 16000)
        self.assertEqual(len(resampled_16k), 1600)
        self.assertEqual(resampled_16k.dtype, np.float32)


class TestLLMContextAndVoiceFormatting(unittest.TestCase):
    def test_sliding_context_window_in_manager(self):
        """ConversationManager should prune history beyond max_history_turns."""
        mock_stt = MagicMock()
        mock_llm = MagicMock()
        mock_tts = MagicMock()

        manager = ConversationManager(
            stt=mock_stt,
            llm=mock_llm,
            tts=mock_tts,
            max_history_turns=3,  # max 6 messages
        )

        for i in range(10):
            manager._trigger_llm(f"User message {i}")
            manager.on_generation_completed(f"Assistant reply {i}")

        # With max_history_turns=3, history must hold at most 6 messages (3 turns)
        self.assertLessEqual(len(manager._history), 6)
        self.assertEqual(manager._history[-1].content, "Assistant reply 9")
        self.assertEqual(manager._history[-2].content, "User message 9")

    def test_speech_targeted_system_prompt(self):
        """LLM system prompt must forbid markdown, tables, asterisks, and emojis."""
        prompt = LLMProvider._SYSTEM_PROMPT.lower()
        self.assertIn("plain spoken english words only", prompt)
        self.assertIn("markdown", prompt)
        self.assertIn("emojis", prompt)
        self.assertIn("asterisk", prompt)

    def test_llm_provider_sliding_window_guard(self):
        """LLMProvider should clamp messages payload to last 16 messages."""
        provider = LLMProvider(LLMProviderConfig())
        messages = [Message(role="user", content=f"msg {i}") for i in range(30)]
        req = provider._build_request(messages)

        # 1 system message + 16 conversational messages
        self.assertEqual(len(req["messages"]), 17)
        self.assertEqual(req["messages"][-1]["content"], "msg 29")


class TestBargeInAndEchoCancellation(unittest.TestCase):
    def test_barge_in_controller_interrupts_player_and_llm(self):
        """BargeInController should interrupt player, conversation, and tts when speech begins."""
        mock_player = MagicMock()
        mock_player.is_playing = True
        mock_manager = MagicMock()
        mock_manager._pending_generation = True
        mock_tts = MagicMock()

        controller = BargeInController(
            player=mock_player,
            manager=mock_manager,
            tts=mock_tts,
        )

        controller.on_speech_started()

        mock_player.interrupt.assert_called_once()
        mock_manager.barge_in.assert_called_once()
        mock_tts.interrupt.assert_called_once()

    def test_acoustic_echo_canceller(self):
        """AcousticEchoCanceller should feed reference and process mic audio without crashing."""
        aec = AcousticEchoCanceller(AECConfig(filter_length=64))
        ref_audio = np.random.randn(512).astype(np.float32)
        mic_audio = ref_audio * 0.5 + np.random.randn(512).astype(np.float32) * 0.1

        aec.feed_reference(ref_audio, 16000)
        cleaned = aec.process(mic_audio, 16000)

        self.assertEqual(len(cleaned), 512)
        self.assertEqual(cleaned.dtype, np.float32)


class TestSharedMemoryBuffer(unittest.TestCase):
    def test_shared_memory_write_read(self):
        """SharedAudioBuffer should allow zero-copy raw PCM writes and reads."""
        buf = SharedAudioBuffer(name="test_voicechat_shm", capacity_samples=2048, create=True)
        try:
            samples = np.linspace(-1.0, 1.0, 512, dtype=np.float32)
            buf.write(samples, 16000)

            read_back, rate = buf.read_latest(512)
            self.assertEqual(rate, 16000)
            np.testing.assert_allclose(read_back, samples, rtol=1e-5, atol=1e-5)
        finally:
            buf.close()


class TestPreTTSTextSanitizer(unittest.TestCase):
    def test_sanitize_strips_markdown_links_code_urls_emojis_and_stage_directions(self) -> None:
        from services.conversation.src.sentence_gate import sanitize_for_tts

        self.assertEqual(sanitize_for_tts("**Hello** world!"), "Hello world!")
        self.assertEqual(
            sanitize_for_tts("*laughs* That is *really* cool [sighs]!"),
            "That is really cool!",
        )
        self.assertEqual(
            sanitize_for_tts("Check [OpenAI](https://openai.com) and https://example.com/foo `code` 🚀"),
            "Check OpenAI and code",
        )
        self.assertEqual(sanitize_for_tts("### Heading\n- First item"), "Heading First item")
        self.assertEqual(
            sanitize_for_tts("What's the weather in New Delhi, right now?"),
            "What's the weather in New Delhi, right now?",
        )

    def test_conversation_manager_speak_sanitizes_and_skips_empty(self) -> None:
        mock_stt = MagicMock()
        mock_llm = MagicMock()
        mock_tts = MagicMock()
        manager = ConversationManager(stt=mock_stt, llm=mock_llm, tts=mock_tts)

        manager._speak("**Great** news! 🎉")
        mock_tts.speak.assert_called_once_with("Great news!")

        mock_tts.speak.reset_mock()
        manager._speak("*laughs* [sighs] 🚀 https://example.com")
        mock_tts.speak.assert_not_called()

    def test_conversation_manager_clears_pending_generation_on_error(self) -> None:
        mock_stt = MagicMock()
        mock_llm = MagicMock()
        mock_tts = MagicMock()
        manager = ConversationManager(stt=mock_stt, llm=mock_llm, tts=mock_tts)

        manager._trigger_llm("Hi")
        self.assertTrue(manager._pending_generation)

        manager.on_generation_error("timeout")
        self.assertFalse(manager._pending_generation)

    def test_conversation_manager_caps_tool_notes_concisely(self) -> None:
        mock_stt = MagicMock()
        mock_llm = MagicMock()
        mock_tts = MagicMock()
        manager = ConversationManager(stt=mock_stt, llm=mock_llm, tts=mock_tts)

        manager.on_tool_started("duckduckgo_search", {"query": "weather"})
        manager.on_tool_completed("duckduckgo_search", "X" * 600)

        self.assertEqual(len(manager._tool_notes), 1)
        note = manager._tool_notes[0]
        self.assertLess(len(note), 260)
        self.assertIn("X" * 150, note)
        self.assertNotIn("X" * 151, note)

    def test_conversation_manager_does_not_prefix_tool_context_into_assistant_history(self) -> None:
        mock_stt = MagicMock()
        mock_llm = MagicMock()
        mock_tts = MagicMock()
        manager = ConversationManager(stt=mock_stt, llm=mock_llm, tts=mock_tts)

        manager._trigger_llm("Check Nvidia stock price")
        manager.on_tool_started("duckduckgo_search", {"query": "Nvidia stock price"})
        manager.on_tool_completed("duckduckgo_search", "Search results: ...")
        manager.on_generation_completed("Nvidia is trading at $134.85.")

        last_msg = manager._history[-1]
        self.assertEqual(last_msg.role, "assistant")
        self.assertEqual(last_msg.content, "Nvidia is trading at $134.85.")
        self.assertNotIn("(Tool context:", last_msg.content)
        self.assertEqual(manager._tool_notes, [])


if __name__ == "__main__":
    unittest.main()
