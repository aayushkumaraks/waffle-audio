"""Unit tests for services/audio/src/audio_player.py audio output and playback listener system."""
from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from services.audio.src.audio_player import AudioPlaybackListener, AudioPlayer


class TestAudioPlayer(unittest.TestCase):
    def test_audio_player_listener_management(self) -> None:
        player = AudioPlayer()

        class DummyListener(AudioPlaybackListener):
            def on_playback_started(self) -> None:
                pass

            def on_playback_text_updated(self, text: str) -> None:
                pass

            def on_playback_completed(self) -> None:
                pass

        listener = DummyListener()
        player.add_playback_listener(listener)
        self.assertIn(listener, player._playback_listeners)

        player.remove_playback_listener(listener)
        self.assertNotIn(listener, player._playback_listeners)

    def test_audio_player_monitor_management(self) -> None:
        player = AudioPlayer()
        cb = MagicMock()
        player.add_playback_monitor(cb)
        self.assertIn(cb, player._monitor_callbacks)

        player.remove_playback_monitor(cb)
        self.assertNotIn(cb, player._monitor_callbacks)

    def test_is_playing_states(self) -> None:
        player = AudioPlayer()
        self.assertFalse(player.is_playing)

        player.on_synthesis_started()
        self.assertTrue(player.is_playing)

        player.on_synthesis_completed()
        self.assertFalse(player.is_playing)

        # Upstream busy check
        player.set_upstream_busy(lambda: True)
        self.assertTrue(player.is_playing)

        player.set_upstream_busy(lambda: False)
        self.assertFalse(player.is_playing)

    def test_interrupt_clears_queue_and_resets(self) -> None:
        player = AudioPlayer()
        player.on_synthesis_started()
        chunk = np.zeros(512, dtype=np.float32)
        player.on_audio_chunk(chunk, 24000, "hello")
        self.assertFalse(player._playback_queue.empty())

        player.interrupt()
        self.assertTrue(player._playback_queue.empty())
        self.assertFalse(player.is_playing)

    @patch("sounddevice.OutputStream")
    def test_start_stop_lifecycle(self, mock_output_stream: MagicMock) -> None:
        player = AudioPlayer()
        player.start()
        self.assertIsNotNone(player._worker_thread)
        self.assertTrue(player._worker_thread.is_alive())

        player.stop()
        self.assertIsNone(player._worker_thread)

    @patch("sounddevice.OutputStream")
    def test_backpressure_preserves_all_chunks_in_order(self, mock_output_stream: MagicMock) -> None:
        """Long TTS responses must apply backpressure instead of dropping audio chunks."""
        import threading

        played_values: list[float] = []
        done = threading.Event()
        total_chunks = 10

        def fake_write(stereo_buf) -> None:
            played_values.append(float(stereo_buf[0, 0]))
            if len(played_values) >= total_chunks:
                done.set()

        mock_stream = MagicMock()
        mock_stream.write.side_effect = fake_write
        mock_output_stream.return_value = mock_stream

        player = AudioPlayer(max_queue_size=2)
        player.start()
        try:
            for i in range(total_chunks):
                chunk = np.full(64, float(i), dtype=np.float32)
                player.on_audio_chunk(chunk, 24000, f"chunk {i}")
            self.assertTrue(done.wait(timeout=3.0), "Timed out waiting for all chunks to play")
            self.assertEqual(played_values, [float(i) for i in range(total_chunks)])
        finally:
            player.stop()

    def test_interrupt_unblocks_full_queue_enqueue(self) -> None:
        """Calling interrupt() while on_audio_chunk is blocked on a full queue unblocks promptly."""
        import threading
        import time

        player = AudioPlayer(max_queue_size=1)
        chunk = np.zeros(64, dtype=np.float32)
        player.on_audio_chunk(chunk, 24000, "first")

        started = threading.Event()
        unblocked = threading.Event()

        def producer() -> None:
            started.set()
            player.on_audio_chunk(chunk, 24000, "second")
            unblocked.set()

        t = threading.Thread(target=producer, daemon=True)
        t.start()
        self.assertTrue(started.wait(timeout=1.0))
        time.sleep(0.05)  # allow producer to block on full queue
        # Trigger interrupt while producer is blocked on full queue
        player.interrupt()
        self.assertTrue(unblocked.wait(timeout=1.0), "Producer remained blocked after interrupt()")
        self.assertTrue(player._playback_queue.empty())

    def test_play_pcm_enqueues_and_respects_barge_in_interrupt(self) -> None:
        """play_pcm() enqueues cached filler PCM and interrupt() clears it and bumps generation."""
        player = AudioPlayer()
        chunk = np.ones(240, dtype=np.float32)
        gen_before = player._generation

        player.play_pcm(chunk, 24000, text="let me check.")
        self.assertFalse(player._playback_queue.empty())

        player.interrupt()
        self.assertTrue(player._playback_queue.empty())
        self.assertGreater(player._generation, gen_before)


if __name__ == "__main__":
    unittest.main()
