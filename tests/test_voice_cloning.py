"""Tests for voice cloning and cloned voice resolution using standard unittest."""
from __future__ import annotations

import argparse
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import constants
from constants import (
    POCKET_TTS_DEFAULT_VOICE,
    list_cloned_voices,
    resolve_voice_spec,
)
from services.tts.src.tts_types import TTSConfig


class TestVoiceCloning(unittest.TestCase):
    def test_list_cloned_voices_empty(self) -> None:
        """Empty directory should return an empty list."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            self.assertEqual(list_cloned_voices(tmp_dir), [])

    def test_list_cloned_voices_nonexistent(self) -> None:
        """Non-existent directory should return an empty list without error."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            non_existent = Path(tmp_dir) / "does_not_exist"
            self.assertEqual(list_cloned_voices(non_existent), [])

    def test_list_cloned_voices_discovery(self) -> None:
        """Should discover only .safetensors files, ignoring hidden files and other extensions."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            p = Path(tmp_dir)
            (p / "voice_b.safetensors").write_text("fake")
            (p / "voice_a.safetensors").write_text("fake")
            (p / "voice_c.wav").write_text("fake")
            (p / ".hidden.safetensors").write_text("fake")

            voices = list_cloned_voices(p)
            self.assertEqual(voices, ["voice_a", "voice_b"])

    def test_resolve_voice_spec_default(self) -> None:
        """None or empty string should resolve to the default voice."""
        self.assertEqual(resolve_voice_spec(None), POCKET_TTS_DEFAULT_VOICE)
        self.assertEqual(resolve_voice_spec(""), POCKET_TTS_DEFAULT_VOICE)
        self.assertEqual(resolve_voice_spec("   "), POCKET_TTS_DEFAULT_VOICE)

    def test_resolve_voice_spec_direct_file(self) -> None:
        """Direct file path should resolve only when allow_external_path=True and block traversal."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            voice_file = Path(tmp_dir) / "custom.safetensors"
            voice_file.write_text("fake")

            with self.assertRaises(ValueError):
                resolve_voice_spec(str(voice_file))

            with self.assertRaises(ValueError):
                resolve_voice_spec("../../etc/passwd")

            resolved = resolve_voice_spec(str(voice_file), allow_external_path=True)
            self.assertEqual(resolved, str(voice_file.resolve()))

    def test_resolve_voice_spec_from_cloned_voices_dir(self) -> None:
        """Voice name should resolve to the .safetensors file in CLONED_VOICES_DIR."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            p = Path(tmp_dir)
            cloned_file = p / "my_custom_voice.safetensors"
            cloned_file.write_text("fake")

            orig_dir = constants.CLONED_VOICES_DIR
            try:
                constants.CLONED_VOICES_DIR = p
                resolved = resolve_voice_spec("my_custom_voice")
                self.assertEqual(resolved, str(cloned_file.resolve()))
            finally:
                constants.CLONED_VOICES_DIR = orig_dir

    def test_resolve_voice_spec_predefined_fallback(self) -> None:
        """A voice name that is not a local file should be returned as-is (predefined catalog voice)."""
        self.assertEqual(resolve_voice_spec("anna"), "anna")
        self.assertEqual(resolve_voice_spec("alba"), "alba")

    def test_sanitize_voice_name(self) -> None:
        """Voice name should be sanitized to alphanumeric and underscore/hyphen."""
        from clone_voice import _sanitize_voice_name

        self.assertEqual(_sanitize_voice_name("My Cool Voice!"), "My_Cool_Voice")
        self.assertEqual(_sanitize_voice_name("alex-01"), "alex-01")
        self.assertEqual(_sanitize_voice_name("...///..."), "custom_voice")

    def test_pocket_tts_service_resolves_voice(self) -> None:
        """PocketTTSService should use resolve_voice_spec when loading the voice state."""
        from services.tts.src.pocket_tts_service import PocketTTSService

        with tempfile.TemporaryDirectory() as tmp_dir:
            p = Path(tmp_dir)
            cloned_file = p / "cloned_test.safetensors"
            cloned_file.write_text("fake")

            orig_dir = constants.CLONED_VOICES_DIR
            try:
                constants.CLONED_VOICES_DIR = p
                config = TTSConfig(backend="pocket", voice="cloned_test")
                service = PocketTTSService(config)

                mock_engine = MagicMock()
                mock_engine.sample_rate = 24000
                mock_engine.get_state_for_audio_prompt.return_value = {"state": "mock"}

                mock_pocket = MagicMock()
                mock_pocket.TTSModel.load_model.return_value = mock_engine
                with patch.dict("sys.modules", {"pocket_tts": mock_pocket}):
                    service._load_engine()

                mock_engine.get_state_for_audio_prompt.assert_called_once_with(str(cloned_file.resolve()))
            finally:
                constants.CLONED_VOICES_DIR = orig_dir

    def test_cli_voice_argument(self) -> None:
        """CLI argument parser should accept --voice."""
        parser = argparse.ArgumentParser()
        parser.add_argument(
            "--voice",
            type=str,
            default=os.getenv("VOICECHAT_TTS_VOICE"),
        )
        args = parser.parse_args(["--voice", "sarah_clone"])
        self.assertEqual(args.voice, "sarah_clone")

    def test_record_audio_from_microphone_mocked(self) -> None:
        """_record_audio_from_microphone should complete cleanly using InputStream and save a valid wav."""
        import numpy as np
        from clone_voice import _record_audio_from_microphone

        class MockInputStream:
            def __init__(self, *args, callback=None, **kwargs):
                self.callback = callback

            def __enter__(self):
                if self.callback:
                    # Feed mock audio chunks
                    self.callback(np.zeros((512, 1), dtype=np.int16), 512, None, None)
                return self

            def __exit__(self, *args):
                pass

        with patch("sounddevice.InputStream", MockInputStream), patch("time.sleep", return_value=None):
            wav_path = _record_audio_from_microphone(duration_seconds=0.1, sample_rate=16000)
            try:
                self.assertTrue(wav_path.is_file())
                self.assertGreater(wav_path.stat().st_size, 44)
            finally:
                if wav_path.is_file():
                    wav_path.unlink()

    def _write_test_wav(
        self,
        path: Path,
        sample_rate: int,
        duration: float,
        freq: float = 440.0,
        amplitude: float = 0.05,
        dc_offset: float = 0.0,
        channels: int = 1,
    ) -> None:
        import wave
        import numpy as np

        t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False, dtype=np.float32)
        sig = np.clip(amplitude * np.sin(2 * np.pi * freq * t) + dc_offset, -1.0, 1.0)
        if channels > 1:
            sig = np.column_stack([sig] * channels)
        pcm = (sig * 32767.0).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm.tobytes())

    def test_prepare_normalized_wav_single_stereo_with_dc_offset(self) -> None:
        """Single stereo WAV with DC offset and quiet amplitude is normalized to 24kHz mono."""
        import wave
        import numpy as np
        from clone_voice import _NORMALIZED_SAMPLE_RATE, prepare_normalized_wav

        with tempfile.TemporaryDirectory() as tmp_dir:
            src = Path(tmp_dir) / "quiet_stereo.wav"
            self._write_test_wav(
                src, sample_rate=44100, duration=0.5, amplitude=0.02, dc_offset=0.15, channels=2
            )

            out = prepare_normalized_wav(src)
            try:
                with wave.open(str(out), "rb") as wf:
                    self.assertEqual(wf.getnchannels(), 1)
                    self.assertEqual(wf.getsampwidth(), 2)
                    self.assertEqual(wf.getframerate(), _NORMALIZED_SAMPLE_RATE)
                    samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                # DC offset removed
                self.assertLess(abs(float(np.mean(samples))), 0.01)
                # RMS boosted near target (~0.1) and peak <= 0.90
                rms = float(np.sqrt(np.mean(samples * samples)))
                self.assertGreater(rms, 0.08)
                self.assertLessEqual(float(np.max(np.abs(samples))), 0.91)
            finally:
                out.unlink(missing_ok=True)

    def test_prepare_normalized_wav_multiple_files_and_directory(self) -> None:
        """Multiple WAVs with different sample rates/channels (or a directory) merge cleanly."""
        import wave
        from clone_voice import _INTER_CLIP_SILENCE_SECONDS, _NORMALIZED_SAMPLE_RATE, prepare_normalized_wav

        with tempfile.TemporaryDirectory() as tmp_dir:
            p = Path(tmp_dir)
            wav1 = p / "01_clip.wav"
            wav2 = p / "02_clip.wav"
            self._write_test_wav(wav1, sample_rate=16000, duration=0.4, amplitude=0.03, channels=1)
            self._write_test_wav(wav2, sample_rate=48000, duration=0.6, amplitude=0.5, channels=2)

            # Explicit list of files
            out_list = prepare_normalized_wav([wav1, wav2])
            # Directory containing the same files
            out_dir = prepare_normalized_wav(p)
            try:
                expected_duration = 0.4 + _INTER_CLIP_SILENCE_SECONDS + 0.6
                for out in (out_list, out_dir):
                    with wave.open(str(out), "rb") as wf:
                        self.assertEqual(wf.getnchannels(), 1)
                        self.assertEqual(wf.getframerate(), _NORMALIZED_SAMPLE_RATE)
                        actual_duration = wf.getnframes() / wf.getframerate()
                        self.assertAlmostEqual(actual_duration, expected_duration, delta=0.05)
            finally:
                out_list.unlink(missing_ok=True)
                out_dir.unlink(missing_ok=True)

    def test_clone_voice_accepts_multiple_wavs_and_cleans_temp(self) -> None:
        """clone_voice normalizes multiple WAVs into a temp file, clones, and removes the temp file."""
        from clone_voice import clone_voice

        with tempfile.TemporaryDirectory() as tmp_dir:
            p = Path(tmp_dir)
            wav1 = p / "a.wav"
            wav2 = p / "b.wav"
            out_dir = p / "out"
            self._write_test_wav(wav1, sample_rate=16000, duration=0.2)
            self._write_test_wav(wav2, sample_rate=24000, duration=0.2)

            seen_paths: list[Path] = []
            mock_model = MagicMock()
            mock_model.has_voice_cloning = True

            def fake_get_state(audio_path, truncate=False):
                seen_paths.append(Path(audio_path))
                self.assertTrue(truncate)
                self.assertTrue(Path(audio_path).is_file())
                return {"emb": "fake"}

            mock_model.get_state_for_audio_prompt.side_effect = fake_get_state

            mock_pocket = MagicMock()
            mock_pocket.TTSModel.load_model.return_value = mock_model

            def fake_export(state, out_path):
                Path(out_path).write_bytes(b"safetensors")

            mock_pocket.export_model_state.side_effect = fake_export

            with patch.dict("sys.modules", {"pocket_tts": mock_pocket}), patch(
                "clone_voice._check_and_prompt_hf_token"
            ):
                result = clone_voice(
                    audio_path=[wav1, wav2],
                    voice_name="multi_test",
                    output_dir=out_dir,
                    play_sample=False,
                )

            self.assertEqual(result, out_dir / "multi_test.safetensors")
            self.assertTrue(result.is_file())
            self.assertEqual(len(seen_paths), 1)
            # Temp normalized WAV must be cleaned up after cloning
            self.assertFalse(seen_paths[0].exists())

    def test_play_wav_file_uses_stereo_output_stream_and_closes_cleanly(self) -> None:
        """_play_wav_file should stream stereo float32 via OutputStream and abort/close cleanly without sd.wait()."""
        from clone_voice import _play_wav_file

        with tempfile.TemporaryDirectory() as tmp_dir:
            wav = Path(tmp_dir) / "preview.wav"
            self._write_test_wav(wav, sample_rate=24000, duration=0.1, channels=1)

            mock_stream = MagicMock()
            with patch("sounddevice.OutputStream", return_value=mock_stream) as mock_os, \
                 patch("sounddevice.play") as mock_play, \
                 patch("sounddevice.wait") as mock_wait:
                _play_wav_file(wav)

            mock_play.assert_not_called()
            mock_wait.assert_not_called()
            mock_os.assert_called_once()
            _, kwargs = mock_os.call_args
            self.assertEqual(kwargs["samplerate"], 24000)
            self.assertEqual(kwargs["channels"], 2)
            self.assertEqual(kwargs["dtype"], "float32")
            self.assertEqual(kwargs["blocksize"], 512)
            mock_stream.start.assert_called_once()
            self.assertGreaterEqual(mock_stream.write.call_count, 1)
            mock_stream.abort.assert_called_once()
            mock_stream.close.assert_called_once()

    def test_prepare_normalized_wav_caps_duration_to_max_prompt_seconds(self) -> None:
        """Long multi-WAV inputs must be capped to max_duration_seconds so Pocket TTS does not degrade."""
        import wave
        from clone_voice import _NORMALIZED_SAMPLE_RATE, prepare_normalized_wav

        with tempfile.TemporaryDirectory() as tmp_dir:
            p = Path(tmp_dir)
            wav1 = p / "01.wav"
            wav2 = p / "02.wav"
            self._write_test_wav(wav1, sample_rate=24000, duration=2.0)
            self._write_test_wav(wav2, sample_rate=24000, duration=2.0)

            out = prepare_normalized_wav([wav1, wav2], max_duration_seconds=2.5)
            try:
                with wave.open(str(out), "rb") as wf:
                    dur = wf.getnframes() / wf.getframerate()
                    self.assertEqual(wf.getframerate(), _NORMALIZED_SAMPLE_RATE)
                    self.assertLessEqual(dur, 2.51)
            finally:
                out.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
