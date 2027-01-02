"""Unit tests for services/tts modules: types, hf_cache, base, pocket, kokoro, and tts_service."""
from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from services.tts.src.tts_types import (
    ServiceAlreadyStarted,
    ServiceNotStarted,
    TTSConfig,
    TTSListener,
)
from services.tts.src.hf_cache import load_local_first
from services.tts.src.tts_service import TTSService, _normalize_backend


class TestTTSTypesAndCache(unittest.TestCase):
    def test_tts_config_defaults(self) -> None:
        cfg = TTSConfig()
        self.assertEqual(cfg.speed, 1.0)
        self.assertEqual(cfg.queue_size, 16)

    def test_normalize_backend(self) -> None:
        self.assertEqual(_normalize_backend("kokoro"), "kokoro")
        self.assertEqual(_normalize_backend("kokoro_onnx"), "kokoro")
        self.assertEqual(_normalize_backend("pocket"), "pocket")
        self.assertEqual(_normalize_backend("pocket_tts"), "pocket")
        self.assertEqual(_normalize_backend("qwen"), "qwen")
        self.assertEqual(_normalize_backend("qwen3"), "qwen")
        self.assertEqual(_normalize_backend("qwen_tts"), "qwen")
        self.assertEqual(_normalize_backend("qwen3_tts"), "qwen")
        self.assertEqual(_normalize_backend("qwen3-tts"), "qwen")
        self.assertEqual(_normalize_backend("qwen-tts"), "qwen")
        self.assertEqual(_normalize_backend(""), "pocket")
        self.assertEqual(_normalize_backend(None), "pocket")

    def test_hf_cache_load_local_first_success(self) -> None:
        loader = MagicMock(return_value="model_instance")
        result = load_local_first(loader)
        self.assertEqual(result, "model_instance")
        self.assertEqual(loader.call_count, 1)

    def test_hf_cache_load_local_first_retry_online(self) -> None:
        calls = 0

        def flaky_loader():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("Local cache missing")
            return "online_model"

        with patch("services.tts.src.hf_cache._ensure_token"):
            result = load_local_first(flaky_loader)
            self.assertEqual(result, "online_model")
            self.assertEqual(calls, 2)

    def test_hf_cache_public_download_skips_token_prompt_and_fires_hooks(self) -> None:
        from services.tts.src.hf_cache import hf_download_hooks

        calls = 0
        started: list[str] = []
        ended: list[tuple[str, bool]] = []

        def loader():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise OSError("not cached")
            return "model"

        with (
            patch("services.tts.src.hf_cache._ensure_token") as mock_token,
            patch("huggingface_hub.utils.enable_progress_bars") as mock_enable_pb,
            hf_download_hooks(
                on_start=lambda desc: started.append(desc),
                on_end=lambda desc, ok: ended.append((desc, ok)),
            ),
        ):
            result = load_local_first(loader, description="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice")

        self.assertEqual(result, "model")
        self.assertEqual(calls, 2)
        mock_token.assert_not_called()
        mock_enable_pb.assert_called_once()
        self.assertEqual(started, ["Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"])
        self.assertEqual(ended, [("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", True)])

    def test_hf_cache_gated_error_prompts_token_and_retries(self) -> None:
        from services.tts.src.hf_cache import hf_download_hooks

        calls = 0
        started: list[str] = []
        ended: list[tuple[str, bool]] = []

        def loader():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise OSError("not cached")
            if calls == 2:
                raise RuntimeError("401 Client Error: Unauthorized - gated repo")
            return "gated_model"

        with (
            patch("services.tts.src.hf_cache._ensure_token") as mock_token,
            patch("huggingface_hub.utils.enable_progress_bars"),
            hf_download_hooks(
                on_start=lambda desc: started.append(desc),
                on_end=lambda desc, ok: ended.append((desc, ok)),
            ),
        ):
            result = load_local_first(loader, description="Pocket TTS")

        self.assertEqual(result, "gated_model")
        self.assertEqual(calls, 3)
        mock_token.assert_called_once()
        self.assertEqual(started, ["Pocket TTS"])
        self.assertEqual(ended, [("Pocket TTS", True)])

    def test_hf_cache_non_auth_online_error_fires_on_end_false_and_reraises(self) -> None:
        from services.tts.src.hf_cache import hf_download_hooks

        calls = 0
        ended: list[tuple[str, bool]] = []

        def loader():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise OSError("not cached")
            raise OSError("Network unreachable")

        with (
            patch("services.tts.src.hf_cache._ensure_token") as mock_token,
            patch("huggingface_hub.utils.enable_progress_bars"),
            hf_download_hooks(on_end=lambda desc, ok: ended.append((desc, ok))),
        ):
            with self.assertRaises(OSError):
                load_local_first(loader, description="Qwen3-TTS")

        mock_token.assert_not_called()
        self.assertEqual(ended, [("Qwen3-TTS", False)])

    def test_hf_cache_offline_hit_does_not_fire_download_hooks(self) -> None:
        from services.tts.src.hf_cache import hf_download_hooks

        started: list[str] = []
        ended: list[tuple[str, bool]] = []

        with hf_download_hooks(
            on_start=lambda desc: started.append(desc),
            on_end=lambda desc, ok: ended.append((desc, ok)),
        ):
            result = load_local_first(lambda: "cached", description="Qwen3-TTS")

        self.assertEqual(result, "cached")
        self.assertEqual(started, [])
        self.assertEqual(ended, [])


class TestTTSServiceFactory(unittest.TestCase):
    @patch("services.tts.src.pocket_tts_service.PocketTTSService.__init__", return_value=None)
    def test_factory_creates_pocket_by_default(self, mock_pocket_init: MagicMock) -> None:
        service = TTSService(TTSConfig(backend="pocket"))
        from services.tts.src.pocket_tts_service import PocketTTSService
        self.assertIsInstance(service, PocketTTSService)

    @patch("services.tts.src.kokoro_tts_service.KokoroTTSService.__init__", return_value=None)
    def test_factory_creates_kokoro_when_requested(self, mock_kokoro_init: MagicMock) -> None:
        service = TTSService(TTSConfig(backend="kokoro"))
        from services.tts.src.kokoro_tts_service import KokoroTTSService
        self.assertIsInstance(service, KokoroTTSService)

    @patch("services.tts.src.qwen_tts_service.QwenTTSService.__init__", return_value=None)
    def test_factory_creates_qwen_when_requested(self, mock_qwen_init: MagicMock) -> None:
        service = TTSService(TTSConfig(backend="qwen"))
        from services.tts.src.tts_service import QwenTTSService
        self.assertIsInstance(service, QwenTTSService)

    def test_factory_invalid_backend_raises_error(self) -> None:
        with self.assertRaises(ValueError):
            TTSService(TTSConfig(backend="unsupported_engine"))


class TestQwenTTSService(unittest.TestCase):
    def _make_fake_tensor(self, values: list[float]):
        arr = np.array(values, dtype=np.float32)

        class FakeTensor:
            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return arr

        return FakeTensor()

    def test_speaker_and_language_normalization(self) -> None:
        from services.tts.src.qwen_tts_service import _resolve_language, _resolve_speaker

        self.assertEqual(_resolve_speaker("ryan"), "Ryan")
        self.assertEqual(_resolve_speaker("ono_anna"), "Ono_Anna")
        # Pocket TTS default voice "anna" falls back gracefully to default Qwen speaker ("Ryan")
        self.assertEqual(_resolve_speaker("anna"), "Ryan")
        self.assertEqual(_resolve_speaker(None), "Ryan")

        self.assertEqual(_resolve_language("en"), "English")
        self.assertEqual(_resolve_language("en-us"), "English")
        self.assertEqual(_resolve_language("english"), "English")
        self.assertEqual(_resolve_language("ja"), "Japanese")
        self.assertEqual(_resolve_language(None), "English")

    def test_lifecycle_not_started_and_stop(self) -> None:
        from services.tts.src.qwen_tts_service import QwenTTSService

        service = QwenTTSService(TTSConfig(backend="qwen"))
        with self.assertRaises(ServiceNotStarted):
            service.synthesize_direct("Hello before start")

    def test_faster_qwen3_tts_streaming_3tuple_and_2tuple(self) -> None:
        import sys
        import types
        from services.tts.src.qwen_tts_service import QwenTTSService

        fake_engine = MagicMock()
        fake_engine.generate_custom_voice_streaming.return_value = iter([
            (self._make_fake_tensor([0.1, 0.2]), 24000, {"chunk_index": 0}),
            (np.array([[0.3, 0.4]], dtype=np.float32), 24000),
        ])

        fake_cls = MagicMock()
        fake_cls.from_pretrained.return_value = fake_engine
        fake_mod = types.SimpleNamespace(FasterQwen3TTS=fake_cls)

        with (
            patch.dict(sys.modules, {"faster_qwen3_tts": fake_mod}),
            patch("services.tts.src.qwen_tts_service._patch_qwen_mimi_compat"),
            patch(
                "services.tts.src.qwen_tts_service._resolve_device_and_dtype",
                return_value=("cuda", "bfloat16"),
            ),
            patch("services.tts.src.qwen_tts_service.load_local_first", side_effect=lambda fn, **kw: fn()),
        ):
            service = QwenTTSService(TTSConfig(backend="qwen", voice="ryan", language="en-us"))
            service.start()
            try:
                fake_cls.from_pretrained.assert_called_once()
                self.assertEqual(
                    fake_cls.from_pretrained.call_args.args[0],
                    "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
                )
                audio, rate = service.synthesize_direct("Hello world")
                self.assertEqual(rate, 24000)
                self.assertEqual(audio.dtype, np.float32)
                self.assertEqual(audio.ndim, 1)
                np.testing.assert_allclose(audio, [0.1, 0.2, 0.3, 0.4], atol=1e-6)
                kwargs = fake_engine.generate_custom_voice_streaming.call_args.kwargs
                self.assertEqual(kwargs["speaker"], "Ryan")
                self.assertEqual(kwargs["language"], "English")
                self.assertEqual(kwargs["text"], "Hello world")
            finally:
                service.stop()

        self.assertIsNone(service._engine)

    def test_official_qwen_tts_fallback_custom_voice(self) -> None:
        import builtins
        import sys
        import types
        from services.tts.src.qwen_tts_service import QwenTTSService

        fake_engine = MagicMock()
        fake_engine.generate_custom_voice.return_value = (
            [np.zeros(12000, dtype=np.float32)],
            24000,
        )
        fake_cls = MagicMock()
        fake_cls.from_pretrained.return_value = fake_engine
        fake_qwen_mod = types.SimpleNamespace(Qwen3TTSModel=fake_cls)

        real_import = builtins.__import__

        def block_faster(name, *args, **kwargs):
            if name == "faster_qwen3_tts":
                raise ImportError("No module named 'faster_qwen3_tts'")
            return real_import(name, *args, **kwargs)

        with (
            patch.dict(sys.modules, {"qwen_tts": fake_qwen_mod}),
            patch("services.tts.src.qwen_tts_service._patch_qwen_mimi_compat"),
            patch(
                "services.tts.src.qwen_tts_service._resolve_device_and_dtype",
                return_value=("cpu", "float32"),
            ),
            patch("builtins.__import__", side_effect=block_faster),
            patch("services.tts.src.qwen_tts_service.load_local_first", side_effect=lambda fn, **kw: fn()),
        ):
            service = QwenTTSService(TTSConfig(backend="qwen", voice="serena"))
            service.start()
            try:
                audio, rate = service.synthesize_direct("Fallback test")
                self.assertEqual(rate, 24000)
                self.assertEqual(len(audio), 12000)
                fake_engine.generate_custom_voice.assert_called_once()
                # Verify chunking into <= 200ms slices (4800 samples @ 24kHz)
                chunks, _ = service._stream_audio("Fallback test")
                chunk_sizes = [len(c) for c in chunks]
                self.assertTrue(len(chunk_sizes) >= 2)
                self.assertTrue(all(s <= 4800 for s in chunk_sizes))
            finally:
                service.stop()

    def test_cpu_device_skips_faster_and_uses_official_qwen_tts(self) -> None:
        import sys
        import types
        from services.tts.src.qwen_tts_service import QwenTTSService

        fake_faster_cls = MagicMock()
        fake_faster_mod = types.SimpleNamespace(FasterQwen3TTS=fake_faster_cls)

        fake_official_engine = MagicMock()
        fake_official_engine.generate_custom_voice.return_value = (
            [np.zeros(4800, dtype=np.float32)],
            24000,
        )
        fake_official_cls = MagicMock()
        fake_official_cls.from_pretrained.return_value = fake_official_engine
        fake_official_mod = types.SimpleNamespace(Qwen3TTSModel=fake_official_cls)

        with (
            patch.dict(
                sys.modules,
                {"faster_qwen3_tts": fake_faster_mod, "qwen_tts": fake_official_mod},
            ),
            patch("services.tts.src.qwen_tts_service._patch_qwen_mimi_compat"),
            patch(
                "services.tts.src.qwen_tts_service._resolve_device_and_dtype",
                return_value=("cpu", "float32"),
            ),
            patch("services.tts.src.qwen_tts_service.load_local_first", side_effect=lambda fn, **kw: fn()),
        ):
            service = QwenTTSService(TTSConfig(backend="qwen", voice="ryan"))
            service.start()
            try:
                fake_faster_cls.from_pretrained.assert_not_called()
                fake_official_cls.from_pretrained.assert_called_once()
                audio, rate = service.synthesize_direct("CPU fallback")
                self.assertEqual(rate, 24000)
                self.assertEqual(len(audio), 4800)
            finally:
                service.stop()

    def test_missing_qwen_dependencies_raises_actionable_error(self) -> None:
        import builtins
        from services.tts.src.qwen_tts_service import QwenTTSService
        from services.tts.src.tts_types import TTSServiceError

        real_import = builtins.__import__

        def block_both(name, *args, **kwargs):
            if name in {"faster_qwen3_tts", "qwen_tts"}:
                raise ImportError(f"No module named '{name}'")
            return real_import(name, *args, **kwargs)

        with (
            patch(
                "services.tts.src.qwen_tts_service._resolve_device_and_dtype",
                return_value=("cpu", "float32"),
            ),
            patch("builtins.__import__", side_effect=block_both),
        ):
            service = QwenTTSService(TTSConfig(backend="qwen"))
            with self.assertRaises(TTSServiceError) as ctx:
                service.start()
            self.assertIn("uv sync", str(ctx.exception))

    def test_qwen_load_does_not_recurse_under_rich_status_proxy(self) -> None:
        import contextlib
        import io
        import sys
        import types
        from rich.console import Console
        from services.tts.src.qwen_tts_service import QwenTTSService

        class _FilteredStdout:
            def __init__(self, stream, suppress_substrings):
                self._stream = stream
                self._suppress = suppress_substrings

            def write(self, data):
                if any(s in data for s in self._suppress):
                    return len(data)
                return self._stream.write(data)

            def flush(self):
                return self._stream.flush()

        @contextlib.contextmanager
        def fake_suppress_flash_attn_warning():
            filtered = _FilteredStdout(
                sys.stdout,
                suppress_substrings=("flash-attn is not installed",),
            )
            with contextlib.redirect_stdout(filtered):
                yield

        fake_engine = MagicMock()

        def fake_from_pretrained(*args, **kwargs):
            with fake_suppress_flash_attn_warning():
                print("********")
                print("Warning: flash-attn is not installed.")
                print("********")
            return fake_engine

        fake_cls = MagicMock()
        fake_cls.from_pretrained.side_effect = fake_from_pretrained
        fake_mod = types.SimpleNamespace(FasterQwen3TTS=fake_cls)

        buf = io.StringIO()
        orig_stdout = sys.stdout
        sys.stdout = buf
        try:
            console = Console(force_terminal=True)
            status = console.status("Loading...")
            status.start()
            try:
                with (
                    patch.dict(sys.modules, {"faster_qwen3_tts": fake_mod}),
                    patch("services.tts.src.qwen_tts_service._patch_qwen_mimi_compat"),
                    patch(
                        "services.tts.src.qwen_tts_service._resolve_device_and_dtype",
                        return_value=("cuda", "bfloat16"),
                    ),
                    patch(
                        "services.tts.src.qwen_tts_service.load_local_first",
                        side_effect=lambda fn, **kw: fn(),
                    ),
                ):
                    service = QwenTTSService(TTSConfig(backend="qwen"))
                    service.start()
                    service.stop()
            finally:
                status.stop()
        finally:
            sys.stdout = orig_stdout

        fake_cls.from_pretrained.assert_called_once()

    def test_patch_qwen_mimi_compat_allows_setting_readonly_properties(self) -> None:
        from services.tts.src.qwen_tts_service import _patch_qwen_mimi_compat

        class DummyBase:
            decoder = None

            @property
            def upsample(self):
                return None if self.decoder is None else self.decoder.upsample

            @property
            def decoder_transformer(self):
                return None if self.decoder is None else self.decoder.decoder_transformer

        class DummyEncoder(DummyBase):
            def __init__(self) -> None:
                self.upsample = None
                self.decoder_transformer = None
                self.decoder = None

        with self.assertRaises(AttributeError):
            DummyEncoder()

        _patch_qwen_mimi_compat(DummyBase, DummyEncoder)
        enc = DummyEncoder()
        self.assertIsNone(enc.upsample)
        self.assertIsNone(enc.decoder_transformer)

    def test_safe_default_rope_parameters_reads_rope_parameters_dict(self) -> None:
        import types
        from services.tts.src.qwen_tts_service import _safe_default_rope_parameters

        # Config with rope_theta nested in rope_parameters (transformers 5.x MimiEncoderConfig)
        cfg_v5 = types.SimpleNamespace(
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
            hidden_size=512,
            num_attention_heads=8,
        )
        inv_freq_v5, scale_v5 = _safe_default_rope_parameters(cfg_v5)
        self.assertEqual(scale_v5, 1.0)
        self.assertEqual(tuple(inv_freq_v5.shape), (32,))
        self.assertTrue(bool(inv_freq_v5.isfinite().all().item()))

        # Config with top-level rope_theta (legacy)
        cfg_legacy = types.SimpleNamespace(
            rope_theta=10000.0,
            rope_parameters=None,
            hidden_size=512,
            num_attention_heads=8,
        )
        inv_freq_legacy, scale_legacy = _safe_default_rope_parameters(cfg_legacy)
        self.assertEqual(scale_legacy, 1.0)
        self.assertEqual(tuple(inv_freq_legacy.shape), (32,))
        self.assertTrue(bool(inv_freq_legacy.isfinite().all().item()))


class TestBaseTTSServicePlumbing(unittest.TestCase):
    def test_base_tts_service_lifecycle_and_interrupt(self) -> None:
        from services.tts.src.base_tts_service import BaseTTSService

        class MockConcreteTTS(BaseTTSService):
            def _load_engine(self) -> None:
                pass

            def _unload_engine(self) -> None:
                pass

            def _stream_audio(self, text: str):
                return iter([np.zeros(240, dtype=np.float32)]), 24000

        service = MockConcreteTTS(TTSConfig(queue_size=2))

        # Not started errors
        with self.assertRaises(ServiceNotStarted):
            service.speak("hello")
        with self.assertRaises(ServiceNotStarted):
            service.stop()

        service.start()
        self.assertTrue(service._started)

        # Double start raises ServiceAlreadyStarted
        with self.assertRaises(ServiceAlreadyStarted):
            service.start()

        # Listeners
        class DummyListener(TTSListener):
            def on_synthesis_started(self) -> None:
                pass

            def on_audio_chunk(self, audio, sample_rate: int, text: str = "") -> None:
                pass

            def on_synthesis_completed(self) -> None:
                pass

        listener = DummyListener()
        service.add_listener(listener)
        self.assertIn(listener, service._listeners)
        service.remove_listener(listener)
        self.assertNotIn(listener, service._listeners)

        # Direct synthesis
        audio, rate = service.synthesize_direct("Quick test")
        self.assertEqual(rate, 24000)
        self.assertEqual(len(audio), 240)

        # Interrupt clears speech queue
        service.speak("Queued speech")
        service.interrupt()
        self.assertEqual(service._speech_queue.qsize(), 0)

        service.stop()
        self.assertFalse(service._started)


class TestTTSApp(unittest.TestCase):
    def test_completion_listener(self) -> None:
        from services.tts.app import _CompletionListener
        listener = _CompletionListener()
        self.assertFalse(listener.completed.is_set())
        listener.on_synthesis_started()
        listener.on_audio_chunk(np.zeros(100), 24000)
        self.assertEqual(listener.chunk_count, 1)
        listener.on_synthesis_completed()
        self.assertTrue(listener.completed.is_set())


if __name__ == "__main__":
    unittest.main()
