"""Centralized logging configuration for Waffle Audio.

Sets up robust, unbuffered file logging to the logs/ directory:
- logs/voicechat.log: Comprehensive application execution log
- logs/benchmark.log: Dedicated benchmark cards and cumulative averages
- Suppresses excessive third-party noise while preserving all pipeline timings
"""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from constants import is_benchmark_enabled

_DEFAULT_MAX_LOG_BYTES = 10 * 1024 * 1024  # 10 MB
_DEFAULT_BACKUP_COUNT = 3


class FlushingFileHandler(RotatingFileHandler):
    """RotatingFileHandler that flushes immediately after every emit so logs appear in real-time."""

    def __init__(
        self,
        filename: str | Path,
        mode: str = "a",
        maxBytes: int = _DEFAULT_MAX_LOG_BYTES,
        backupCount: int = _DEFAULT_BACKUP_COUNT,
        encoding: str | None = "utf-8",
        delay: bool = False,
    ) -> None:
        super().__init__(
            filename,
            mode=mode,
            maxBytes=maxBytes,
            backupCount=backupCount,
            encoding=encoding,
            delay=delay,
        )

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.flush()


def setup_app_logging(
    log_dir: str | Path = "logs",
    level: int = logging.INFO,
    main_log_file: str = "voicechat.log",
    benchmark_log_file: str = "benchmark.log",
    benchmark_enabled: bool | None = None,
) -> list[logging.Handler]:
    """Initialize rotating file logging for the application and benchmark systems."""
    is_bm = is_benchmark_enabled() if benchmark_enabled is None else bool(benchmark_enabled)
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    voicechat_log = (log_path / main_log_file).resolve()
    benchmark_log = (log_path / benchmark_log_file).resolve()

    formatter = logging.Formatter(
        "%(asctime)s.%(msecs)03d [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    handlers: list[logging.Handler] = []
    logging._acquireLock()
    try:
        # 1. Configure root logger
        root = logging.getLogger()
        root.setLevel(level)

        # Remove and close any stale FileHandlers pointing to the same main log file
        for h in list(root.handlers):
            if isinstance(h, logging.FileHandler):
                base_filename = getattr(h, "baseFilename", "")
                if base_filename and Path(base_filename).resolve() == voicechat_log:
                    root.removeHandler(h)
                    h.close()

        main_handler = FlushingFileHandler(voicechat_log, encoding="utf-8")
        main_handler.setLevel(level)
        main_handler.setFormatter(formatter)
        root.addHandler(main_handler)
        handlers.append(main_handler)

        # 2. Configure dedicated benchmark logger (only if benchmark is enabled)
        bm_logger = logging.getLogger("waffle.benchmark")
        bm_logger.setLevel(logging.INFO if is_bm else logging.WARNING)
        bm_logger.propagate = False

        for h in list(bm_logger.handlers):
            bm_logger.removeHandler(h)
            h.close()

        if is_bm:
            bm_handler = FlushingFileHandler(benchmark_log, encoding="utf-8")
            bm_handler.setLevel(logging.INFO)
            bm_handler.setFormatter(logging.Formatter("%(message)s"))
            bm_logger.addHandler(bm_handler)
            handlers.append(bm_handler)

        for name in [
            "httpx",
            "httpcore",
            "onnxruntime",
            "moonshine_voice",
            "urllib3",
            "pocket_tts",
            "kokoro_onnx",
            "asyncio",
            "multipart",
        ]:
            logging.getLogger(name).setLevel(logging.WARNING)
    finally:
        logging._releaseLock()

    return handlers
