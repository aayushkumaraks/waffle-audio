"""Zero-copy shared memory audio buffer for multi-process isolation.

Allows transferring raw NumPy float32 PCM audio buffers across Python processes
using multiprocessing.shared_memory without JSON, base64, or TCP socket overhead.
"""

from __future__ import annotations

import logging
import os
import secrets
import threading
import time
from multiprocessing import shared_memory

import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)

AudioBuffer = npt.NDArray[np.float32]

# Header layout (5 x int32 = 20 bytes):
# [0]: write_idx
# [1]: sample_rate
# [2]: unread_samples
# [3]: capacity_samples
# [4]: seqlock counter (odd = write in progress, even = consistent snapshot)
_HEADER_FIELDS = 5
_HEADER_BYTES = _HEADER_FIELDS * 4
_MAX_SEQLOCK_RETRIES = 100


class SharedAudioBuffer:
    """Zero-copy ring buffer backed by POSIX shared memory with seqlock synchronization."""

    def __init__(
        self,
        name: str | None = None,
        capacity_samples: int = 16000 * 5,  # 5 seconds @ 16kHz
        create: bool = False,
    ) -> None:
        if capacity_samples <= 0:
            raise ValueError("capacity_samples must be positive.")

        self.name = name or f"waffle_audio_{os.getpid()}_{secrets.token_hex(4)}"
        self.capacity_samples = capacity_samples
        self.bytes_size = capacity_samples * 4  # float32 = 4 bytes
        self._is_creator = create
        self._write_lock = threading.Lock()
        self._closed = False
        self._header: npt.NDArray[np.int32] | None = None
        self._audio_data: npt.NDArray[np.float32] | None = None

        if create:
            self._shm = shared_memory.SharedMemory(
                name=self.name,
                create=True,
                size=self.bytes_size + _HEADER_BYTES,
            )
        else:
            self._shm = shared_memory.SharedMemory(name=self.name)

        try:
            self._header = np.ndarray(
                (_HEADER_FIELDS,),
                dtype=np.int32,
                buffer=self._shm.buf[:_HEADER_BYTES],
            )
            if create:
                self._header[0] = 0  # write_idx
                self._header[1] = 16000  # sample_rate
                self._header[2] = 0  # unread_samples
                self._header[3] = capacity_samples
                self._header[4] = 0  # seqlock
            else:
                stored_cap = int(self._header[3])
                if stored_cap > 0 and stored_cap != capacity_samples:
                    self.capacity_samples = stored_cap
                    self.bytes_size = stored_cap * 4

            self._audio_data = np.ndarray(
                (self.capacity_samples,),
                dtype=np.float32,
                buffer=self._shm.buf[_HEADER_BYTES : _HEADER_BYTES + self.bytes_size],
            )
            if create:
                self._audio_data.fill(0.0)
        except Exception:
            self.close()
            raise

    def __enter__(self) -> "SharedAudioBuffer":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def write(self, audio: AudioBuffer, sample_rate: int = 16000) -> None:
        """Write raw audio frames directly into shared memory under seqlock protection."""
        if self._closed or self._header is None or self._audio_data is None:
            raise RuntimeError("SharedAudioBuffer is closed.")

        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        flat = arr.ravel()
        n = len(flat)
        if n == 0 or n > self.capacity_samples:
            return

        with self._write_lock:
            seq = int(self._header[4])
            # Mark write in progress (odd)
            self._header[4] = (seq + 1) & 0x7FFFFFFF

            w_idx = int(self._header[0])
            end_idx = w_idx + n
            if end_idx <= self.capacity_samples:
                self._audio_data[w_idx:end_idx] = flat
            else:
                first = self.capacity_samples - w_idx
                self._audio_data[w_idx:] = flat[:first]
                self._audio_data[: n - first] = flat[first:]

            self._header[0] = end_idx % self.capacity_samples
            self._header[1] = sample_rate
            self._header[2] = min(self.capacity_samples, int(self._header[2]) + n)

            # Mark write complete (even)
            self._header[4] = (seq + 2) & 0x7FFFFFFF

    def read_latest(self, n_samples: int) -> tuple[AudioBuffer, int]:
        """Read a consistent snapshot of the latest n_samples from shared memory."""
        if self._closed or self._header is None or self._audio_data is None:
            raise RuntimeError("SharedAudioBuffer is closed.")

        if n_samples <= 0:
            return np.zeros(0, dtype=np.float32), int(self._header[1])

        n = min(n_samples, self.capacity_samples)

        for _ in range(_MAX_SEQLOCK_RETRIES):
            seq1 = int(self._header[4])
            if seq1 & 1:
                time.sleep(0)
                continue

            w_idx = int(self._header[0])
            sample_rate = int(self._header[1])
            start_idx = (w_idx - n) % self.capacity_samples
            if start_idx + n <= self.capacity_samples:
                out = self._audio_data[start_idx : start_idx + n].copy()
            else:
                first = self.capacity_samples - start_idx
                out = np.concatenate(
                    (self._audio_data[start_idx:], self._audio_data[: n - first])
                )

            seq2 = int(self._header[4])
            if seq1 == seq2:
                return out, sample_rate
            time.sleep(0)

        raise RuntimeError("SharedAudioBuffer read exceeded seqlock retry limit.")

    def close(self) -> None:
        """Release NumPy views, close shared memory handle, and unlink if creator."""
        if self._closed:
            return
        self._closed = True

        # Drop exported memoryview references BEFORE closing mmap to avoid BufferError
        self._audio_data = None
        self._header = None

        try:
            self._shm.close()
        except Exception as exc:
            logger.warning("Failed to close shared memory %s: %s", self.name, exc)
        finally:
            if self._is_creator:
                try:
                    self._shm.unlink()
                except FileNotFoundError:
                    pass
                except Exception as exc:
                    logger.warning("Failed to unlink shared memory %s: %s", self.name, exc)
