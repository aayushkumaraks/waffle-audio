"""High-efficiency audio resampling using soxr or scipy.signal.resample_poly.

Avoids slower libraries like librosa and provides high-performance polyphase
down/up-sampling to preserve acoustic fidelity for STT/WebRTC.
"""

from __future__ import annotations

import logging
import math
import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)

_SOXR_AVAILABLE = False
try:
    import soxr
    _SOXR_AVAILABLE = True
except ImportError:
    pass

_SCIPY_AVAILABLE = False
try:
    from scipy.signal import resample_poly
    _SCIPY_AVAILABLE = True
except ImportError:
    pass


def resample_audio(
    audio: npt.NDArray[np.float32],
    src_rate: int,
    dst_rate: int,
) -> npt.NDArray[np.float32]:
    """Resample 1D float32 audio buffer from src_rate to dst_rate efficiently."""
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError(f"Sample rates must be positive (got src_rate={src_rate}, dst_rate={dst_rate}).")

    if src_rate == dst_rate or audio.size == 0:
        return audio

    flat = np.asarray(audio, dtype=np.float32).ravel()

    if _SOXR_AVAILABLE:
        try:
            return soxr.resample(flat, src_rate, dst_rate).astype(np.float32, copy=False)
        except Exception as exc:
            logger.debug("soxr resample failed, falling back: %s", exc)

    if _SCIPY_AVAILABLE:
        try:
            factor = math.gcd(src_rate, dst_rate)
            up = dst_rate // factor
            down = src_rate // factor
            return resample_poly(flat, up, down).astype(np.float32, copy=False)
        except Exception as exc:
            logger.debug("scipy resample_poly failed, falling back: %s", exc)

    # Fast linear interpolation fallback
    n_out = max(1, round(len(flat) * dst_rate / src_rate))
    return np.interp(
        np.linspace(0, len(flat) - 1, n_out),
        np.arange(len(flat)),
        flat,
    ).astype(np.float32)
