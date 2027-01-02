"""Local-first Hugging Face loading with CLI download progress hooks.

Models are loaded from the local Hugging Face cache without any network
request. Only when the local data is missing do we go online, enabling
Hugging Face's native tqdm progress bars and notifying any registered CLI
hooks so spinners don't obscure download status. Authentication tokens are
requested only if Hugging Face actually rejects the request as gated/401/403.
"""
from __future__ import annotations

import contextlib
import getpass
import logging
import os
import sys
import threading
from collections.abc import Iterator
from typing import Callable, TypeVar

from huggingface_hub import constants as hf_constants
from huggingface_hub import get_token

logger = logging.getLogger(__name__)

T = TypeVar("T")
_HF_LOAD_LOCK = threading.Lock()
_HOOKS_LOCK = threading.Lock()
_on_download_start: Callable[[str], None] | None = None
_on_download_end: Callable[[str, bool], None] | None = None

_AUTH_ERROR_MARKERS = (
    "401",
    "403",
    "gated",
    "unauthorized",
    "authentication",
    "access to model",
    "invalid token",
)


@contextlib.contextmanager
def hf_download_hooks(
    on_start: Callable[[str], None] | None = None,
    on_end: Callable[[str, bool], None] | None = None,
) -> Iterator[None]:
    """Temporarily register callbacks invoked around online Hugging Face downloads."""
    global _on_download_start, _on_download_end
    with _HOOKS_LOCK:
        prev_start, prev_end = _on_download_start, _on_download_end
        _on_download_start, _on_download_end = on_start, on_end
    try:
        yield
    finally:
        with _HOOKS_LOCK:
            _on_download_start, _on_download_end = prev_start, prev_end


def _set_offline(offline: bool) -> None:
    # huggingface_hub reads the flag at import time, so toggle both the
    # environment (for child code paths) and the already-imported constant.
    os.environ["HF_HUB_OFFLINE"] = "1" if offline else "0"
    hf_constants.HF_HUB_OFFLINE = offline


def _enable_hf_progress_bars() -> None:
    os.environ.pop("HF_HUB_DISABLE_PROGRESS_BARS", None)
    try:
        from huggingface_hub.utils import enable_progress_bars

        enable_progress_bars()
    except Exception:
        pass


def _is_auth_error(exc: BaseException) -> bool:
    """Return True if ``exc`` or its cause/context indicates a gated/auth error."""
    try:
        from huggingface_hub.utils import GatedRepoError, HfHubHTTPError
    except Exception:
        GatedRepoError = ()  # type: ignore[assignment,misc]
        HfHubHTTPError = ()  # type: ignore[assignment,misc]

    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if GatedRepoError and isinstance(cur, GatedRepoError):
            return True
        if HfHubHTTPError and isinstance(cur, HfHubHTTPError):
            status = getattr(getattr(cur, "response", None), "status_code", None)
            if status in (401, 403):
                return True
        msg = str(cur).lower()
        if any(marker in msg for marker in _AUTH_ERROR_MARKERS):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _ensure_token() -> None:
    """Make sure a token is available for the online request, if the user has one."""
    if get_token():
        return
    token = ""
    if sys.stdin is not None and sys.stdin.isatty():
        try:
            token = getpass.getpass(
                "Hugging Face token not found. Enter it (hidden, leave empty to continue without one): "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            token = ""
    else:
        logger.warning("No Hugging Face token found and no interactive terminal; continuing without one.")
    if token:
        os.environ["HF_TOKEN"] = token


def load_local_first(loader: Callable[[], T], *, description: str = "model") -> T:
    """Run ``loader`` offline first; if local data is missing, download with CLI status."""
    with _HF_LOAD_LOCK:
        previous = hf_constants.HF_HUB_OFFLINE
        _set_offline(True)
        try:
            result = loader()
            logger.info("Loaded %s from the local Hugging Face cache.", description)
            return result
        except (OSError, FileNotFoundError, RuntimeError, ValueError) as exc:
            logger.info(
                "Local model data not available for %s (%s: %s); downloading from Hugging Face.",
                description,
                type(exc).__name__,
                exc,
            )
        finally:
            _set_offline(previous)

        _enable_hf_progress_bars()
        with _HOOKS_LOCK:
            on_start, on_end = _on_download_start, _on_download_end

        if on_start is not None:
            try:
                on_start(description)
            except Exception:
                logger.debug("HF download on_start hook failed.", exc_info=True)

        success = False
        try:
            try:
                result = loader()
            except Exception as exc:
                if not _is_auth_error(exc):
                    raise
                logger.info(
                    "Hugging Face requires authentication for %s; requesting token.",
                    description,
                )
                _ensure_token()
                result = loader()
            success = True
            return result
        finally:
            if on_end is not None:
                try:
                    on_end(description, success)
                except Exception:
                    logger.debug("HF download on_end hook failed.", exc_info=True)
