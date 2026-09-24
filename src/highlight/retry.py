"""Classify and retry transient / suspect failures for overnight jobs."""

from __future__ import annotations

import errno
import re
import subprocess
import time
from pathlib import Path
from typing import Callable, TypeVar

from highlight.config import OperationCancelled, check_cancelled

T = TypeVar("T")

ProgressCb = Callable[[str], None] | None

JOB_AUTO_RETRY_MAX = 5
# Long cooldowns so a rate-limit / Gemini outage can clear overnight.
JOB_RETRY_DELAYS_SEC: tuple[float, ...] = (60.0, 180.0, 600.0, 900.0, 900.0)

_TRANSIENT_TEXT = re.compile(
    r"timed?\s*out|timeout|unavailable|connection\s*(reset|refused|aborted)|"
    r"temporarily|try\s*again|rate[\s_-]?limit|resource\s*exhausted|"
    r"internal\s*error|server\s*error|broken\s*pipe|eof\s*occurred|"
    r"ssl|network|dns|name\s*resolution|winerror\s*1005[4-8]|"
    r"http\s*5\d\d|status\s*5\d\d|\b429\b",
    re.I,
)
_SUSPECT_TEXT = re.compile(
    r"gemini\s+не\s+ответил|не\s+нашла\s+интересных\s+моментов|"
    r"пустая\s+расшифровка|не\s+осталось\s+клипов|"
    r"expecting\s+value|вернул\s+не\s+объект\s+json|"
    r"empty\s*(answer|response)|битый\s+ответ",
    re.I,
)
_HARD_FATAL_TEXT = re.compile(
    r"invalid_grant|нужна\s+ссылка|нет\s+файла\s+для\s+загрузки|"
    r"нет\s+title\.txt|нет\s+highlight\.json|нет\s+yt_oauth|"
    r"одного\s+api\s+key\s+недостаточно|oauth-клиент|"
    r"остановлено\s+пользователем",
    re.I,
)
# ffmpeg / NVENC flakes that often clear on a second pass
_SOFT_FFMPEG_CODES = frozenset({1, 69, 137, 139, 143, 255})


def _msg(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def is_hard_fatal(exc: BaseException) -> bool:
    if isinstance(exc, OperationCancelled):
        return True
    if isinstance(exc, KeyboardInterrupt):
        return True
    text = _msg(exc)
    if _HARD_FATAL_TEXT.search(text):
        return True
    # Missing local input that the user must fix — not a network blip.
    if isinstance(exc, FileNotFoundError):
        return True
    return False


def is_transient(exc: BaseException) -> bool:
    if is_hard_fatal(exc):
        return False
    if isinstance(exc, (TimeoutError, ConnectionError, BrokenPipeError, InterruptedError)):
        return True
    if isinstance(exc, OSError):
        if exc.errno in {
            errno.ECONNRESET,
            errno.ECONNREFUSED,
            errno.ECONNABORTED,
            errno.ETIMEDOUT,
            errno.EPIPE,
            getattr(errno, "WSAECONNRESET", -1),
            getattr(errno, "WSAETIMEDOUT", -1),
        }:
            return True
    if isinstance(exc, subprocess.CalledProcessError):
        if int(getattr(exc, "returncode", 0) or 0) in _SOFT_FFMPEG_CODES:
            return True
        err = f"{exc.stderr or ''}{exc.output or ''}{_msg(exc)}"
        if _TRANSIENT_TEXT.search(err):
            return True
        return False
    # googleapiclient HttpError — status on resp
    status = getattr(getattr(exc, "resp", None), "status", None)
    try:
        code = int(status) if status is not None else 0
    except (TypeError, ValueError):
        code = 0
    if code in {408, 429} or code >= 500:
        return True
    return bool(_TRANSIENT_TEXT.search(_msg(exc)))


def is_suspect(exc: BaseException) -> bool:
    """Looks logical but often follows network / empty Gemini answers."""
    if is_hard_fatal(exc) or is_transient(exc):
        return False
    return bool(_SUSPECT_TEXT.search(_msg(exc)))


def should_auto_retry_job(exc: BaseException) -> bool:
    if is_hard_fatal(exc):
        return False
    return is_transient(exc) or is_suspect(exc)


def job_retry_delay(attempt: int) -> float:
    """Seconds to wait before job-level attempt `attempt` (0-based)."""
    if attempt < 0:
        attempt = 0
    if attempt < len(JOB_RETRY_DELAYS_SEC):
        return float(JOB_RETRY_DELAYS_SEC[attempt])
    return float(JOB_RETRY_DELAYS_SEC[-1])


def retry_call(
    fn: Callable[[], T],
    *,
    attempts: int = 5,
    base: float = 4.0,
    label: str = "",
    on_progress: ProgressCb = None,
) -> T:
    """Short operational retries for clear transient failures."""
    last: BaseException | None = None
    total = max(1, int(attempts))
    for i in range(total):
        check_cancelled()
        try:
            return fn()
        except Exception as exc:
            last = exc
            if is_hard_fatal(exc) or not is_transient(exc):
                raise
            if i + 1 >= total:
                break
            wait = min(60.0, base * (2**i))
            tag = f"{label}: " if label else ""
            if on_progress:
                on_progress(
                    f"{tag}временный сбой ({i + 1}/{total}), повтор через {wait:.0f}с: {exc}"
                )
            # Interruptible sleep
            end = time.monotonic() + wait
            while time.monotonic() < end:
                check_cancelled()
                time.sleep(min(0.5, max(0.0, end - time.monotonic())))
    assert last is not None
    raise last


def invalidate_stage_artifacts(work: Path, exc: BaseException) -> list[str]:
    """Drop stage caches that may be empty/corrupt; keep ASR/wav."""
    work = Path(work)
    if not work.is_dir():
        return []
    msg = _msg(exc).lower()
    names: list[str] = []
    if any(
        w in msg
        for w in (
            "интересных моментов",
            "gemini",
            "кандидат",
            "не осталось клипов",
            "expecting value",
            "json",
        )
    ):
        names.extend(["candidates.json", "hooks.json"])
    if "hook" in msg or "холодн" in msg:
        if "hooks.json" not in names:
            names.append("hooks.json")
    removed: list[str] = []
    for name in names:
        path = work / name
        if path.is_file():
            try:
                path.unlink()
                removed.append(name)
            except OSError:
                pass
    return removed
