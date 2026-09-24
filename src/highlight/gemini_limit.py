from __future__ import annotations

import re
import threading
import time
from highlight.config import check_cancelled


Kind = str  # "rpm" | "rpd" | "tpm"

_RETRY_IN = re.compile(
    r"retry(?:\s+in|\s+after)?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*(ms|s|sec|secs|second|seconds)?",
    re.I,
)
_RETRY_DELAY = re.compile(r"retrydelay[\"'\s:=]+(\d+(?:\.\d+)?)s?", re.I)


def is_quota_error(exc: BaseException) -> bool:
    code = getattr(exc, "code", None)
    if code == 429:
        return True
    msg = str(exc).lower()
    return (
        "429" in msg
        or "resource exhausted" in msg
        or "resource_exhausted" in msg
        or "quota" in msg
    )


def retry_after_s(exc: BaseException) -> float | None:
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else None
    if headers:
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if raw:
            try:
                return max(0.0, float(raw))
            except (TypeError, ValueError):
                pass
    blob = str(exc)
    details = getattr(exc, "details", None)
    if details is not None:
        blob = f"{blob} {details}"
    found = _RETRY_DELAY.search(blob) or _RETRY_IN.search(blob)
    if not found:
        return None
    value = float(found.group(1))
    unit = "s"
    if (found.lastindex or 0) >= 2 and found.group(2):
        unit = found.group(2).lower()
    if unit == "ms":
        value /= 1000.0
    return max(0.0, value)


def classify_quota(exc: BaseException) -> tuple[Kind, float] | None:
    """RPM/RPD/TPM + how long to skip this model. None if not a quota error."""
    if not is_quota_error(exc):
        return None
    msg = str(exc).lower()
    details = getattr(exc, "details", None)
    if details is not None:
        msg = f"{msg} {str(details).lower()}"
    compact = msg.replace("-", "").replace("_", "").replace(" ", "")
    retry = retry_after_s(exc)
    daily = any(
        token in compact
        for token in ("perday", "requestsperday", "rpd", "dailyquota", "perdayper")
    )
    per_min = any(
        token in compact
        for token in ("perminute", "requestsperminute", "rpm", "tokensperminute", "tpm")
    )
    if daily and not per_min:
        return "rpd", retry if retry and retry > 0 else 6 * 3600.0
    if "token" in compact and per_min:
        return "tpm", _rpm_wait(retry)
    if daily and retry is not None and retry > 180:
        return "rpd", retry
    return "rpm", _rpm_wait(retry)


def _rpm_wait(retry: float | None) -> float:
    if retry is None:
        return 55.0
    return max(5.0, min(retry + 1.0, 90.0))


class ModelLimitGate:
    """Skip a model while its per-minute window is empty; revive when it opens."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cool_until: dict[str, float] = {}
        self._dead: dict[str, str] = {}

    def reset(self) -> None:
        with self._lock:
            self._cool_until.clear()
            self._dead.clear()

    def block(self, model: str, kind: Kind, seconds: float) -> None:
        if kind == "rpd":
            with self._lock:
                self._dead[model] = "rpd"
            return
        until = time.monotonic() + max(0.0, seconds)
        with self._lock:
            self._cool_until[model] = max(self._cool_until.get(model, 0.0), until)

    def skip_missing(self, model: str) -> None:
        with self._lock:
            self._dead[model] = "missing"

    def ready(self, models: tuple[str, ...] | list[str]) -> list[str]:
        now = time.monotonic()
        with self._lock:
            return [
                name
                for name in models
                if name not in self._dead and self._cool_until.get(name, 0.0) <= now
            ]

    def wait_s(self, models: tuple[str, ...] | list[str]) -> float | None:
        now = time.monotonic()
        with self._lock:
            waits: list[float] = []
            for name in models:
                if name in self._dead:
                    continue
                left = self._cool_until.get(name, 0.0) - now
                if left <= 0:
                    return 0.0
                waits.append(left)
            return min(waits) if waits else None


GATE = ModelLimitGate()


def sleep_until(seconds: float) -> None:
    end = time.monotonic() + max(0.0, seconds)
    while True:
        check_cancelled()
        left = end - time.monotonic()
        if left <= 0:
            return
        time.sleep(min(1.0, left))


def next_fallback(models: tuple[str, ...] | list[str], current: str) -> str | None:
    ready = GATE.ready(models)
    for name in ready:
        if name != current:
            return name
    return None
