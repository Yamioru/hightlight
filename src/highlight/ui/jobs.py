from __future__ import annotations

import re
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")

ProgressCb = Callable[[str], None]


@dataclass
class Job:
    id: str
    kind: str
    label: str
    status: str = "queued"
    error: str = ""
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    result: dict[str, Any] = field(default_factory=dict)
    log: deque[str] = field(default_factory=lambda: deque(maxlen=4000))
    _cv: threading.Condition = field(default_factory=threading.Condition)
    _run: Callable[[ProgressCb], dict[str, Any] | None] | None = None

    def emit(self, line: str) -> None:
        text = (line or "").strip()
        if not text:
            return
        with self._cv:
            self.log.append(text)
            self._cv.notify_all()

    def snapshot(self, offset: int = 0) -> tuple[list[str], str, str]:
        with self._cv:
            lines = list(self.log)
            return lines[offset:], self.status, self.error

    def to_dict(self) -> dict[str, Any]:
        lines, status, error = self.snapshot()
        return {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "status": status,
            "error": error,
            "created": self.created,
            "started": self.started,
            "finished": self.finished,
            "result": self.result,
            "log_tail": lines[-40:],
            "log_lines": len(lines),
        }


class _LogIO:
    encoding = "utf-8"
    closed = False

    def __init__(self, emit: ProgressCb, fallback: Any | None = None) -> None:
        self._emit = emit
        self._fallback = fallback
        self._buf = ""

    def write(self, data: Any) -> int:
        if data is None:
            return 0
        text = data if isinstance(data, str) else data.decode("utf-8", "replace")
        if self._fallback is not None:
            try:
                self._fallback.write(text)
            except Exception:
                pass
        self._buf += text.replace("\r\n", "\n").replace("\r", "\n")
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            cleaned = _ANSI.sub("", line).strip()
            if cleaned:
                self._emit(cleaned)
        return len(data) if not isinstance(data, str) else len(data)

    def flush(self) -> None:
        if self._buf.strip():
            cleaned = _ANSI.sub("", self._buf).strip()
            self._buf = ""
            if cleaned:
                self._emit(cleaned)
        if self._fallback is not None:
            try:
                self._fallback.flush()
            except Exception:
                pass

    def isatty(self) -> bool:
        return False

    def fileno(self) -> int:
        if self._fallback is not None and hasattr(self._fallback, "fileno"):
            return int(self._fallback.fileno())
        raise OSError("no fileno")


class JobRunner:
    """Single worker: GPU jobs (ASR / SDXL / ffmpeg) must not overlap."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._order: deque[str] = deque(maxlen=40)
        self._queue: deque[str] = deque()
        self._cv = threading.Condition(self._lock)
        self._current: str | None = None
        self._thread = threading.Thread(target=self._loop, name="highlight-jobs", daemon=True)
        self._thread.start()

    def submit(
        self,
        kind: str,
        label: str,
        run: Callable[[ProgressCb], dict[str, Any] | None],
    ) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], kind=kind, label=label)
        job._run = run
        with self._cv:
            self._jobs[job.id] = job
            self._order.append(job.id)
            self._queue.append(job.id)
            self._cv.notify_all()
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def current(self) -> Job | None:
        with self._lock:
            if not self._current:
                return None
            return self._jobs.get(self._current)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            ids = list(self._order)
            queued = list(self._queue)
            current = self._current
        out: list[dict[str, Any]] = []
        for jid in reversed(ids):
            job = self.get(jid)
            if job is None:
                continue
            row = job.to_dict()
            row["queued"] = jid in queued
            row["running"] = jid == current
            out.append(row)
        return out

    def _loop(self) -> None:
        while True:
            with self._cv:
                while not self._queue:
                    self._cv.wait()
                job_id = self._queue.popleft()
                job = self._jobs.get(job_id)
                self._current = job_id
            if job is None or job._run is None:
                with self._lock:
                    self._current = None
                continue
            self._execute(job)
            with self._lock:
                self._current = None
                self._cv.notify_all()

    def _execute(self, job: Job) -> None:
        job.status = "running"
        job.started = time.time()
        job.emit(f"— {job.label}")
        log_io = _LogIO(job.emit, fallback=None)
        old_out, old_err = sys.stdout, sys.stderr
        patched: list[tuple[Any, Any]] = []
        try:
            sys.stdout = log_io  # type: ignore[assignment]
            sys.stderr = log_io  # type: ignore[assignment]
            try:
                import highlight.pipeline as pipe

                patched.append((pipe.console, pipe.console.file))
                pipe.console.file = log_io
            except Exception:
                pass
            result = job._run(job.emit)
            if result:
                job.result = result
            job.status = "ok"
            job.emit("готово")
        except Exception as exc:
            job.status = "error"
            job.error = str(exc)
            job.emit(f"ОШИБКА: {exc}")
        finally:
            for console, old_file in patched:
                try:
                    console.file = old_file
                except Exception:
                    pass
            sys.stdout = old_out
            sys.stderr = old_err
            job.finished = time.time()
            with job._cv:
                job._cv.notify_all()
            job._run = None


def wait_job_lines(job: Job, offset: int, timeout: float = 1.0) -> tuple[list[str], str, str]:
    with job._cv:
        if len(job.log) <= offset and job.status in {"queued", "running"}:
            job._cv.wait(timeout=timeout)
        lines = list(job.log)
        return lines[offset:], job.status, job.error


# --- job bodies (lazy-import heavy modules) ---


def run_assemble(
    *,
    url: str,
    output_root: Path,
    quality: int,
    keep_plan: bool,
    from_cache: bool,
    no_short: bool,
    no_cover: bool,
    skip_download: bool,
    duration: int,
    video_encoder: str = "gpu",
) -> Callable[[ProgressCb], dict[str, Any]]:
    def _run(log: ProgressCb) -> dict[str, Any]:
        from highlight.config import video_encoder_scope, which_ffmpeg
        from highlight.pipeline import run_pipeline

        which_ffmpeg()
        with video_encoder_scope(video_encoder):
            run_pipeline(
                url,
                duration_min=duration,
                modes=["mix"],
                skip_download=skip_download,
                from_cache=from_cache,
                no_cover=no_cover,
                burn_subs=False,
                output_root=output_root,
                quality=quality,
                keep_plan=keep_plan,
                no_short=no_short,
            )
        return {"ok": True}

    return _run


def run_short(
    *,
    output_root: Path,
    stream_id: str,
    quality: int,
    fresh: bool,
    skip_download: bool,
    no_cover: bool,
    highlight_id: str | None,
    video_encoder: str = "gpu",
) -> Callable[[ProgressCb], dict[str, Any]]:
    def _run(log: ProgressCb) -> dict[str, Any]:
        from highlight.config import video_encoder_scope, which_ffmpeg
        from highlight.shorts import build_short, resolve_highlight_dir

        which_ffmpeg()
        highlight = resolve_highlight_dir(stream_id, output_root)
        if not (highlight / "highlight.json").is_file():
            raise RuntimeError(f"Нет highlight.json в {highlight}")
        with video_encoder_scope(video_encoder):
            out = build_short(
                highlight,
                work=highlight.parent,
                quality=quality,
                fresh=fresh,
                skip_download=skip_download,
                no_cover=no_cover,
                highlight_yt_id=highlight_id or None,
                on_progress=log,
            )
        return {"out": str(out)}

    return _run


def run_covers(*, output_root: Path, stream_id: str) -> Callable[[ProgressCb], dict[str, Any]]:
    def _run(log: ProgressCb) -> dict[str, Any]:
        from highlight.covers_ab import generate_cover_variants
        from highlight.shorts import resolve_highlight_dir

        highlight = resolve_highlight_dir(stream_id, output_root)
        paths = generate_cover_variants(highlight, on_progress=log)
        return {"count": len(paths)}

    return _run


def run_package(
    *,
    video_id: str,
    title_file: Path,
    cover: Path | None,
    dry_run: bool,
    fresh: bool,
    no_cover: bool,
    force_login: bool,
) -> Callable[[ProgressCb], dict[str, Any]]:
    def _run(log: ProgressCb) -> dict[str, Any]:
        from highlight.shorts import highlight_dir_from_title, sync_short_highlight_link
        from highlight.yt_localize import localize_video_from_title_file

        locs = localize_video_from_title_file(
            video_id,
            title_file,
            dry_run=dry_run,
            force_login=force_login,
            fresh=fresh,
            cover=None if no_cover else cover,
            upload_cover=not no_cover,
            on_progress=log,
        )
        hl_dir, is_short_title = highlight_dir_from_title(title_file)
        if hl_dir is not None and not is_short_title:
            synced = sync_short_highlight_link(hl_dir, video_id)
            if synced is not None:
                log(f"ссылка в шортсе → {synced}")
        return {"locales": len(locs), "video_id": video_id}

    return _run


def run_upload(
    *,
    media: Path,
    title_file: Path,
    privacy: str,
    cover: Path | None,
    is_highlight: bool,
    highlight_dir: Path,
    package: bool,
) -> Callable[[ProgressCb], dict[str, Any]]:
    def _run(log: ProgressCb) -> dict[str, Any]:
        from highlight.yt_upload import upload_and_package

        vid = upload_and_package(
            media,
            title_file,
            privacy=privacy,
            cover=cover,
            is_highlight=is_highlight,
            highlight_dir=highlight_dir if is_highlight else None,
            package=package,
            on_progress=log,
        )
        return {"video_id": vid, "url": f"https://youtu.be/{vid}"}

    return _run


def run_yt_login() -> Callable[[ProgressCb], dict[str, Any]]:
    def _run(log: ProgressCb) -> dict[str, Any]:
        from highlight.yt_upload import channel_me

        log("откроется браузер для Google OAuth…")
        me = channel_me(force_login=True)
        log(f"канал: {me.get('title') or me.get('id')}")
        return me

    return _run
