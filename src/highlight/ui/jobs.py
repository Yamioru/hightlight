from __future__ import annotations

import json
import re
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_RESUMABLE_KINDS = frozenset({"run", "short_draft", "short", "shortlist"})
_AUTO_RETRY_KINDS = frozenset({"run", "short_draft", "short", "shortlist", "upload", "package"})
_LOG_STAMP = re.compile(r"^\[\d{2}:\d{2}:\d{2}\]\s")
try:
    _MSK = ZoneInfo("Europe/Moscow")
except Exception:
    _MSK = timezone(timedelta(hours=3))
_ASYNCIO_NOISE = re.compile(
    r"ProactorBasePipeTransport|_call_connection_lost|WinError 10054|"
    r"Exception in callback |asyncio[/\\](?:events|proactor_events)\.py",
    re.I,
)

ProgressCb = Callable[[str], None]


def _log_clock() -> str:
    return datetime.now(_MSK).strftime("%H:%M:%S")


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
    params: dict[str, Any] = field(default_factory=dict)
    cancel_requested: bool = False
    log: deque[str] = field(default_factory=lambda: deque(maxlen=4000))
    _cv: threading.Condition = field(default_factory=threading.Condition)
    _run: Callable[[ProgressCb], dict[str, Any] | None] | None = None
    _cancel: threading.Event = field(default_factory=threading.Event)
    _persist: Callable[[], None] | None = None

    def emit(self, line: str) -> None:
        text = (line or "").strip()
        if not text or _ASYNCIO_NOISE.search(text):
            return
        if not _LOG_STAMP.match(text):
            text = f"[{_log_clock()}] {text}"
        with self._cv:
            self.log.append(text)
            self._cv.notify_all()
        if self._persist is not None:
            self._persist()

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
            "params": self.params,
            "cancel_requested": self.cancel_requested,
            "can_resume": self.kind in _RESUMABLE_KINDS
            and bool(self.params)
            and status in {"error", "cancelled", "interrupted"},
            "log_tail": lines[-40:],
            "log_lines": len(lines),
        }

    def stream_id(self) -> str:
        params = self.params or {}
        sid = str(params.get("stream_id") or "").strip()
        if sid:
            return sid
        url = str(params.get("url") or "").strip()
        if url:
            from highlight.youtube import video_id_from_url

            return str(video_id_from_url(url) or "").strip()
        return str((self.result or {}).get("stream_id") or "").strip()

    def persistent_dict(self) -> dict[str, Any]:
        data = self.to_dict()
        data["log"] = list(self.log)[-4000:]
        return data


class _LogIO:
    encoding = "utf-8"
    closed = False

    def __init__(self, emit: ProgressCb, fallback: Any | None = None) -> None:
        self._emit = emit
        self._fallback = fallback
        self._buf = ""
        self._skip_asyncio = 0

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
            if not cleaned:
                continue
            if _ASYNCIO_NOISE.search(cleaned) or (
                self._skip_asyncio > 0
                and (
                    cleaned.startswith("File ")
                    or cleaned.startswith("self.")
                    or cleaned.startswith("Traceback")
                    or cleaned.startswith("handle:")
                    or cleaned.startswith("ConnectionResetError")
                )
            ):
                self._skip_asyncio = 12
                if "ConnectionResetError" in cleaned or "WinError 10054" in cleaned:
                    self._skip_asyncio = 0
                continue
            self._skip_asyncio = 0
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

    def __init__(self, storage_dir: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._order: deque[str] = deque(maxlen=40)
        self._queue: deque[str] = deque()
        self._cv = threading.Condition(self._lock)
        self._current: str | None = None
        self._root = storage_dir.expanduser().resolve() if storage_dir is not None else None
        self._storage = (
            self._root / ".ui_jobs.json" if self._root is not None else None
        )
        self._persist_lock = threading.Lock()
        self._last_persist = 0.0
        self._load()
        self._thread = threading.Thread(target=self._loop, name="highlight-jobs", daemon=True)
        self._thread.start()

    def submit(
        self,
        kind: str,
        label: str,
        run: Callable[[ProgressCb], dict[str, Any] | None],
        params: dict[str, Any] | None = None,
        job_id: str | None = None,
    ) -> Job:
        jid = (job_id or "").strip() or uuid.uuid4().hex[:12]
        if not re.fullmatch(r"[a-f0-9]{8,16}", jid):
            jid = uuid.uuid4().hex[:12]
        job = Job(
            id=jid,
            kind=kind,
            label=label,
            params=dict(params or {}),
        )
        job._run = run
        job._persist = self._persist_throttled
        with self._cv:
            if job.id in self._jobs:
                job.id = uuid.uuid4().hex[:12]
            self._jobs[job.id] = job
            self._order.append(job.id)
            self._queue.append(job.id)
            current_id = self._current
            waiting_ids = list(self._queue)
            self._cv.notify_all()
        current = self._jobs.get(current_id) if current_id else None
        waiting = [self._jobs[jid] for jid in waiting_ids if jid in self._jobs]
        pos = next((i for i, item in enumerate(waiting) if item.id == job.id), 0) + 1
        if current is not None and current.id != job.id and current.status == "running":
            extra = [item.label for item in waiting if item.id not in {job.id, current.id}]
            more = f", ещё: {', '.join(extra)}" if extra else ""
            current.emit(f"очередь: {job.label} (позиция {pos}){more}")
            job.emit(
                f"ожидание очереди ({pos}/{len(waiting)}): сейчас «{current.label}»"
            )
        elif len(waiting) > 1:
            job.emit(f"ожидание очереди ({pos}/{len(waiting)})")
        self._persist()
        return job

    def cancel(self, job_id: str) -> Job | None:
        with self._cv:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job_id in self._queue:
                self._queue.remove(job_id)
                job.status = "cancelled"
                job.cancel_requested = True
                job.finished = time.time()
                job.log.append("остановлено до запуска")
                with job._cv:
                    job._cv.notify_all()
            elif self._current == job_id and job.status == "running":
                job.cancel_requested = True
                job._cancel.set()
                job.log.append("останавливаю на ближайшей безопасной точке…")
                with job._cv:
                    job._cv.notify_all()
            self._cv.notify_all()
        self._persist()
        return job

    def force_cancel(self, job_id: str) -> Job | None:
        """Persist cancellation before the hosting process is terminated."""
        with self._cv:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job_id in self._queue:
                self._queue.remove(job_id)
            if job.status in {"queued", "running"}:
                job.cancel_requested = True
                job._cancel.set()
                job.status = "cancelled"
                job.error = ""
                job.finished = time.time()
                job.log.append(
                    "принудительно остановлено — UI-сервер перезапускается"
                )
                with job._cv:
                    job._cv.notify_all()
            self._cv.notify_all()
        self._persist()
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def current(self) -> Job | None:
        with self._lock:
            if not self._current:
                return None
            return self._jobs.get(self._current)

    def active_jobs(self) -> list[Job]:
        with self._lock:
            ids: list[str] = []
            if self._current:
                ids.append(self._current)
            ids.extend(jid for jid in self._queue if jid != self._current)
            return [self._jobs[jid] for jid in ids if jid in self._jobs]

    def active_job_for_stream(self, stream_id: str) -> Job | None:
        sid = (stream_id or "").strip()
        if not sid:
            return None
        for job in self.active_jobs():
            if job.stream_id() == sid:
                return job
            if sid in (job.label or ""):
                return job
        return None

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
            self._persist()

    def _execute(self, job: Job) -> None:
        job.status = "running"
        job.started = time.time()
        job.finished = None
        job.error = ""
        self._persist()
        queued_already = any("ожидание очереди" in line for line in job.log)
        with self._lock:
            waiting = [
                self._jobs[jid].label
                for jid in self._queue
                if jid in self._jobs
            ]
        used = int(job.params.get("_auto_retries") or 0)
        if used:
            job.emit(f"— {job.label} (повтор {used})")
        elif queued_already or waiting:
            extra = f"; ещё ждут: {', '.join(waiting)}" if waiting else ""
            job.emit(f"— {job.label} (из очереди{extra})")
        else:
            job.emit(f"— {job.label}")

        def progress(line: str) -> None:
            job.emit(line)
            if job._cancel.is_set():
                from highlight.config import OperationCancelled

                raise OperationCancelled("Остановлено пользователем")

        log_io = _LogIO(progress, fallback=None)
        old_out, old_err = sys.stdout, sys.stderr
        patched: list[tuple[Any, Any]] = []
        retrying = False
        try:
            sys.stdout = log_io  # type: ignore[assignment]
            sys.stderr = log_io  # type: ignore[assignment]
            try:
                import highlight.pipeline as pipe

                patched.append((pipe.console, pipe.console.file))
                pipe.console.file = log_io
            except Exception:
                pass
            from highlight.config import cancellation_scope

            with cancellation_scope(job._cancel):
                if job._cancel.is_set():
                    from highlight.config import OperationCancelled

                    raise OperationCancelled("Остановлено пользователем")
                result = job._run(progress)
            if result:
                job.result = result
            if job._cancel.is_set():
                from highlight.config import OperationCancelled

                raise OperationCancelled("Остановлено пользователем")
            job.status = "ok"
            job.emit("готово")
        except Exception as exc:
            if job._cancel.is_set():
                job.status = "cancelled"
                job.error = ""
                job.emit("остановлено")
            elif self._schedule_auto_retry(job, exc):
                retrying = True
            elif job.status == "cancelled" or job._cancel.is_set():
                # Cancelled while waiting for an auto-retry cooldown.
                job.status = "cancelled"
                job.error = ""
            else:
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
            if not retrying:
                job.finished = time.time()
                job._run = None
            # Сначала сохраняем на диск, потом будим ожидающих: тот, кто
            # дождался job.finished, должен видеть финальный статус в файле.
            self._persist()
            with job._cv:
                job._cv.notify_all()

    def _work_dir_for(self, job: Job) -> Path | None:
        if self._root is None:
            return None
        sid = job.stream_id()
        if sid:
            return self._root / sid
        return None

    def _rebuild_run(
        self, job: Job
    ) -> Callable[[ProgressCb], dict[str, Any] | None] | None:
        """Rebuild runner from params so from_cache / flags take effect."""
        if self._root is None:
            return None
        params = job.params
        kind = job.kind
        try:
            if kind == "run":
                url = str(params.get("url") or "").strip()
                if not url:
                    return None
                return run_assemble(
                    url=url,
                    output_root=self._root,
                    quality=int(params.get("quality") or 1080),
                    keep_plan=bool(params.get("keep_plan")),
                    from_cache=bool(params.get("from_cache")),
                    no_short=bool(params.get("no_short")),
                    no_cover=bool(params.get("no_cover")),
                    skip_download=bool(params.get("skip_download")),
                    video_encoder=str(params.get("video_encoder") or "gpu"),
                    asr_engine=str(params.get("asr_engine") or "whisper"),
                )
            if kind == "short_draft":
                sid = str(params.get("stream_id") or "").strip()
                if not sid:
                    return None
                return run_short_draft(
                    output_root=self._root,
                    stream_id=sid,
                    video_encoder=str(params.get("video_encoder") or "gpu"),
                    asr_engine=str(params.get("asr_engine") or "whisper"),
                    skip_done=bool(params.get("skip_done", True)),
                )
            if kind == "short":
                sid = str(params.get("stream_id") or "").strip()
                if not sid:
                    return None
                ranks = params.get("selected_ranks") or []
                return run_short(
                    output_root=self._root,
                    stream_id=sid,
                    quality=int(params.get("quality") or 1080),
                    fresh=bool(params.get("fresh")),
                    skip_download=bool(params.get("skip_download")),
                    no_cover=bool(params.get("no_cover")),
                    highlight_id=params.get("highlight_id"),
                    selected_ranks=[int(r) for r in ranks] if ranks else None,
                    video_encoder=str(params.get("video_encoder") or "gpu"),
                    asr_engine=str(params.get("asr_engine") or "whisper"),
                )
            if kind == "shortlist":
                return run_shortlist(
                    output_root=self._root,
                    stream_id=str(params.get("stream_id") or ""),
                    url=str(params.get("url") or ""),
                    fresh=bool(params.get("fresh")),
                )
        except Exception:
            return None
        # upload / package: keep existing callable (paths already closed over)
        return None

    def _schedule_auto_retry(self, job: Job, exc: BaseException) -> bool:
        from highlight.retry import (
            JOB_AUTO_RETRY_MAX,
            invalidate_stage_artifacts,
            is_suspect,
            job_retry_delay,
            should_auto_retry_job,
        )

        if job.kind not in _AUTO_RETRY_KINDS:
            return False
        if not should_auto_retry_job(exc):
            return False
        used = int(job.params.get("_auto_retries") or 0)
        if used >= JOB_AUTO_RETRY_MAX:
            job.emit(
                f"бюджет повторов исчерпан ({JOB_AUTO_RETRY_MAX}) — останавливаюсь"
            )
            return False
        delay = job_retry_delay(used)
        kind = "подозрительный" if is_suspect(exc) else "временный"
        job.emit(
            f"{kind} сбой; жду {delay:.0f}с, затем повтор с кэшем "
            f"({used + 1}/{JOB_AUTO_RETRY_MAX}): {exc}"
        )
        end = time.monotonic() + delay
        while time.monotonic() < end:
            if job._cancel.is_set():
                job.status = "cancelled"
                job.error = ""
                job.emit("остановлено во время ожидания повтора")
                return False
            time.sleep(min(0.5, max(0.0, end - time.monotonic())))
        if job._cancel.is_set():
            job.status = "cancelled"
            job.error = ""
            job.emit("остановлено во время ожидания повтора")
            return False

        job.params["_auto_retries"] = used + 1
        if job.kind in {"run", "short", "short_draft", "shortlist"}:
            job.params["from_cache"] = True
        work = self._work_dir_for(job)
        if work is not None:
            removed = invalidate_stage_artifacts(work, exc)
            if removed:
                job.emit(f"сбросил кэш стадии: {', '.join(removed)}")
        rebuilt = self._rebuild_run(job)
        if rebuilt is not None:
            job._run = rebuilt
        if job._run is None:
            return False

        job.status = "queued"
        job.error = ""
        job.finished = None
        job.started = None
        job.cancel_requested = False
        job._cancel.clear()
        with self._cv:
            self._queue.append(job.id)
            self._cv.notify_all()
        job.emit(f"повтор {used + 1}/{JOB_AUTO_RETRY_MAX} в очереди")
        return True

    def _load(self) -> None:
        if self._storage is None or not self._storage.is_file():
            return
        try:
            raw = json.loads(self._storage.read_text(encoding="utf-8"))
        except Exception:
            return
        rows = raw.get("jobs") if isinstance(raw, dict) else None
        if not isinstance(rows, list):
            return
        for row in rows[-40:]:
            if not isinstance(row, dict) or not row.get("id"):
                continue
            status = str(row.get("status") or "error")
            if status in {"queued", "running"}:
                status = "interrupted"
            job = Job(
                id=str(row["id"]),
                kind=str(row.get("kind") or ""),
                label=str(row.get("label") or ""),
                status=status,
                error=str(row.get("error") or ""),
                created=float(row.get("created") or time.time()),
                started=float(row["started"]) if row.get("started") is not None else None,
                finished=float(row["finished"]) if row.get("finished") is not None else time.time(),
                result=dict(row.get("result") or {}),
                params=dict(row.get("params") or {}),
                cancel_requested=bool(row.get("cancel_requested")),
                log=deque(
                    [str(line) for line in (row.get("log") or row.get("log_tail") or [])],
                    maxlen=4000,
                ),
            )
            if status == "interrupted":
                job.log.append("сервер перезапущен — можно продолжить с последней точки")
            job._persist = self._persist_throttled
            self._jobs[job.id] = job
            self._order.append(job.id)

    def _persist_throttled(self) -> None:
        now = time.monotonic()
        if now - self._last_persist < 1.0:
            return
        self._persist()

    def _persist(self) -> None:
        if self._storage is None:
            return
        with self._lock:
            jobs = [
                self._jobs[jid]
                for jid in self._order
                if jid in self._jobs
            ]
        payload = {"jobs": [job.persistent_dict() for job in jobs]}
        with self._persist_lock:
            self._storage.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._storage.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            tmp.replace(self._storage)
            self._last_persist = time.monotonic()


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
    video_encoder: str = "gpu",
    asr_engine: str = "whisper",
) -> Callable[[ProgressCb], dict[str, Any]]:
    def _run(log: ProgressCb) -> dict[str, Any]:
        from highlight.config import (
            asr_engine_scope,
            parse_asr_engine,
            video_encoder_scope,
            which_ffmpeg,
        )
        from highlight.pipeline import run_pipeline

        which_ffmpeg()
        engine = parse_asr_engine(asr_engine)
        with video_encoder_scope(video_encoder), asr_engine_scope(engine):
            run_pipeline(
                url,
                modes=["mix"],
                skip_download=skip_download,
                from_cache=from_cache,
                no_cover=no_cover,
                burn_subs=False,
                output_root=output_root,
                quality=quality,
                keep_plan=keep_plan,
                no_short=no_short,
                asr_engine=engine,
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
    selected_ranks: list[int] | None = None,
    video_encoder: str = "gpu",
    asr_engine: str = "whisper",
) -> Callable[[ProgressCb], dict[str, Any]]:
    def _run(log: ProgressCb) -> dict[str, Any]:
        from highlight.config import (
            asr_engine_scope,
            parse_asr_engine,
            video_encoder_scope,
            which_ffmpeg,
        )
        from highlight.shorts import build_short, resolve_highlight_dir

        which_ffmpeg()
        highlight = resolve_highlight_dir(stream_id, output_root)
        if selected_ranks is None and not (highlight / "highlight.json").is_file():
            raise RuntimeError(f"Нет highlight.json в {highlight}")
        with video_encoder_scope(video_encoder), asr_engine_scope(parse_asr_engine(asr_engine)):
            out = build_short(
                highlight,
                work=highlight.parent,
                quality=quality,
                fresh=fresh,
                skip_download=skip_download,
                no_cover=no_cover,
                highlight_yt_id=highlight_id or None,
                selected_ranks=selected_ranks,
                on_progress=log,
            )
        return {"out": str(out)}

    return _run


def run_short_draft(
    *,
    output_root: Path,
    stream_id: str,
    video_encoder: str = "gpu",
    asr_engine: str = "whisper",
    skip_done: bool = False,
) -> Callable[[ProgressCb], dict[str, Any]]:
    def _run(log: ProgressCb) -> dict[str, Any]:
        from highlight.config import (
            asr_engine_scope,
            parse_asr_engine,
            video_encoder_scope,
            which_ffmpeg,
        )
        from highlight.shorts import build_short_drafts, resolve_highlight_dir

        which_ffmpeg()
        highlight = resolve_highlight_dir(stream_id, output_root)
        with video_encoder_scope(video_encoder), asr_engine_scope(parse_asr_engine(asr_engine)):
            outs = build_short_drafts(
                highlight,
                work=highlight.parent,
                on_progress=log,
                skip_done=skip_done,
            )
        return {"outs": [str(path) for path in outs], "count": len(outs)}

    return _run


def run_shortlist(
    *,
    output_root: Path,
    stream_id: str = "",
    url: str = "",
    fresh: bool = False,
) -> Callable[[ProgressCb], dict[str, Any]]:
    def _run(log: ProgressCb) -> dict[str, Any]:
        from highlight.shorts import generate_stream_short_candidates

        sid, plans = generate_stream_short_candidates(
            output_root,
            stream_id=stream_id,
            url=url,
            fresh=fresh,
            on_progress=log,
        )
        return {"stream_id": sid, "candidates": len(plans)}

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
            if not dry_run:
                from highlight.yt_upload import add_to_highlights_playlist

                try:
                    add_to_highlights_playlist(video_id, on_progress=log)
                except Exception as exc:
                    log(f"плейлист «Хайлайты» не обновлён: {exc}")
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


def run_upload_bundle(
    *,
    stream_id: str,
    highlight_dir: Path,
    media: Path,
    title_file: Path,
    cover: Path | None,
    package: bool,
    base_date: str | None,
    short_picks: list[dict[str, Any]],
) -> Callable[[ProgressCb], dict[str, Any]]:
    def _run(log: ProgressCb) -> dict[str, Any]:
        from datetime import date

        from highlight.shorts import (
            load_shorts_index,
            short_dir_for_rank,
            sync_short_highlight_link,
        )
        from highlight.yt_schedule import plan_publish_slots, record_highlight_slot
        from highlight.yt_upload import upload_and_package

        picks = {int(p.get("rank") or 0): str(p.get("file") or "short_captions") for p in short_picks}
        index = load_shorts_index(highlight_dir)
        n_shorts = len(index)
        parsed_day = None
        if (base_date or "").strip():
            try:
                parsed_day = date.fromisoformat(base_date.strip()[:10])
            except ValueError:
                parsed_day = None
        slots = plan_publish_slots(
            n_shorts,
            stream_id=stream_id,
            base_date=parsed_day,
            ranks=[int(r["rank"]) for r in index],
        )
        log(slots["quota_note"])
        log(f"хайлайт слот: {slots['highlight']['label']}")
        from highlight.config import load_highlight_youtube_id

        existing_hl = load_highlight_youtube_id(highlight_dir)
        hl_vid = upload_and_package(
            media,
            title_file,
            privacy="private",
            cover=cover,
            is_highlight=True,
            highlight_dir=highlight_dir,
            package=package,
            publish_at=slots["highlight"]["at_utc"],
            on_progress=log,
            existing_video_id=existing_hl or None,
        )
        record_highlight_slot(
            stream_id,
            date.fromisoformat(slots["base_date"]),
            highlight_id=hl_vid,
            copy_to=highlight_dir.parent,
        )
        synced = sync_short_highlight_link(highlight_dir, hl_vid)
        if synced is not None:
            log(f"ссылка в шортсах → {hl_vid}")
        short_ids: list[str] = []
        slot_by_rank = {int(s["rank"]): s for s in slots["shorts"]}
        for row in index:
            rank = int(row["rank"])
            folder = short_dir_for_rank(highlight_dir, rank)
            choice = picks.get(rank) or (
                "short_captions"
                if (folder / "short_captions.mp4").is_file()
                else "short"
            )
            fname = "short_captions.mp4" if choice == "short_captions" else "short.mp4"
            clip = folder / fname
            title = folder / "title.txt"
            if not clip.is_file() or not title.is_file():
                log(f"шортс {rank}: нет {fname} или title.txt — пропускаю")
                continue
            slot = slot_by_rank.get(rank)
            if slot is None:
                log(f"шортс {rank}: нет слота — пропускаю")
                continue
            cover_s = folder / "cover.jpg"
            log(f"шортс {rank} «{row.get('title') or clip.name}» → {slot['label']}")
            sid = upload_and_package(
                clip,
                title,
                privacy="private",
                cover=cover_s if cover_s.is_file() else None,
                is_highlight=False,
                highlight_dir=None,
                package=package,
                publish_at=slot["at_utc"],
                on_progress=log,
            )
            short_ids.append(sid)
        return {
            "video_id": hl_vid,
            "url": f"https://youtu.be/{hl_vid}",
            "shorts": short_ids,
            "base_date": slots["base_date"],
        }

    return _run


def run_yt_login() -> Callable[[ProgressCb], dict[str, Any]]:
    def _run(log: ProgressCb) -> dict[str, Any]:
        from highlight.yt_upload import channel_me

        log("откроется браузер для Google OAuth…")
        me = channel_me(force_login=True)
        log(f"канал: {me.get('title') or me.get('id')}")
        return me

    return _run


def run_yt_prune(
    *,
    keep: int,
) -> Callable[[ProgressCb], dict[str, Any]]:
    def _run(log: ProgressCb) -> dict[str, Any]:
        from highlight.yt_upload import delete_old_highlights

        return delete_old_highlights(keep=keep, on_progress=log)

    return _run
