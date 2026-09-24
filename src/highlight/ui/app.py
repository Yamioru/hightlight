from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import os
import subprocess
import sys
import webbrowser
from pathlib import Path
from threading import Timer
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from highlight.config import (
    ROOT,
    YT_TAGS_FILE,
    parse_asr_engine,
    parse_video_encoder,
    save_youtube_tags_text,
    video_encoder_status,
    youtube_tags_info,
)
from highlight.ui.jobs import (
    JobRunner,
    run_assemble,
    run_covers,
    run_package,
    run_short,
    run_short_draft,
    run_shortlist,
    run_upload,
    run_upload_bundle,
    run_yt_login,
    run_yt_prune,
    wait_job_lines,
)
from highlight.ui.projects import (
    delete_project,
    highlight_dir,
    list_projects,
    output_root,
    project_payload,
    resolve_under_project,
)

STATIC = Path(__file__).resolve().parent / "static"
_MEDIA_OK = {".jpg", ".jpeg", ".png", ".webp", ".mp4", ".txt", ".json", ".wav"}


class WebcamBody(BaseModel):
    norm: list[float] = Field(min_length=4, max_length=4)


class RunBody(BaseModel):
    url: str
    quality: int = 1080
    keep_plan: bool = False
    from_cache: bool = False
    no_short: bool = False
    no_cover: bool = False
    skip_download: bool = False
    video_encoder: Literal["gpu", "cpu", "auto"] = "gpu"
    asr_engine: Literal["whisper", "gigaam"] = "whisper"


class ShortBody(BaseModel):
    stream_id: str
    quality: int = 1080
    fresh: bool = False
    skip_download: bool = False
    no_cover: bool = False
    highlight_id: str | None = None
    selected_ranks: list[int] = Field(default_factory=list)
    video_encoder: Literal["gpu", "cpu", "auto"] = "gpu"
    asr_engine: Literal["whisper", "gigaam"] = "whisper"


class ShortDraftBody(BaseModel):
    stream_id: str
    video_encoder: Literal["gpu", "cpu", "auto"] = "gpu"
    asr_engine: Literal["whisper", "gigaam"] = "whisper"
    skip_done: bool = True


class ShortTextBody(BaseModel):
    title: str | None = None
    cta: str | None = None


class ShortlistBody(BaseModel):
    stream_id: str = ""
    url: str = ""
    fresh: bool = False


class CoversBody(BaseModel):
    stream_id: str


class PackageBody(BaseModel):
    stream_id: str
    video_id: str
    target: Literal["highlight", "short", "short_captions"] = "highlight"
    cover_name: str | None = None
    dry_run: bool = False
    fresh: bool = False
    no_cover: bool = False
    force_login: bool = False
    tags: str | None = None


class ShortPick(BaseModel):
    rank: int
    file: Literal["short", "short_captions"] = "short_captions"


class UploadBody(BaseModel):
    stream_id: str
    target: Literal["highlight", "short", "short_captions"]
    privacy: Literal["unlisted", "private", "public"] = "unlisted"
    confirmed: bool
    package: bool = True
    cover_name: str | None = None
    tags: str | None = None
    bundle: bool = False
    base_date: str | None = None
    short_picks: list[ShortPick] = Field(default_factory=list)


class TagsBody(BaseModel):
    stream_id: str | None = None
    scope: Literal["project", "global"] = "project"
    text: str = ""


class PruneHighlightsBody(BaseModel):
    confirmed: bool
    keep: int = 10


def create_app(output: Path | None = None) -> FastAPI:
    root = output_root(output or (ROOT / "output"))
    runner = JobRunner(root)
    app = FastAPI(title="Highlight", docs_url=None, redoc_url=None)
    app.state.output_root = root
    app.state.runner = runner

    @app.middleware("http")
    async def disable_ui_asset_cache(request: Request, call_next: Any):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, max-age=0"
        return response

    if STATIC.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")

    def _root() -> Path:
        return Path(app.state.output_root)

    def _runner() -> JobRunner:
        return app.state.runner

    def _project(stream_id: str) -> dict[str, Any]:
        try:
            payload = project_payload(_root(), stream_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        work = _root() / stream_id
        if not work.is_dir():
            raise HTTPException(404, f"Нет проекта {stream_id}")
        return payload

    def _submit(
        kind: str,
        label: str,
        fn: Any,
        *,
        params: dict[str, Any] | None = None,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        job = _runner().submit(kind, label, fn, params=params, job_id=job_id)
        return job.to_dict()

    def _shortlist_has_candidates(stream_id: str, url: str) -> bool:
        from highlight.shorts import load_short_candidates, resolve_highlight_dir
        from highlight.youtube import video_id_from_url

        sid = (stream_id or "").strip() or str(video_id_from_url(url or "") or "")
        if not sid:
            return False
        return bool(load_short_candidates(resolve_highlight_dir(sid, _root())))

    def _job_or_404(job_id: str):
        job = _runner().get(job_id)
        if job is None:
            raise HTTPException(404, "Нет такой задачи")
        return job

    def _exit_soon() -> None:
        def terminate() -> None:
            os._exit(0)

        timer = Timer(0.45, terminate)
        timer.daemon = True
        timer.start()

    def _restart_server_after_exit(port: int) -> None:
        flags = (
            getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
        args = [
            sys.executable,
            "-m",
            "highlight",
            "ui",
            "--no-browser",
            "--port",
            str(port),
            "--output",
            str(_root()),
        ]
        log_path = _root() / "ui-server.log"
        helper = (
            "import subprocess,time;"
            "time.sleep(1.2);"
            f"log=open({str(log_path)!r},'a',encoding='utf-8');"
            f"subprocess.Popen({args!r},cwd={str(ROOT)!r},stdout=log,stderr=log,"
            f"creationflags={flags},close_fds=True)"
        )
        subprocess.Popen(
            [sys.executable, "-c", helper],
            cwd=str(ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
            close_fds=True,
        )
        _exit_soon()

    def _cover_path(stream_id: str, target: str, cover_name: str | None) -> Path | None:
        hl = highlight_dir(_root(), stream_id)
        if cover_name:
            path = resolve_under_project(_root(), stream_id, f"highlight/covers_ab/{cover_name}")
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                raise HTTPException(400, "Обложка: только JPEG/PNG")
            if not path.is_file():
                raise HTTPException(404, f"Нет файла {cover_name}")
            return path
        if target in {"short", "short_captions"}:
            guess = hl / "short" / "cover.jpg"
        else:
            guess = hl / "cover.jpg"
        return guess if guess.is_file() else None

    def _apply_project_tags(stream_id: str, text: str | None) -> None:
        if text is None:
            return
        save_youtube_tags_text(_root() / stream_id / YT_TAGS_FILE, text)

    @app.get("/", response_class=HTMLResponse)
    def index() -> FileResponse:
        page = STATIC / "index.html"
        if not page.is_file():
            raise HTTPException(500, "Нет ui/static/index.html")
        return FileResponse(page)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "output": str(_root()), "video": video_encoder_status()}

    @app.post("/api/shutdown")
    def api_shutdown() -> dict[str, Any]:
        _exit_soon()
        return {"ok": True, "closing": True}

    @app.get("/api/projects")
    def api_projects() -> dict[str, Any]:
        return {"output": str(_root()), "projects": list_projects(_root())}

    @app.get("/api/projects/{stream_id}")
    def api_project(stream_id: str) -> dict[str, Any]:
        return _project(stream_id)

    @app.delete("/api/projects/{stream_id}")
    def api_delete_project(
        stream_id: str,
        confirmed: bool = Query(default=False),
    ) -> dict[str, Any]:
        if not confirmed:
            raise HTTPException(400, "Удаление только после подтверждения")
        _project(stream_id)
        busy = _runner().active_job_for_stream(stream_id)
        if busy is not None:
            raise HTTPException(
                409,
                f"Сначала дождитесь задачи «{busy.label}»",
            )
        try:
            delete_project(_root(), stream_id)
        except FileNotFoundError as exc:
            raise HTTPException(404, f"Нет проекта {stream_id}") from exc
        except OSError as exc:
            raise HTTPException(
                409,
                f"Не удалось удалить папку: {exc}",
            ) from exc
        return {"ok": True, "stream_id": stream_id, "deleted": True}

    @app.get("/api/projects/{stream_id}/publish-plan")
    def api_publish_plan(stream_id: str) -> dict[str, Any]:
        payload = _project(stream_id)
        from highlight.yt_schedule import plan_publish_slots

        shorts = list(payload.get("shorts") or [])
        slots = plan_publish_slots(
            len(shorts),
            stream_id=stream_id,
            ranks=[int(r.get("rank") or 0) for r in shorts],
        )
        for row, slot in zip(shorts, slots["shorts"]):
            row["at"] = slot["at"]
            row["at_utc"] = slot["at_utc"]
            row["label"] = slot["label"]
        return {
            "ok": True,
            "stream_id": stream_id,
            "title": payload.get("title") or stream_id,
            "has_highlight": bool(payload.get("has_highlight")),
            "reused": slots["reused"],
            "base_date": slots["base_date"],
            "highlight": slots["highlight"],
            "shorts": shorts,
            "quota_note": slots["quota_note"],
        }

    @app.get("/api/files/{stream_id}/{rel:path}")
    def api_file(stream_id: str, rel: str) -> FileResponse:
        try:
            path = resolve_under_project(_root(), stream_id, rel)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if path.suffix.lower() not in _MEDIA_OK:
            raise HTTPException(400, "Этот тип файла не отдаётся")
        if not path.is_file():
            raise HTTPException(404, "Нет файла")
        mime, _ = mimetypes.guess_type(str(path))
        return FileResponse(
            path,
            media_type=mime or "application/octet-stream",
            headers={"Cache-Control": "no-store, max-age=0"},
        )

    @app.get("/api/projects/{stream_id}/webcam")
    def api_webcam_get(stream_id: str) -> dict[str, Any]:
        _project(stream_id)
        from highlight.webcam_pick import (
            ensure_pick_frame,
            load_norm_webcam_box,
        )

        hl = highlight_dir(_root(), stream_id)
        try:
            frame = ensure_pick_frame(hl)
        except Exception as exc:
            raise HTTPException(400, str(exc)) from exc
        from PIL import Image

        with Image.open(frame) as img:
            w, h = img.size
        rel = str(frame.relative_to(_root() / stream_id)).replace("\\", "/")
        return {
            "width": w,
            "height": h,
            "norm": load_norm_webcam_box(hl),
            "src": f"/api/files/{stream_id}/{rel}",
        }

    @app.post("/api/projects/{stream_id}/webcam")
    def api_webcam_save(stream_id: str, body: WebcamBody) -> dict[str, Any]:
        _project(stream_id)
        from highlight.webcam_pick import save_norm_webcam_box

        hl = highlight_dir(_root(), stream_id)
        try:
            dest = save_norm_webcam_box(hl, body.norm)
        except Exception as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"ok": True, "path": str(dest), "norm": body.norm}

    @app.delete("/api/projects/{stream_id}/webcam")
    def api_webcam_clear(stream_id: str) -> dict[str, Any]:
        _project(stream_id)
        from highlight.webcam_pick import clear_manual_webcam_box

        clear_manual_webcam_box(highlight_dir(_root(), stream_id))
        return {"ok": True}

    @app.get("/api/projects/{stream_id}/short-candidates/{rank}/frame")
    def api_short_crop_frame(stream_id: str, rank: int) -> dict[str, Any]:
        _project(stream_id)
        from PIL import Image

        from highlight.config import SHORT_H, SHORT_W
        from highlight.shorts import (
            _webcam_top_h,
            ensure_short_candidate_frame,
            load_short_candidates,
        )
        from highlight.webcam_pick import load_manual_webcam_box

        hl = highlight_dir(_root(), stream_id)
        try:
            frame = ensure_short_candidate_frame(hl, rank)
        except Exception as exc:
            raise HTTPException(400, str(exc)) from exc
        with Image.open(frame) as image:
            width, height = image.size
        webcam = load_manual_webcam_box(hl, (width, height))
        top_h = _webcam_top_h(webcam, width, height)
        bottom_h = SHORT_H - top_h
        target_aspect = SHORT_W / max(1, bottom_h)
        plans = load_short_candidates(hl)
        plan = next((item for item in plans if item.rank == rank), None)
        norm = list(plan.game_crop_norm) if plan and len(plan.game_crop_norm) == 4 else []
        if not norm:
            crop_h = 0.72
            crop_w = crop_h * height * target_aspect / max(1, width)
            if crop_w > 0.88:
                crop_h *= 0.88 / crop_w
                crop_w = 0.88
            norm = [
                (1.0 - crop_w) / 2,
                (1.0 - crop_h) / 2,
                (1.0 + crop_w) / 2,
                (1.0 + crop_h) / 2,
            ]
        rel = str(frame.relative_to(_root() / stream_id)).replace("\\", "/")
        return {
            "rank": rank,
            "width": width,
            "height": height,
            "norm": norm,
            "src": f"/api/files/{stream_id}/{rel}",
        }

    @app.post("/api/projects/{stream_id}/short-candidates/{rank}/crop")
    def api_short_crop_save(
        stream_id: str, rank: int, body: WebcamBody
    ) -> dict[str, Any]:
        _project(stream_id)
        from highlight.shorts import save_short_candidate_crop

        try:
            plan = save_short_candidate_crop(
                highlight_dir(_root(), stream_id), rank, body.norm
            )
        except Exception as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"ok": True, "rank": rank, "norm": plan.game_crop_norm}

    @app.post("/api/projects/{stream_id}/short-candidates/{rank}/text")
    def api_short_text_save(
        stream_id: str, rank: int, body: ShortTextBody
    ) -> dict[str, Any]:
        _project(stream_id)
        from highlight.shorts import save_short_candidate_text

        try:
            plan = save_short_candidate_text(
                highlight_dir(_root(), stream_id),
                rank,
                title=body.title,
                cta=body.cta,
            )
        except Exception as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"ok": True, "rank": plan.rank, "title": plan.title, "cta": plan.cta}

    @app.get("/api/jobs")
    def api_jobs() -> dict[str, Any]:
        runner = _runner()
        cur = runner.current()
        return {"current": cur.to_dict() if cur else None, "jobs": runner.list_jobs()}

    @app.get("/api/jobs/{job_id}")
    def api_job(job_id: str) -> dict[str, Any]:
        return _job_or_404(job_id).to_dict()

    @app.post("/api/jobs/{job_id}/cancel")
    def api_job_cancel(job_id: str) -> dict[str, Any]:
        job = _runner().cancel(job_id)
        if job is None:
            raise HTTPException(404, "Нет такой задачи")
        return job.to_dict()

    @app.post("/api/jobs/{job_id}/force-cancel")
    def api_job_force_cancel(job_id: str, request: Request) -> dict[str, Any]:
        job = _runner().force_cancel(job_id)
        if job is None:
            raise HTTPException(404, "Нет такой задачи")
        port = request.url.port or 8765
        _restart_server_after_exit(port)
        return {**job.to_dict(), "restarting": True}

    @app.get("/api/jobs/{job_id}/log")
    async def api_job_log(job_id: str, request: Request) -> StreamingResponse:
        job = _job_or_404(job_id)

        async def events():
            offset = 0
            while True:
                if await request.is_disconnected():
                    break
                lines, status, error = await asyncio.to_thread(wait_job_lines, job, offset, 1.0)
                for line in lines:
                    yield _sse({"line": line, "status": status, "error": error})
                offset += len(lines)
                if status in {"ok", "error", "cancelled", "interrupted"} and not lines:
                    yield _sse({"done": True, "status": status, "error": error, "result": job.result})
                    break

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.post("/api/jobs/run")
    def api_run(body: RunBody) -> dict[str, Any]:
        url = body.url.strip()
        if not url:
            raise HTTPException(400, "Нужна ссылка на стрим")
        params = body.model_dump()
        params["url"] = url
        return _submit(
            "run",
            f"сборка {url}",
            run_assemble(
                url=url,
                output_root=_root(),
                quality=body.quality,
                keep_plan=body.keep_plan,
                from_cache=body.from_cache,
                no_short=body.no_short,
                no_cover=body.no_cover,
                skip_download=body.skip_download,
                video_encoder=parse_video_encoder(body.video_encoder),
                asr_engine=parse_asr_engine(body.asr_engine),
            ),
            params=params,
        )

    @app.post("/api/jobs/{job_id}/resume")
    def api_job_resume(job_id: str) -> dict[str, Any]:
        previous = _job_or_404(job_id)
        if previous.kind not in {"run", "short_draft", "short", "shortlist"} or not previous.params:
            raise HTTPException(400, "Эту задачу нельзя продолжить")
        if previous.status not in {"error", "cancelled", "interrupted"}:
            raise HTTPException(400, "Задача ещё не завершена")
        params = dict(previous.params)
        if previous.kind == "run":
            params["from_cache"] = True
            return api_run(RunBody(**params))
        if previous.kind == "short_draft":
            sid = str(params.get("stream_id") or "")
            if not sid:
                raise HTTPException(400, "Нет stream_id у черновиков")
            enc = parse_video_encoder(str(params.get("video_encoder") or "gpu"))
            engine = parse_asr_engine(str(params.get("asr_engine") or "whisper"))
            _project(sid)
            return _submit(
                "short_draft",
                f"черновики шортсов {sid}",
                run_short_draft(
                    output_root=_root(),
                    stream_id=sid,
                    video_encoder=enc,
                    asr_engine=engine,
                    skip_done=True,
                ),
                params={"stream_id": sid, "video_encoder": enc, "asr_engine": engine},
            )
        if previous.kind == "short":
            return api_short(ShortBody(**params))
        params["fresh"] = False
        sid = str(params.get("stream_id") or "").strip()
        url = str(params.get("url") or "").strip()
        if _shortlist_has_candidates(sid, url):
            if not sid:
                from highlight.youtube import video_id_from_url

                sid = str(video_id_from_url(url) or "").strip()
            if not sid:
                raise HTTPException(400, "Нет stream_id, чтобы продолжить черновики")
            enc = parse_video_encoder(str(params.get("video_encoder") or "gpu"))
            engine = parse_asr_engine(str(params.get("asr_engine") or "whisper"))
            try:
                _project(sid)
            except HTTPException:
                pass
            return _submit(
                "short_draft",
                f"черновики шортсов {sid}",
                run_short_draft(
                    output_root=_root(),
                    stream_id=sid,
                    video_encoder=enc,
                    asr_engine=engine,
                    skip_done=True,
                ),
                params={"stream_id": sid, "video_encoder": enc, "asr_engine": engine},
            )
        return api_shortlist(ShortlistBody(stream_id=sid, url=url, fresh=False))

    @app.post("/api/jobs/short")
    def api_short(body: ShortBody) -> dict[str, Any]:
        _project(body.stream_id)
        return _submit(
            "short",
            f"шортс {body.stream_id}",
            run_short(
                output_root=_root(),
                stream_id=body.stream_id,
                quality=1080 if body.selected_ranks else body.quality,
                fresh=body.fresh,
                skip_download=body.skip_download,
                no_cover=body.no_cover,
                highlight_id=(body.highlight_id or "").strip() or None,
                selected_ranks=body.selected_ranks or None,
                video_encoder=parse_video_encoder(body.video_encoder),
                asr_engine=parse_asr_engine(body.asr_engine),
            ),
            params=body.model_dump(),
        )

    @app.post("/api/jobs/short-draft")
    def api_short_draft(body: ShortDraftBody) -> dict[str, Any]:
        _project(body.stream_id)
        return _submit(
            "short_draft",
            f"черновики шортсов {body.stream_id}",
            run_short_draft(
                output_root=_root(),
                stream_id=body.stream_id,
                video_encoder=parse_video_encoder(body.video_encoder),
                asr_engine=parse_asr_engine(body.asr_engine),
                skip_done=body.skip_done,
            ),
            params=body.model_dump(),
        )

    @app.post("/api/jobs/shortlist")
    def api_shortlist(body: ShortlistBody) -> dict[str, Any]:
        stream_id = body.stream_id.strip()
        url = body.url.strip()
        if not stream_id and not url:
            raise HTTPException(400, "Выберите проект или вставьте ссылку на стрим.")
        return _submit(
            "shortlist",
            f"TOP-10 шортсов {stream_id or url}",
            run_shortlist(
                output_root=_root(),
                stream_id=stream_id,
                url=url,
                fresh=body.fresh,
            ),
            params={"stream_id": stream_id, "url": url, "fresh": body.fresh},
        )

    @app.post("/api/jobs/covers")
    def api_covers(body: CoversBody) -> dict[str, Any]:
        _project(body.stream_id)
        return _submit(
            "covers",
            f"обложки {body.stream_id}",
            run_covers(output_root=_root(), stream_id=body.stream_id),
            params={"stream_id": body.stream_id},
        )

    @app.post("/api/jobs/package")
    def api_package(body: PackageBody) -> dict[str, Any]:
        _project(body.stream_id)
        hl = highlight_dir(_root(), body.stream_id)
        title = (
            hl / "short" / "title.txt"
            if body.target in {"short", "short_captions"}
            else hl / "title.txt"
        )
        if not title.is_file():
            raise HTTPException(400, f"Нет {title.name} для {body.target}")
        vid = body.video_id.strip()
        if "youtube.com" in vid or "youtu.be" in vid or vid.startswith("http"):
            from highlight.youtube import video_id_from_url

            parsed = video_id_from_url(vid)
            if parsed:
                vid = parsed
        if not vid:
            raise HTTPException(400, "Нужен YouTube id ролика")
        cover = None if body.no_cover else _cover_path(body.stream_id, body.target, body.cover_name)
        _apply_project_tags(body.stream_id, body.tags)
        return _submit(
            "package",
            f"упаковка {vid}",
            run_package(
                video_id=vid,
                title_file=title,
                cover=cover,
                dry_run=body.dry_run,
                fresh=body.fresh,
                no_cover=body.no_cover,
                force_login=body.force_login,
            ),
            params={"stream_id": body.stream_id, "video_id": vid, "target": body.target},
        )

    @app.post("/api/jobs/upload")
    def api_upload(body: UploadBody) -> dict[str, Any]:
        if not body.confirmed:
            raise HTTPException(400, "Загрузка только после подтверждения")
        _project(body.stream_id)
        hl = highlight_dir(_root(), body.stream_id)
        if body.target == "short_captions":
            media = hl / "short" / "short_captions.mp4"
            title = hl / "short" / "title.txt"
            is_hl = False
            label = "шортс с текстом"
        elif body.target == "short":
            media = hl / "short" / "short.mp4"
            title = hl / "short" / "title.txt"
            is_hl = False
            label = "шортс"
        else:
            media = hl / "highlight.mp4"
            title = hl / "title.txt"
            is_hl = True
            label = "хайлайт"
        if not media.is_file():
            raise HTTPException(400, f"Нет файла {media.name}")
        if not title.is_file():
            raise HTTPException(400, f"Нет {title.name}")
        cover = _cover_path(body.stream_id, body.target, body.cover_name)
        _apply_project_tags(body.stream_id, body.tags)
        if body.target == "highlight" and body.bundle:
            return _submit(
                "upload",
                f"расписание хайлайт+шортсы {body.stream_id}",
                run_upload_bundle(
                    stream_id=body.stream_id,
                    highlight_dir=hl,
                    media=media,
                    title_file=title,
                    cover=cover,
                    package=body.package,
                    base_date=body.base_date,
                    short_picks=[{"rank": p.rank, "file": p.file} for p in body.short_picks],
                ),
                params={
                    "stream_id": body.stream_id,
                    "target": body.target,
                    "bundle": True,
                },
            )
        return _submit(
            "upload",
            f"загрузка {label} {body.stream_id} ({body.privacy})",
            run_upload(
                media=media,
                title_file=title,
                privacy=body.privacy,
                cover=cover,
                is_highlight=is_hl,
                highlight_dir=hl,
                package=body.package,
            ),
            params={
                "stream_id": body.stream_id,
                "target": body.target,
                "privacy": body.privacy,
            },
        )

    @app.post("/api/jobs/yt-login")
    def api_yt_login() -> dict[str, Any]:
        return _submit("yt-login", "вход в YouTube", run_yt_login())

    @app.get("/api/youtube/me")
    def api_yt_me() -> dict[str, Any]:
        try:
            from highlight.yt_upload import channel_me

            return {"ok": True, "channel": channel_me(force_login=False)}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    @app.get("/api/youtube/uploads")
    def api_yt_uploads(max_results: int = Query(default=20, ge=1, le=50)) -> dict[str, Any]:
        try:
            from highlight.yt_upload import list_my_uploads

            return {"ok": True, "items": list_my_uploads(max_results=max_results)}
        except Exception as exc:
            return {"ok": False, "error": str(exc), "items": []}

    @app.get("/api/youtube/highlights")
    def api_yt_highlights(keep: int = Query(default=10, ge=1, le=200)) -> dict[str, Any]:
        try:
            from highlight.yt_upload import list_highlight_videos, plan_highlight_prune

            listing = list_highlight_videos(force_login=False)
            plan = plan_highlight_prune(listing["videos"], keep=keep)
            return {
                "ok": True,
                "playlist_id": listing["playlist_id"],
                "playlist_title": listing["playlist_title"],
                **plan,
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    @app.post("/api/jobs/yt-prune")
    def api_yt_prune(body: PruneHighlightsBody) -> dict[str, Any]:
        if not body.confirmed:
            raise HTTPException(400, "Удаление только после подтверждения")
        keep = max(1, min(200, int(body.keep)))
        return _submit(
            "yt-prune",
            f"удаление старых хайлайтов, оставить {keep}",
            run_yt_prune(keep=keep),
        )

    @app.get("/api/tags")
    def api_tags_get(stream_id: str | None = Query(default=None)) -> dict[str, Any]:
        work = None
        if stream_id:
            _project(stream_id)
            work = _root() / stream_id
        return youtube_tags_info(work)

    @app.put("/api/tags")
    def api_tags_put(body: TagsBody) -> dict[str, Any]:
        if body.scope == "global":
            save_youtube_tags_text(ROOT / YT_TAGS_FILE, body.text)
            work = None
            if body.stream_id:
                try:
                    _project(body.stream_id)
                    work = _root() / body.stream_id
                except HTTPException:
                    work = None
            info = youtube_tags_info(None)
            extra = ""
            if work is not None:
                effective = youtube_tags_info(work)
                if effective.get("source") == "project":
                    extra = " Этот стрим по-прежнему со своим файлом."
            out = dict(info)
            out["hint"] = str(info.get("hint") or "") + extra
            return out
        if not body.stream_id:
            raise HTTPException(400, "Нужен stream_id, чтобы сохранить теги для видео")
        _project(body.stream_id)
        work = _root() / body.stream_id
        save_youtube_tags_text(work / YT_TAGS_FILE, body.text)
        return youtube_tags_info(work)

    return app


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


class _AsyncioSendNoiseFilter(logging.Filter):
    """Drop asyncio's 'socket.send() raised exception.' spam.

    The browser aborts video range downloads (preload="metadata" on every
    preview card) and the SSE log stream on tab reload; asyncio then logs one
    line per failed write. Harmless on localhost, pure noise in the console.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return "socket.send() raised exception" not in record.getMessage()


def serve_ui(
    *,
    output: Path = Path("output"),
    port: int = 8765,
    no_browser: bool = False,
) -> None:
    import uvicorn

    logging.getLogger("asyncio").addFilter(_AsyncioSendNoiseFilter())
    root = output_root(output)
    root.mkdir(parents=True, exist_ok=True)
    app = create_app(root)
    url = f"http://127.0.0.1:{port}"
    if not no_browser:
        Timer(0.7, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info", reload=False)
