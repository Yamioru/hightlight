from __future__ import annotations

import asyncio
import json
import mimetypes
import webbrowser
from pathlib import Path
from threading import Timer
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from highlight.config import (
    DEFAULT_DURATION_MIN,
    ROOT,
    YT_TAGS_FILE,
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
    run_upload,
    run_yt_login,
    wait_job_lines,
)
from highlight.ui.projects import (
    highlight_dir,
    list_projects,
    output_root,
    project_payload,
    resolve_under_project,
)

STATIC = Path(__file__).resolve().parent / "static"
_MEDIA_OK = {".jpg", ".jpeg", ".png", ".webp", ".mp4", ".txt", ".json"}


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
    duration: int = DEFAULT_DURATION_MIN
    video_encoder: Literal["gpu", "cpu", "auto"] = "gpu"


class ShortBody(BaseModel):
    stream_id: str
    quality: int = 1080
    fresh: bool = False
    skip_download: bool = False
    no_cover: bool = False
    highlight_id: str | None = None
    video_encoder: Literal["gpu", "cpu", "auto"] = "gpu"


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


class UploadBody(BaseModel):
    stream_id: str
    target: Literal["highlight", "short", "short_captions"]
    privacy: Literal["unlisted", "private", "public"] = "unlisted"
    confirmed: bool
    package: bool = True
    cover_name: str | None = None
    tags: str | None = None


class TagsBody(BaseModel):
    stream_id: str | None = None
    scope: Literal["project", "global"] = "project"
    text: str = ""


def create_app(output: Path | None = None) -> FastAPI:
    root = output_root(output or (ROOT / "output"))
    runner = JobRunner()
    app = FastAPI(title="Highlight", docs_url=None, redoc_url=None)
    app.state.output_root = root
    app.state.runner = runner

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

    def _submit(kind: str, label: str, fn: Any) -> dict[str, Any]:
        job = _runner().submit(kind, label, fn)
        return job.to_dict()

    def _job_or_404(job_id: str):
        job = _runner().get(job_id)
        if job is None:
            raise HTTPException(404, "Нет такой задачи")
        return job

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

    @app.get("/api/projects")
    def api_projects() -> dict[str, Any]:
        return {"output": str(_root()), "projects": list_projects(_root())}

    @app.get("/api/projects/{stream_id}")
    def api_project(stream_id: str) -> dict[str, Any]:
        return _project(stream_id)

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
        return FileResponse(path, media_type=mime or "application/octet-stream")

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

    @app.get("/api/jobs")
    def api_jobs() -> dict[str, Any]:
        runner = _runner()
        cur = runner.current()
        return {"current": cur.to_dict() if cur else None, "jobs": runner.list_jobs()}

    @app.get("/api/jobs/{job_id}")
    def api_job(job_id: str) -> dict[str, Any]:
        return _job_or_404(job_id).to_dict()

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
                if status in {"ok", "error"} and not lines:
                    yield _sse({"done": True, "status": status, "error": error, "result": job.result})
                    break

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.post("/api/jobs/run")
    def api_run(body: RunBody) -> dict[str, Any]:
        url = body.url.strip()
        if not url:
            raise HTTPException(400, "Нужна ссылка на стрим")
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
                duration=body.duration,
                video_encoder=parse_video_encoder(body.video_encoder),
            ),
        )

    @app.post("/api/jobs/short")
    def api_short(body: ShortBody) -> dict[str, Any]:
        _project(body.stream_id)
        return _submit(
            "short",
            f"шортс {body.stream_id}",
            run_short(
                output_root=_root(),
                stream_id=body.stream_id,
                quality=body.quality,
                fresh=body.fresh,
                skip_download=body.skip_download,
                no_cover=body.no_cover,
                highlight_id=(body.highlight_id or "").strip() or None,
                video_encoder=parse_video_encoder(body.video_encoder),
            ),
        )

    @app.post("/api/jobs/covers")
    def api_covers(body: CoversBody) -> dict[str, Any]:
        _project(body.stream_id)
        return _submit(
            "covers",
            f"обложки {body.stream_id}",
            run_covers(output_root=_root(), stream_id=body.stream_id),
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


def serve_ui(
    *,
    output: Path = Path("output"),
    port: int = 8765,
    no_browser: bool = False,
) -> None:
    import uvicorn

    root = output_root(output)
    root.mkdir(parents=True, exist_ok=True)
    app = create_app(root)
    url = f"http://127.0.0.1:{port}"
    if not no_browser:
        Timer(0.7, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info", reload=False)
