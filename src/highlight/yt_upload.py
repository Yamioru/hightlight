from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

from highlight.config import fit_youtube_tags, load_youtube_tags, resolve_upload_category, resolve_upload_tags
from highlight.yt_localize import (
    parse_title_file,
    upload_thumbnail,
    youtube_service,
)

ProgressCb = Callable[[str], None] | None

_GAMING_CATEGORY = "20"
_PRIVACY = frozenset({"unlisted", "private", "public"})
_HIGHLIGHT_PLAYLIST_NAMES = frozenset({"хайлайты", "highlights"})


def channel_me(*, force_login: bool = False) -> dict[str, Any]:
    yt = youtube_service(force_login=force_login)
    try:
        resp = (
            yt.channels()
            .list(part="snippet,contentDetails", mine=True)
            .execute()
        )
    except HttpError as exc:
        raise RuntimeError(f"YouTube channels.list: {exc}") from exc
    items = resp.get("items") or []
    if not items:
        raise RuntimeError("Этот Google-аккаунт не владеет YouTube-каналом.")
    ch = items[0]
    snippet = ch.get("snippet") or {}
    thumbs = snippet.get("thumbnails") or {}
    thumb = (thumbs.get("default") or thumbs.get("medium") or {}).get("url") or ""
    uploads = (
        (ch.get("contentDetails") or {})
        .get("relatedPlaylists") or {}
    ).get("uploads") or ""
    return {
        "id": ch.get("id") or "",
        "title": snippet.get("title") or "",
        "custom_url": snippet.get("customUrl") or "",
        "thumbnail": thumb,
        "uploads_playlist": uploads,
    }


def list_my_uploads(*, max_results: int = 25, force_login: bool = False) -> list[dict[str, str]]:
    me = channel_me(force_login=force_login)
    playlist = me.get("uploads_playlist") or ""
    if not playlist:
        return []
    yt = youtube_service(force_login=False)
    try:
        resp = (
            yt.playlistItems()
            .list(
                part="snippet,contentDetails",
                playlistId=playlist,
                maxResults=min(50, max(1, max_results)),
            )
            .execute()
        )
    except HttpError as exc:
        raise RuntimeError(f"YouTube playlistItems.list: {exc}") from exc
    out: list[dict[str, str]] = []
    for item in resp.get("items") or []:
        sn = item.get("snippet") or {}
        thumbs = sn.get("thumbnails") or {}
        thumb = (thumbs.get("medium") or thumbs.get("default") or {}).get("url") or ""
        vid = (item.get("contentDetails") or {}).get("videoId") or ""
        if not vid:
            vid = (sn.get("resourceId") or {}).get("videoId") or ""
        if not vid:
            continue
        out.append(
            {
                "id": vid,
                "title": str(sn.get("title") or ""),
                "published": str(sn.get("publishedAt") or ""),
                "thumbnail": thumb,
            }
        )
    return out


def add_to_highlights_playlist(
    video_id: str,
    *,
    force_login: bool = False,
    on_progress: ProgressCb = None,
) -> dict[str, str]:
    """Add a video once to the channel's Highlights playlist."""
    yt = youtube_service(force_login=force_login)
    playlists: list[dict[str, Any]] = []
    page_token: str | None = None
    try:
        while True:
            response = (
                yt.playlists()
                .list(
                    part="snippet",
                    mine=True,
                    maxResults=50,
                    pageToken=page_token,
                )
                .execute()
            )
            playlists.extend(response.get("items") or [])
            page_token = str(response.get("nextPageToken") or "") or None
            if not page_token:
                break
    except HttpError as exc:
        raise RuntimeError(f"YouTube playlists.list: {exc}") from exc

    def _title(item: dict[str, Any]) -> str:
        return str((item.get("snippet") or {}).get("title") or "").strip()

    exact = [
        item for item in playlists if _title(item).casefold() in _HIGHLIGHT_PLAYLIST_NAMES
    ]
    fuzzy = [item for item in playlists if "хайлайт" in _title(item).casefold()]
    chosen = (exact or fuzzy or (playlists if len(playlists) == 1 else []))
    if not chosen:
        names = ", ".join(_title(item) for item in playlists[:8]) or "нет плейлистов"
        raise RuntimeError(
            f"Не нашёл единственный плейлист «Хайлайты» (доступны: {names})."
        )
    playlist = chosen[0]
    playlist_id = str(playlist.get("id") or "")
    playlist_title = _title(playlist)
    if not playlist_id:
        raise RuntimeError("YouTube не вернул id плейлиста «Хайлайты».")
    try:
        existing = (
            yt.playlistItems()
            .list(
                part="id",
                playlistId=playlist_id,
                videoId=video_id,
                maxResults=1,
            )
            .execute()
        )
        if existing.get("items"):
            if on_progress:
                on_progress(f"плейлист «{playlist_title}»: ролик уже добавлен")
            return {"id": playlist_id, "title": playlist_title}
        yt.playlistItems().insert(
            part="snippet",
            body={
                "snippet": {
                    "playlistId": playlist_id,
                    "resourceId": {"kind": "youtube#video", "videoId": video_id},
                }
            },
        ).execute()
    except HttpError as exc:
        raise RuntimeError(f"YouTube playlistItems: {exc}") from exc
    if on_progress:
        on_progress(f"добавил хайлайт в плейлист «{playlist_title}»")
    return {"id": playlist_id, "title": playlist_title}


def upload_mp4(
    media: Path,
    *,
    title: str,
    description: str,
    privacy: str = "unlisted",
    tags: list[str] | None = None,
    category_id: str = _GAMING_CATEGORY,
    force_login: bool = False,
    publish_at: str | None = None,
    on_progress: ProgressCb = None,
) -> str:
    """Resumable videos.insert. Does not run unless the caller asked."""
    if not media.is_file():
        raise RuntimeError(f"Нет файла для загрузки: {media}")
    priv = (privacy or "unlisted").strip().lower()
    if priv not in _PRIVACY:
        raise RuntimeError("privacy: unlisted, private или public")
    when = (publish_at or "").strip()
    if when:
        priv = "private"
    if on_progress:
        on_progress("OAuth YouTube…")
    yt = youtube_service(force_login=force_login)
    fitted = fit_youtube_tags(tags if tags is not None else load_youtube_tags())
    status: dict[str, Any] = {
        "privacyStatus": priv,
        "selfDeclaredMadeForKids": False,
    }
    if when:
        status["publishAt"] = when
        if on_progress:
            on_progress(f"слот YouTube: {when} (private → public)")
    body = {
        "snippet": {
            "title": (title or media.stem)[:100],
            "description": description or "",
            "tags": fitted,
            "categoryId": category_id,
            "defaultLanguage": "ru",
        },
        "status": status,
    }
    media_body = MediaFileUpload(
        str(media),
        mimetype="video/mp4",
        resumable=True,
        chunksize=8 * 1024 * 1024,
    )
    if on_progress:
        on_progress(f"загружаю {media.name} ({media.stat().st_size / 1e6:.1f} МБ)…")
    request = yt.videos().insert(
        part="snippet,status",
        body=body,
        media_body=media_body,
    )
    response = None
    last_pct = -1
    try:
        while response is None:
            status, response = request.next_chunk()
            if status is not None and on_progress:
                pct = int(status.progress() * 100)
                if pct != last_pct and pct % 5 == 0:
                    last_pct = pct
                    on_progress(f"загрузка {pct}%")
    except HttpError as exc:
        raise RuntimeError(f"YouTube videos.insert: {exc}") from exc
    vid = str((response or {}).get("id") or "")
    if not vid:
        raise RuntimeError("YouTube не вернул id после загрузки.")
    if on_progress:
        on_progress(f"залито: https://youtu.be/{vid}")
    return vid


def wait_until_processed(
    video_id: str,
    *,
    timeout_sec: float = 180.0,
    on_progress: ProgressCb = None,
) -> str:
    """Return uploadStatus: processed / uploaded / rejected / …"""
    yt = youtube_service(force_login=False)
    deadline = time.time() + timeout_sec
    last = ""
    while time.time() < deadline:
        try:
            resp = yt.videos().list(part="status,processingDetails", id=video_id).execute()
        except HttpError as exc:
            raise RuntimeError(f"YouTube videos.list: {exc}") from exc
        items = resp.get("items") or []
        if not items:
            raise RuntimeError(f"Видео {video_id} не найдено сразу после загрузки.")
        status = str((items[0].get("status") or {}).get("uploadStatus") or "")
        proc = (items[0].get("processingDetails") or {}).get("processingStatus") or ""
        if status != last and on_progress:
            on_progress(f"обработка YouTube: {status or proc or '?'}")
            last = status
        if status == "processed":
            return status
        if status in {"rejected", "failed"}:
            raise RuntimeError(f"YouTube отклонил ролик: {status}")
        time.sleep(8.0)
    if on_progress:
        on_progress("YouTube ещё обрабатывает — обложку попробую с ретраями")
    return last or "uploaded"


def upload_thumbnail_retry(
    video_id: str,
    cover: Path,
    *,
    attempts: int = 8,
    on_progress: ProgressCb = None,
) -> None:
    last_exc: Exception | None = None
    for i in range(max(1, attempts)):
        try:
            upload_thumbnail(video_id, cover, force_login=False, on_progress=on_progress)
            return
        except Exception as exc:
            last_exc = exc
            if on_progress:
                on_progress(f"обложка пока не принята ({i + 1}/{attempts})")
            time.sleep(8.0)
    if last_exc:
        raise RuntimeError(f"Не удалось залить обложку: {last_exc}") from last_exc


def upload_and_package(
    media: Path,
    title_file: Path,
    *,
    privacy: str = "unlisted",
    cover: Path | None = None,
    is_highlight: bool = True,
    highlight_dir: Path | None = None,
    package: bool = True,
    publish_at: str | None = None,
    on_progress: ProgressCb = None,
) -> str:
    """Upload mp4, then optionally the existing localize/thumbnail pipeline."""
    from highlight.yt_localize import localize_video_from_title_file

    if not title_file.is_file():
        raise RuntimeError(f"Нет title.txt: {title_file}")
    title, description = parse_title_file(title_file)
    tag_list = resolve_upload_tags(title_file)
    category_id = resolve_upload_category(title_file)
    vid = upload_mp4(
        media,
        title=title,
        description=description,
        privacy=privacy,
        tags=tag_list,
        category_id=category_id,
        publish_at=publish_at,
        on_progress=on_progress,
    )
    if is_highlight and highlight_dir is not None:
        from highlight.shorts import sync_short_highlight_link

        synced = sync_short_highlight_link(highlight_dir, vid)
        if synced is not None and on_progress:
            on_progress(f"ссылка в шортсе → {synced.name}")
    if is_highlight:
        try:
            add_to_highlights_playlist(vid, on_progress=on_progress)
        except Exception as exc:
            if on_progress:
                on_progress(f"плейлист «Хайлайты» не обновлён: {exc}")
    if not package:
        return vid
    wait_until_processed(vid, on_progress=on_progress)
    cover_path = cover
    if cover_path is None:
        guess = title_file.with_name("cover.jpg")
        cover_path = guess if guess.is_file() else None
    try:
        localize_video_from_title_file(
            vid,
            title_file,
            cover=cover_path,
            upload_cover=False,
            tags=tag_list,
            on_progress=on_progress,
        )
    except Exception as exc:
        if on_progress:
            on_progress(f"упаковка (переводы) не прошла: {exc}")
        raise
    if cover_path is not None and cover_path.is_file():
        try:
            upload_thumbnail_retry(vid, cover_path, on_progress=on_progress)
        except Exception as exc:
            if on_progress:
                on_progress(f"обложку не залил: {exc}")
    return vid
