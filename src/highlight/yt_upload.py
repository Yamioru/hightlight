from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

from highlight.config import (
    fit_youtube_tags,
    load_youtube_tags,
    resolve_upload_category,
    resolve_upload_tags,
    youtube_snippet_language,
)
from highlight.yt_localize import (
    parse_title_file,
    upload_thumbnail,
    youtube_service,
)

ProgressCb = Callable[[str], None] | None

_GAMING_CATEGORY = "20"
_PRIVACY = frozenset({"unlisted", "private", "public"})
_HIGHLIGHT_PLAYLIST_NAMES = frozenset({"хайлайты", "highlights"})
HIGHLIGHT_KEEP_DEFAULT = 10
_YT_DELETE_QUOTA = 50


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


def _playlist_title(item: dict[str, Any]) -> str:
    return str((item.get("snippet") or {}).get("title") or "").strip()


def find_highlights_playlist(
    *,
    force_login: bool = False,
) -> dict[str, str]:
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
    exact = [
        item
        for item in playlists
        if _playlist_title(item).casefold() in _HIGHLIGHT_PLAYLIST_NAMES
    ]
    fuzzy = [item for item in playlists if "хайлайт" in _playlist_title(item).casefold()]
    chosen = exact or fuzzy or (playlists if len(playlists) == 1 else [])
    if not chosen:
        names = ", ".join(_playlist_title(item) for item in playlists[:8]) or "нет плейлистов"
        raise RuntimeError(
            f"Не нашёл единственный плейлист «Хайлайты» (доступны: {names})."
        )
    playlist = chosen[0]
    playlist_id = str(playlist.get("id") or "")
    playlist_title = _playlist_title(playlist)
    if not playlist_id:
        raise RuntimeError("YouTube не вернул id плейлиста «Хайлайты».")
    return {"id": playlist_id, "title": playlist_title}


def _highlight_item_row(item: dict[str, Any]) -> dict[str, str] | None:
    sn = item.get("snippet") or {}
    details = item.get("contentDetails") or {}
    vid = str(details.get("videoId") or "")
    if not vid:
        vid = str((sn.get("resourceId") or {}).get("videoId") or "")
    if not vid:
        return None
    title = str(sn.get("title") or "").strip()
    if title.casefold() in {"deleted video", "private video"}:
        return None
    published = str(details.get("videoPublishedAt") or sn.get("publishedAt") or "")
    return {"id": vid, "title": title, "published": published}


def list_highlight_videos(*, force_login: bool = False) -> dict[str, Any]:
    """All videos currently in the channel's Highlights playlist."""
    found = find_highlights_playlist(force_login=force_login)
    yt = youtube_service(force_login=False)
    items: list[dict[str, str]] = []
    page_token: str | None = None
    try:
        while True:
            response = (
                yt.playlistItems()
                .list(
                    part="snippet,contentDetails",
                    playlistId=found["id"],
                    maxResults=50,
                    pageToken=page_token,
                )
                .execute()
            )
            for raw in response.get("items") or []:
                row = _highlight_item_row(raw)
                if row is not None:
                    items.append(row)
            page_token = str(response.get("nextPageToken") or "") or None
            if not page_token:
                break
    except HttpError as exc:
        raise RuntimeError(f"YouTube playlistItems.list: {exc}") from exc
    return {
        "playlist_id": found["id"],
        "playlist_title": found["title"],
        "videos": items,
    }


def plan_highlight_prune(
    videos: list[dict[str, str]],
    keep: int = HIGHLIGHT_KEEP_DEFAULT,
) -> dict[str, Any]:
    """Keep the newest `keep` highlights; the rest are deletion candidates."""
    keep_n = max(1, int(keep))
    ordered = sorted(
        videos,
        key=lambda row: str(row.get("published") or ""),
        reverse=True,
    )
    stay = ordered[:keep_n]
    drop = ordered[keep_n:]
    return {
        "keep": keep_n,
        "total": len(ordered),
        "keep_videos": stay,
        "delete_videos": drop,
        "quota_note": (
            f"удаление {len(drop)} хайлайтов ≈ {len(drop) * _YT_DELETE_QUOTA} единиц "
            f"квоты YouTube (videos.delete)."
        ),
    }


def delete_old_highlights(
    *,
    keep: int = HIGHLIGHT_KEEP_DEFAULT,
    dry_run: bool = False,
    force_login: bool = False,
    on_progress: ProgressCb = None,
) -> dict[str, Any]:
    """Delete Highlights-playlist videos older than the newest `keep`."""
    listing = list_highlight_videos(force_login=force_login)
    plan = plan_highlight_prune(listing["videos"], keep=keep)
    plan["playlist_id"] = listing["playlist_id"]
    plan["playlist_title"] = listing["playlist_title"]
    drop = list(plan["delete_videos"])
    if on_progress:
        on_progress(
            f"плейлист «{listing['playlist_title']}»: {plan['total']} роликов, "
            f"оставить {plan['keep']}"
        )
        on_progress(plan["quota_note"])
    if not drop:
        if on_progress:
            on_progress("удалять нечего")
        plan["deleted"] = []
        plan["failed"] = []
        return plan
    if dry_run:
        for row in drop:
            if on_progress:
                on_progress(f"dry-run удалил бы {row['id']} — {row.get('title') or ''}")
        plan["deleted"] = []
        plan["failed"] = []
        return plan
    yt = youtube_service(force_login=False)
    deleted: list[str] = []
    failed: list[dict[str, str]] = []
    for row in drop:
        vid = row["id"]
        title = str(row.get("title") or "")
        try:
            yt.videos().delete(id=vid).execute()
        except HttpError as exc:
            failed.append({"id": vid, "title": title, "error": str(exc)})
            if on_progress:
                on_progress(f"не удалился {vid}: {exc}")
            continue
        deleted.append(vid)
        if on_progress:
            on_progress(f"удалил {vid} — {title}")
    plan["deleted"] = deleted
    plan["failed"] = failed
    if on_progress:
        on_progress(f"готово: удалено {len(deleted)}, ошибок {len(failed)}")
    return plan


def add_to_highlights_playlist(
    video_id: str,
    *,
    force_login: bool = False,
    on_progress: ProgressCb = None,
) -> dict[str, str]:
    """Add a video once to the channel's Highlights playlist."""
    found = find_highlights_playlist(force_login=force_login)
    yt = youtube_service(force_login=False)
    playlist_id = found["id"]
    playlist_title = found["title"]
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
    from highlight.retry import retry_call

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
            **youtube_snippet_language(),
        },
        "status": status,
    }

    def _insert() -> str:
        yt = youtube_service(force_login=force_login)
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
                status_chunk, response = request.next_chunk()
                if status_chunk is not None and on_progress:
                    pct = int(status_chunk.progress() * 100)
                    if pct != last_pct and pct % 5 == 0:
                        last_pct = pct
                        on_progress(f"загрузка {pct}%")
        except HttpError as exc:
            raise RuntimeError(f"YouTube videos.insert: {exc}") from exc
        vid = str((response or {}).get("id") or "")
        if not vid:
            raise RuntimeError("YouTube не вернул id после загрузки.")
        return vid

    vid = retry_call(
        _insert,
        attempts=4,
        base=5.0,
        label="videos.insert",
        on_progress=on_progress,
    )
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
    from highlight.retry import is_transient

    yt = youtube_service(force_login=False)
    deadline = time.time() + timeout_sec
    last = ""
    while time.time() < deadline:
        try:
            resp = yt.videos().list(part="status,processingDetails", id=video_id).execute()
        except HttpError as exc:
            if is_transient(exc):
                if on_progress:
                    on_progress(f"videos.list временно недоступен: {exc}")
                time.sleep(8.0)
                continue
            raise RuntimeError(f"YouTube videos.list: {exc}") from exc
        items = resp.get("items") or []
        if not items:
            # Processing index lag — wait, don't abort overnight.
            if on_progress and last != "missing":
                on_progress(f"видео {video_id} ещё не в API — жду…")
                last = "missing"
            time.sleep(8.0)
            continue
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
    existing_video_id: str | None = None,
) -> str:
    """Upload mp4, then optionally the existing localize/thumbnail pipeline."""
    from highlight.retry import retry_call
    from highlight.yt_localize import localize_video_from_title_file

    if not title_file.is_file():
        raise RuntimeError(f"Нет title.txt: {title_file}")
    title, description = parse_title_file(title_file)
    tag_list = resolve_upload_tags(title_file)
    category_id = resolve_upload_category(title_file)
    existing = (existing_video_id or "").strip()
    if existing:
        vid = existing
        if on_progress:
            on_progress(f"уже залито ранее: https://youtu.be/{vid} — пропускаю upload")
    else:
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
        from highlight.config import save_highlight_youtube_id
        from highlight.shorts import sync_short_highlight_link

        save_highlight_youtube_id(highlight_dir, vid)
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

        def _localize() -> None:
            localize_video_from_title_file(
                vid,
                title_file,
                cover=cover_path,
                upload_cover=False,
                tags=tag_list,
                on_progress=on_progress,
            )

        retry_call(
            _localize,
            attempts=4,
            base=5.0,
            label="упаковка (переводы)",
            on_progress=on_progress,
        )
    except Exception as exc:
        if on_progress:
            on_progress(f"упаковка (переводы) не прошла — продолжаю без неё: {exc}")
    if cover_path is not None and cover_path.is_file():
        try:
            upload_thumbnail_retry(vid, cover_path, on_progress=on_progress)
        except Exception as exc:
            if on_progress:
                on_progress(f"обложку не залил: {exc}")
    return vid
