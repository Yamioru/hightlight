from __future__ import annotations

import json
import os
import re
import struct
import warnings
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from zoneinfo import ZoneInfo

import httpx
import yt_dlp
from yt_dlp.networking import Request
from yt_dlp.utils import download_range_func

from highlight.config import (
    DEFAULT_YT_CATEGORY_ID,
    FULL_SOURCE_MAX_HEIGHT,
    check_cancelled,
    ffmpeg_vencode,
    format_ts,
    run_cmd,
    which_ffmpeg,
    which_ffprobe,
)
from highlight.models import Cue, VideoMeta

warnings.filterwarnings("ignore", message=".*Python version 3.10.*")
warnings.filterwarnings("ignore", message=".*deprecated.*Python.*")

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_YT_ID_RE = re.compile(
    r"(?:v=|/shorts/|/live/|/embed/|youtu\.be/)([A-Za-z0-9_-]{11})"
)
_stream_info_cache: dict[str, dict] = {}
VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".m4v"}
SOURCE_HEIGHT_SLACK = 24


class _BufLogger:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def debug(self, msg: object) -> None:
        return

    def info(self, msg: object) -> None:
        return

    def warning(self, msg: object) -> None:
        text = str(msg)
        low = text.lower()
        if "po token" in low and "skipped" in low:
            return
        if any(tok in low for tok in ("error", "403", "400", "unable", "http", "forbidden")):
            self.lines.append(text)

    def error(self, msg: object) -> None:
        self.lines.append(str(msg))


class _YtLogger:
    def debug(self, msg: object) -> None:
        return

    def info(self, msg: object) -> None:
        return

    def warning(self, msg: object) -> None:
        text = str(msg)
        if "deprecated" in text.lower() or "python version 3.10" in text.lower():
            return

    def error(self, msg: object) -> None:
        return


def _cookie_opts() -> dict:
    opts: dict = {}
    cookiefile = (os.getenv("YT_COOKIES") or "").strip()
    if cookiefile:
        opts["cookiefile"] = cookiefile
    browser = (os.getenv("YT_COOKIES_FROM_BROWSER") or "").strip()
    if browser:
        # chrome | edge | firefox | ...
        opts["cookiesfrombrowser"] = (browser,)
    return opts


def _youtube_extractor_args() -> dict[str, list[str]]:
    """Innertube clients for media URLs.

    `web_safari` HLS and `android_vr` adaptive links currently 403. `web_embedded`
    still returns https m4a / 1080p without a GVS PO Token; `android` is a
    fallback (often only itag 18). Optional: YT_PLAYER_CLIENTS, YT_PO_TOKEN.
    """
    token = (os.getenv("YT_PO_TOKEN") or "").strip()
    custom = (os.getenv("YT_PLAYER_CLIENTS") or "").strip()
    if custom:
        clients = [c.strip() for c in custom.replace(";", ",").split(",") if c.strip()]
    elif token:
        clients = ["mweb", "web_embedded", "android"]
    elif _cookie_opts():
        clients = ["web_embedded", "android", "tv_downgraded"]
    else:
        clients = ["web_embedded", "android"]
    args: dict[str, list[str]] = {"player_client": clients}
    if token:
        args["po_token"] = [token]
    return args


def _ydl_opts(*, quiet: bool = True, player_clients: list[str] | None = None) -> dict:
    opts = _ydl_base(quiet=quiet)
    if player_clients:
        youtube = dict((opts.get("extractor_args") or {}).get("youtube") or {})
        youtube["player_client"] = list(player_clients)
        opts["extractor_args"] = {"youtube": youtube}
    return opts


def _ydl_base(*, quiet: bool = True) -> dict:
    """Shared yt-dlp options. Do not use ffmpeg as HTTP downloader."""
    opts: dict = {
        "quiet": quiet,
        "no_warnings": True,
        "logger": _YtLogger(),
        "socket_timeout": 30,
        "retries": 8,
        "fragment_retries": 8,
        "file_access_retries": 4,
        "concurrent_fragment_downloads": 4,
        "downloader": "native",
        "progress_hooks": [lambda _: check_cancelled()],
        "extractor_args": {"youtube": _youtube_extractor_args()},
        **_cookie_opts(),
    }
    return opts


_YT_CATEGORY_NAMES: dict[str, str] = {
    "film & animation": "1",
    "autos & vehicles": "2",
    "music": "10",
    "pets & animals": "15",
    "sports": "17",
    "short movies": "18",
    "travel & events": "19",
    "gaming": "20",
    "videoblogging": "21",
    "people & blogs": "22",
    "comedy": "23",
    "entertainment": "24",
    "news & politics": "25",
    "howto & style": "26",
    "how to & style": "26",
    "education": "27",
    "science & technology": "28",
    "nonprofits & activism": "29",
    "movies": "30",
    "anime/animation": "31",
    "action/adventure": "32",
    "classics": "33",
    "documentary": "35",
    "drama": "36",
    "family": "37",
    "foreign": "38",
    "horror": "39",
    "sci-fi/fantasy": "40",
    "thriller": "41",
    "shorts": "42",
    "shows": "43",
    "trailers": "44",
}
_YT_CATEGORY_IDS: dict[str, str] = {
    "1": "Film & Animation",
    "2": "Autos & Vehicles",
    "10": "Music",
    "15": "Pets & Animals",
    "17": "Sports",
    "19": "Travel & Events",
    "20": "Gaming",
    "22": "People & Blogs",
    "23": "Comedy",
    "24": "Entertainment",
    "25": "News & Politics",
    "26": "Howto & Style",
    "27": "Education",
    "28": "Science & Technology",
    "29": "Nonprofits & Activism",
}


def category_from_ydl(info: dict | None) -> tuple[str, str]:
    """YouTube categoryId + display name from yt-dlp info. Default Gaming."""
    raw = info or {}
    cid = str(raw.get("category_id") or raw.get("categoryId") or "").strip()
    if cid.isdigit() and cid in _YT_CATEGORY_IDS:
        return cid, _YT_CATEGORY_IDS[cid]
    names: list[str] = []
    cats = raw.get("categories") or []
    if isinstance(cats, list):
        names.extend(str(x) for x in cats if x)
    single = raw.get("category")
    if single:
        names.append(str(single))
    for name in names:
        mapped = _YT_CATEGORY_NAMES.get(name.strip().casefold())
        if mapped:
            return mapped, _YT_CATEGORY_IDS.get(mapped, name.strip())
    return DEFAULT_YT_CATEGORY_ID, _YT_CATEGORY_IDS[DEFAULT_YT_CATEGORY_ID]


def upload_date_from_ydl(info: dict | None) -> str:
    """Stream calendar day as YYYYMMDD. Prefer timestamp in Europe/Moscow."""
    raw = info or {}
    ts = raw.get("release_timestamp") or raw.get("timestamp")
    try:
        sec = int(float(ts))
    except (TypeError, ValueError):
        sec = 0
    if sec > 0:
        try:
            tz = ZoneInfo("Europe/Moscow")
        except Exception:
            tz = timezone.utc
        return datetime.fromtimestamp(sec, tz=tz).strftime("%Y%m%d")
    d = str(raw.get("upload_date") or raw.get("release_date") or "").strip()
    if len(d) >= 8 and d[:8].isdigit():
        return d[:8]
    return ""


def complete_stream_meta(
    meta: VideoMeta,
    info: dict | None = None,
    *,
    cached: dict | None = None,
    detect_game: bool = True,
) -> VideoMeta:
    """Fill category from yt-dlp; game name from cache or a small Gemini call."""
    cached = cached if isinstance(cached, dict) else {}
    date = upload_date_from_ydl(info) or str(cached.get("upload_date") or "").strip()
    if len(date) >= 8 and date[:8].isdigit():
        meta.upload_date = date[:8]
    if info:
        cid, cname = category_from_ydl(info)
        meta.category_id = cid
        meta.category_name = cname
    if cached.get("category_id") and not info:
        cid = str(cached.get("category_id") or "").strip()
        if cid.isdigit():
            meta.category_id = cid
            meta.category_name = str(
                cached.get("category_name") or _YT_CATEGORY_IDS.get(cid, "")
            )
    if "game" in cached:
        meta.game = str(cached.get("game") or "").strip()
        meta.game_en = str(cached.get("game_en") or "").strip()
        return meta
    if not detect_game or meta.game:
        return meta
    from highlight.selector import detect_stream_game

    tags = [str(x) for x in ((info or {}).get("tags") or []) if str(x).strip()]
    desc = str((info or {}).get("description") or "")[:1500]
    try:
        game, game_en = detect_stream_game(
            title=meta.title,
            tags=tags,
            description=desc,
            category_name=meta.category_name,
        )
        meta.game = game
        meta.game_en = game_en
    except Exception:
        pass
    return meta


def extract_meta(url: str) -> tuple[VideoMeta, dict]:
    from highlight.retry import retry_call

    def _once() -> tuple[VideoMeta, dict]:
        opts = {
            **_ydl_base(),
            "skip_download": True,
            "extract_flat": False,
        }
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
        if not info:
            raise RuntimeError("Не удалось получить метаданные видео.")
        if info.get("_type") == "playlist":
            entries = [e for e in (info.get("entries") or []) if e]
            if not entries:
                raise RuntimeError("Плейлист пустой.")
            info = entries[0]
        cid, cname = category_from_ydl(info)
        meta = VideoMeta(
            id=str(info.get("id") or ""),
            title=str(info.get("title") or "stream"),
            duration=float(info.get("duration") or 0),
            url=url,
            uploader=str(info.get("uploader") or info.get("channel") or ""),
            webpage_url=str(info.get("webpage_url") or url),
            category_id=cid,
            category_name=cname,
            upload_date=upload_date_from_ydl(info),
        )
        if not meta.id:
            raise RuntimeError("У видео нет id.")
        return meta, info

    return retry_call(_once, attempts=4, base=3.0, label="метаданные YouTube")


def _caption_tracks(info: dict) -> list[tuple[int, dict]]:
    """Prefer manual Russian, then auto Russian, then any ru-like."""
    scored: list[tuple[int, dict]] = []
    for group, base in (
        (info.get("subtitles") or {}, 0),
        (info.get("automatic_captions") or {}, 20),
    ):
        for lang, tracks in group.items():
            lang_l = lang.lower()
            if not isinstance(tracks, list):
                continue
            lang_score = 50
            if lang_l in {"ru", "ru-ru", "ru-orig"}:
                lang_score = 0
            elif lang_l.startswith("ru"):
                lang_score = 5
            else:
                continue
            for track in tracks:
                ext = str(track.get("ext") or "")
                ext_score = {"json3": 0, "vtt": 1, "srv3": 2, "srv2": 3, "srv1": 4}.get(ext, 9)
                scored.append((base + lang_score + ext_score, track | {"lang": lang}))
    scored.sort(key=lambda x: x[0])
    return scored


def download_captions(info: dict, dest_dir: Path) -> Path | None:
    tracks = _caption_tracks(info)
    dest_dir.mkdir(parents=True, exist_ok=True)
    for _, track in tracks:
        url = track.get("url")
        if not url:
            continue
        ext = str(track.get("ext") or "vtt")
        path = dest_dir / f"captions.{ext}"
        try:
            with httpx.Client(follow_redirects=True, timeout=60.0) as client:
                resp = client.get(url)
                resp.raise_for_status()
            path.write_bytes(resp.content)
            if path.stat().st_size > 20:
                return path
        except Exception:
            continue
    return None


def parse_caption_file(path: Path) -> list[Cue]:
    suffix = path.suffix.lower()
    if suffix == ".json3" or suffix == ".json":
        return parse_json3(path.read_text(encoding="utf-8"))
    return parse_vtt(path.read_text(encoding="utf-8"))


def parse_json3(raw: str) -> list[Cue]:
    data = json.loads(raw)
    cues: list[Cue] = []
    for event in data.get("events") or []:
        segs = event.get("segs") or []
        text = "".join(str(s.get("utf8") or "") for s in segs)
        text = _clean_caption_text(text)
        if not text:
            continue
        start = float(event.get("tStartMs") or 0) / 1000.0
        dur = float(event.get("dDurationMs") or 0) / 1000.0
        end = start + dur if dur > 0 else start + 1.5
        cues.append(Cue(start=start, end=end, text=text))
    return dedup_cues(cues)


def parse_vtt(raw: str) -> list[Cue]:
    cues: list[Cue] = []
    blocks = re.split(r"\n\s*\n", raw.replace("\r\n", "\n"))
    ts_re = re.compile(
        r"(\d{1,2}:)?\d{2}:\d{2}[.,]\d{3}\s*-->\s*(\d{1,2}:)?\d{2}:\d{2}[.,]\d{3}"
    )
    for block in blocks:
        lines = [ln.strip("\ufeff") for ln in block.split("\n") if ln.strip()]
        if not lines or lines[0].startswith("WEBVTT") or lines[0].startswith("NOTE"):
            continue
        ts_line = None
        text_lines: list[str] = []
        for ln in lines:
            if "-->" in ln:
                ts_line = ln
                text_lines = []
            elif ts_line is not None:
                text_lines.append(ln)
        if not ts_line:
            continue
        left, right = [p.strip() for p in ts_line.split("-->")]
        start = _vtt_ts(left.split()[0])
        end = _vtt_ts(right.split()[0])
        text = _clean_caption_text(" ".join(text_lines))
        if not text:
            continue
        cues.append(Cue(start=start, end=end, text=text))
    return dedup_cues(cues)


def _vtt_ts(token: str) -> float:
    token = token.replace(",", ".")
    parts = token.split(":")
    if len(parts) == 3:
        h, m, s = parts
    elif len(parts) == 2:
        h, m, s = "0", parts[0], parts[1]
    else:
        return 0.0
    return int(h) * 3600 + int(m) * 60 + float(s)


def _clean_caption_text(text: str) -> str:
    text = _TAG_RE.sub("", text)
    text = text.replace("&nbsp;", " ").replace("&amp;", "&")
    text = text.replace("&lt;", "<").replace("&gt;", ">")
    text = _WS_RE.sub(" ", text).strip()
    return text


def dedup_cues(cues: list[Cue]) -> list[Cue]:
    """YouTube auto-captions roll: later cue often contains previous words."""
    cleaned: list[Cue] = []
    for cue in cues:
        text = cue.text.strip()
        if not text:
            continue
        if not cleaned:
            cleaned.append(Cue(cue.start, cue.end, text))
            continue
        prev = cleaned[-1]
        if text == prev.text:
            prev.end = max(prev.end, cue.end)
            continue
        if text.startswith(prev.text) and len(text) > len(prev.text):
            extra = text[len(prev.text) :].strip()
            if extra:
                prev.end = min(prev.end, cue.start) if prev.end > cue.start else prev.end
                if prev.end <= prev.start:
                    prev.end = cue.start
                cleaned.append(Cue(cue.start, cue.end, extra))
            else:
                prev.end = max(prev.end, cue.end)
            continue
        if prev.text.startswith(text) and len(prev.text) > len(text):
            prev.end = max(prev.end, cue.end)
            continue
        cleaned.append(Cue(cue.start, cue.end, text))
    return [c for c in cleaned if c.end > c.start and c.text.strip()]


_AUDIO_FORMAT = "bestaudio[protocol^=http][protocol!*=m3u8]/bestaudio/best"
_AUDIO_EXTS = {".m4a", ".webm", ".mp3", ".opus", ".ogg", ".wav", ".mp4"}


def _is_forbidden(exc: BaseException) -> bool:
    blob = str(exc).lower()
    return "403" in blob or "forbidden" in blob


def _downloaded_audio_file(dest: Path, info: dict | None) -> Path:
    ext = None
    if info:
        req = info.get("requested_downloads") or [{}]
        if req and isinstance(req[0], dict):
            ext = req[0].get("ext")
        ext = ext or info.get("ext")
    raw = dest.parent / f"{dest.stem}.{ext or 'm4a'}"
    if raw.exists():
        return raw
    matches = [
        p
        for p in dest.parent.glob(f"{dest.stem}.*")
        if p.suffix.lower() in _AUDIO_EXTS
    ]
    if not matches:
        raise RuntimeError("Не удалось скачать аудио для расшифровки.")
    return matches[0]


def download_audio(url: str, dest: Path) -> Path:
    from highlight.retry import retry_call

    dest.parent.mkdir(parents=True, exist_ok=True)

    def _download_raw() -> Path:
        last_err: BaseException | None = None
        raw: Path | None = None
        for clients in (None, ["android"]):
            outtmpl = str(dest.with_suffix(""))
            opts = {
                **_ydl_opts(quiet=False, player_clients=clients),
                "format": _AUDIO_FORMAT,
                "outtmpl": outtmpl + ".%(ext)s",
                "noprogress": False,
            }
            try:
                with yt_dlp.YoutubeDL(opts) as ydl:
                    info = ydl.extract_info(url, download=True)
                raw = _downloaded_audio_file(dest, info)
                break
            except Exception as exc:
                last_err = exc
                if clients is None and _is_forbidden(exc):
                    continue
                raise
        if raw is None:
            raise RuntimeError(
                "YouTube отдал 403 на аудио. Обновите yt-dlp или задайте "
                "YT_COOKIES / YT_COOKIES_FROM_BROWSER."
            ) from last_err
        return raw

    raw = retry_call(_download_raw, attempts=4, base=4.0, label="скачивание аудио")
    ffmpeg = which_ffmpeg()
    wav = dest.with_suffix(".wav")
    run_cmd(
        [
            ffmpeg,
            "-y",
            "-i",
            str(raw),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(wav),
        ],
        capture=True,
        retries=2,
    )
    return wav


def is_valid_video(path: Path, *, min_bytes: int = 80_000) -> bool:
    """Reject audio-only / truncated files (ffmpeg 400 often yields 0 video frames)."""
    if not path.exists() or path.stat().st_size < min_bytes:
        return False
    try:
        proc = run_cmd(
            [
                which_ffprobe(),
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_type,width",
                "-of",
                "csv=p=0",
                str(path),
            ],
            capture=True,
            check=False,
        )
    except Exception:
        return False
    out = (proc.stdout or "").strip()
    return proc.returncode == 0 and "video" in out.lower() and bool(out)


def _unlink_invalid(path: Path, *, keep_part: bool = False) -> None:
    if path.exists() and not is_valid_video(path):
        try:
            path.unlink()
        except OSError:
            pass
    if keep_part:
        return
    part = Path(str(path) + ".part")
    if part.exists():
        try:
            part.unlink()
        except OSError:
            pass
    for leftover in path.parent.glob(f"{path.stem}*.part"):
        try:
            leftover.unlink()
        except OSError:
            pass


def _as_int(value: object) -> int:
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return 0


def _video_formats(height: int) -> list[str]:
    """Prefer requested preview height, then the nearest small source above it."""
    h = _as_int(height)
    need = max(1, h - SOURCE_HEIGHT_SLACK)
    capped = (
        f"bv*[height>={need}][height<={h}][ext=mp4]+ba[ext=m4a]/"
        f"b[height>={need}][height<={h}][ext=mp4]/"
        f"bv*[height>={need}][height<={h}]+ba/b[height>={need}][height<={h}]"
    )
    if h <= FULL_SOURCE_MAX_HEIGHT:
        ceiling = max(h, 360)
        nearest_above = (
            f"wv*[height>={need}][height<={ceiling}][ext=mp4]+ba[ext=m4a]/"
            f"b[height>={need}][height<={ceiling}][ext=mp4]/"
            f"wv*[height>={need}][height<={ceiling}]+ba/"
            f"b[height>={need}][height<={ceiling}]"
        )
        return [capped, nearest_above]
    classic = f"bestvideo[height>={need}][height<={h}]+bestaudio/best[height>={need}][height<={h}]"
    return [capped, f"{classic}/best"]


def _cached_stream_info(url: str, *, refresh: bool = False) -> dict:
    if refresh:
        _stream_info_cache.pop(url, None)
    cached = _stream_info_cache.get(url)
    if cached is not None:
        return cached
    opts = {
        **_ydl_base(quiet=True),
        "skip_download": True,
        "noplaylist": True,
    }
    opts.pop("format", None)
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
    if not info:
        raise RuntimeError("yt-dlp не вернул поток")
    if info.get("_type") == "playlist":
        entries = [e for e in (info.get("entries") or []) if e]
        if not entries:
            raise RuntimeError("плейлист пустой")
        info = entries[0]
    _stream_info_cache[url] = info
    return info


def _usable_format(fmt: dict) -> bool:
    if not fmt.get("url"):
        return False
    if fmt.get("has_drm"):
        return False
    proto = str(fmt.get("protocol") or "").lower()
    if "sabr" in proto or proto == "http_dash_segments":
        return False
    return True


def _is_hls(fmt: dict) -> bool:
    proto = str(fmt.get("protocol") or "").lower()
    url = str(fmt.get("url") or "").lower()
    return "m3u8" in proto or ".m3u8" in url.split("?", 1)[0]


def _pick_format_id(
    info: dict, height: int, *, prefer_hls: bool = True
) -> str | None:
    """Pick video(+audio) by numeric height. Avoid yt-dlp's height<= filter (str vs int).

    For highlight slices HLS is preferred: ffmpeg can skip playlist segments
    without HTTP Range. Progressive googlevideo 403s on Range; those use
    YouTube's `&range=` query instead.
    """
    limit = _as_int(height)
    need = max(0, limit - SOURCE_HEIGHT_SLACK)
    hls_muxed: list[tuple[int, int, int, str]] = []
    https_muxed: list[tuple[int, int, int, str]] = []
    hls_video: list[tuple[int, int, int, str]] = []
    https_video: list[tuple[int, int, int, str]] = []
    audios: list[tuple[int, str]] = []
    for fmt in info.get("formats") or []:
        if not _usable_format(fmt):
            continue
        fid = str(fmt.get("format_id") or "")
        if not fid or fid.endswith("-dashy"):
            continue
        vcodec = str(fmt.get("vcodec") or "none")
        acodec = str(fmt.get("acodec") or "none")
        h = _as_int(fmt.get("height"))
        if h > limit > 0:
            continue
        tbr = _as_int(fmt.get("tbr") or fmt.get("vbr") or fmt.get("abr"))
        avc = 1 if vcodec.startswith("avc") else 0
        key = (h, avc, tbr, fid)
        hls = _is_hls(fmt)
        if vcodec != "none" and acodec != "none":
            (hls_muxed if hls else https_muxed).append(key)
        elif vcodec != "none":
            (hls_video if hls else https_video).append(key)
        elif acodec != "none":
            ext = str(fmt.get("ext") or "").lower()
            container = 1 if ext in {"m4a", "mp4"} else 0
            audios.append((container, _as_int(fmt.get("abr") or fmt.get("tbr")), fid))
    for bucket in (hls_muxed, https_muxed, hls_video, https_video, audios):
        bucket.sort()

    def tall(bucket: list) -> bool:
        return bool(bucket) and bucket[-1][0] >= need

    def pair(videos: list, audio_list: list) -> str | None:
        if not videos:
            return None
        vid = videos[-1][-1]
        if audio_list:
            return f"{vid}+{audio_list[-1][-1]}"
        return vid

    if prefer_hls:
        if tall(hls_muxed):
            return hls_muxed[-1][-1]
        picked = pair(hls_video, audios) if tall(hls_video) else None
        if picked:
            return picked
    if tall(https_muxed):
        return https_muxed[-1][-1]
    if tall(https_video):
        picked = pair(https_video, audios)
        if picked:
            return picked
    if hls_muxed:
        return hls_muxed[-1][-1]
    picked = pair(hls_video, audios)
    if picked:
        return picked
    if https_muxed:
        return https_muxed[-1][-1]
    if https_video:
        return https_video[-1][-1]
    return None


def _formats_for_id(info: dict, fmt_id: str) -> list[dict]:
    wanted = [part for part in fmt_id.split("+") if part]
    by_id = {str(f.get("format_id")): f for f in (info.get("formats") or [])}
    return [by_id[part] for part in wanted if part in by_id and by_id[part].get("url")]


def _ffmpeg_headers(headers: dict | None) -> str:
    if not headers:
        return ""
    skip = {"content-length", "host", "connection", "transfer-encoding", "range"}
    lines = []
    for key, value in headers.items():
        if str(key).lower() in skip or not value:
            continue
        lines.append(f"{key}: {value}")
    return "\r\n".join(lines) + "\r\n" if lines else ""


def _fmt_http_headers(fmt: dict) -> dict[str, str]:
    headers = {
        str(k): str(v)
        for k, v in (fmt.get("http_headers") or {}).items()
        if v is not None
    }
    for key in list(headers):
        if key.lower() == "range":
            headers.pop(key, None)
    if not any(k.lower() == "referer" for k in headers):
        headers["Referer"] = "https://www.youtube.com/"
    return headers


def _fmt_filesize(fmt: dict) -> int:
    n = _as_int(fmt.get("filesize") or fmt.get("filesize_approx"))
    if n > 0:
        return n
    query = parse_qs(urlparse(str(fmt.get("url") or "")).query)
    return _as_int((query.get("clen") or ["0"])[0])


def _fmt_duration(fmt: dict, fallback: float = 0.0) -> float:
    try:
        dur = float(fmt.get("duration") or 0)
    except (TypeError, ValueError):
        dur = 0.0
    if dur > 1:
        return dur
    query = parse_qs(urlparse(str(fmt.get("url") or "")).query)
    try:
        dur = float((query.get("dur") or ["0"])[0] or 0)
    except (TypeError, ValueError):
        dur = 0.0
    return dur if dur > 1 else max(0.0, fallback)


def _iter_boxes(data: bytes, start: int = 0, end: int | None = None):
    pos = start
    limit = len(data) if end is None else min(end, len(data))
    while pos + 8 <= limit:
        size, typ_b = struct.unpack(">I4s", data[pos : pos + 8])
        try:
            typ = typ_b.decode("ascii")
        except UnicodeDecodeError:
            break
        header = 8
        if size == 1:
            if pos + 16 > limit:
                break
            size = struct.unpack(">Q", data[pos + 8 : pos + 16])[0]
            header = 16
        elif size == 0:
            size = limit - pos
        if size < header:
            break
        yield pos, typ, size, header
        pos += size


def _parse_sidx(
    data: bytes, box_pos: int, header: int, box_size: int
) -> list[tuple[int, int, float, float]]:
    payload = box_pos + header
    if payload + 8 > len(data):
        return []
    version = data[payload]
    pos = payload + 4
    pos += 4
    timescale = struct.unpack(">I", data[pos : pos + 4])[0]
    pos += 4
    if timescale <= 0:
        return []
    if version == 0:
        earliest, first_offset = struct.unpack(">II", data[pos : pos + 8])
        pos += 8
    else:
        earliest, first_offset = struct.unpack(">QQ", data[pos : pos + 16])
        pos += 16
    pos += 2
    count = struct.unpack(">H", data[pos : pos + 2])[0]
    pos += 2
    media_base = box_pos + box_size + first_offset
    segments: list[tuple[int, int, float, float]] = []
    t0 = earliest / timescale
    byte_off = media_base
    for _ in range(count):
        if pos + 12 > len(data):
            break
        word, dur, _sap = struct.unpack(">III", data[pos : pos + 12])
        pos += 12
        ref_type = word >> 31
        ref_size = word & 0x7FFFFFFF
        t1 = t0 + dur / timescale
        if ref_type == 0 and ref_size > 0:
            segments.append((byte_off, byte_off + ref_size - 1, t0, t1))
        byte_off += ref_size
        t0 = t1
    return segments


def _with_byte_range(url: str, start: int, end: int) -> str:
    """Append YouTube `&range=` without re-encoding sig/n (that would 403)."""
    base, sep, query = url.partition("?")
    parts = []
    if query:
        for chunk in query.split("&"):
            if not chunk or chunk.split("=", 1)[0] == "range":
                continue
            parts.append(chunk)
    parts.append(f"range={start}-{end}")
    return f"{base}?{'&'.join(parts)}"


def _http_range_bytes(
    ydl: yt_dlp.YoutubeDL, url: str, headers: dict, start: int, end: int
) -> bytes:
    if end < start:
        return b""
    req = Request(_with_byte_range(url, start, end), headers=headers)
    with ydl.urlopen(req) as resp:
        return resp.read()


def _http_range_to_file(
    ydl: yt_dlp.YoutubeDL,
    url: str,
    headers: dict,
    start: int,
    end: int,
    dest: Path,
    *,
    filesize: int = 0,
) -> None:
    expected = end - start + 1
    req = Request(_with_byte_range(url, start, end), headers=headers)
    dest.parent.mkdir(parents=True, exist_ok=True)
    got = 0
    with ydl.urlopen(req) as resp, dest.open("wb") as out:
        clen = _as_int(resp.headers.get("Content-Length"))
        if filesize > 0 and clen > max(expected * 3, 8_000_000) and clen > filesize * 0.4:
            raise RuntimeError("CDN отдал слишком много байт — range не сработал")
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            out.write(chunk)
            got += len(chunk)
            if filesize > 0 and got > max(expected * 3, 8_000_000) and got > filesize * 0.4:
                raise RuntimeError("CDN отдал слишком много байт — range не сработал")
    if got < min(expected, 2048):
        raise RuntimeError(f"range {start}-{end} слишком короткий ({got} б)")


def _write_init_and_media(
    ydl: yt_dlp.YoutubeDL,
    url: str,
    headers: dict,
    dest: Path,
    init_end: int,
    media_start: int,
    media_end: int,
    filesize: int,
) -> None:
    if media_start <= init_end + 1:
        _http_range_to_file(
            ydl, url, headers, 0, media_end, dest, filesize=filesize
        )
        return
    init = _http_range_bytes(ydl, url, headers, 0, init_end)
    with dest.open("wb") as out:
        out.write(init)
    media = dest.with_suffix(dest.suffix + ".mdat")
    try:
        _http_range_to_file(
            ydl, url, headers, media_start, media_end, media, filesize=filesize
        )
        with dest.open("ab") as out, media.open("rb") as src:
            while True:
                chunk = src.read(256 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    finally:
        try:
            media.unlink(missing_ok=True)
        except OSError:
            pass


def _download_time_slice(
    ydl: yt_dlp.YoutubeDL,
    fmt: dict,
    start: float,
    end: float,
    dest: Path,
    vod_duration: float,
) -> None:
    """Fetch only init + media bytes via YouTube `&range=`, never HTTP Range."""
    url = str(fmt.get("url") or "")
    if not url:
        raise RuntimeError("нет URL формата")
    headers = _fmt_http_headers(fmt)
    filesize = _fmt_filesize(fmt)
    duration = _fmt_duration(fmt, vod_duration)
    start = max(0.0, start)
    end = max(start + 0.5, end)
    head_end = min(max(filesize - 1, 0), 512 * 1024 - 1) if filesize else 512 * 1024 - 1
    head = _http_range_bytes(ydl, url, headers, 0, head_end)
    if len(head) < 64:
        raise RuntimeError("не удалось прочитать заголовок потока")

    sidx_box: tuple[int, int, int] | None = None
    for pos, typ, size, header in _iter_boxes(head):
        if typ != "sidx":
            continue
        if pos + size > len(head) and filesize:
            need = min(filesize - 1, pos + size - 1, 4 * 1024 * 1024 - 1)
            if need > head_end:
                head = _http_range_bytes(ydl, url, headers, 0, need)
            if pos + size > len(head):
                break
        sidx_box = (pos, header, size)
        break

    if sidx_box:
        pos, header, size = sidx_box
        segments = _parse_sidx(head, pos, header, size)
        pad = 1.25
        wanted = [s for s in segments if s[3] >= start - pad and s[2] <= end + pad]
        if not wanted and segments:
            wanted = [
                min(segments, key=lambda s: min(abs(s[2] - start), abs(s[3] - end)))
            ]
        if wanted:
            _write_init_and_media(
                ydl,
                url,
                headers,
                dest,
                pos + size - 1,
                wanted[0][0],
                wanted[-1][1],
                filesize,
            )
            return

    mdat_pos = None
    for pos, typ, size, header in _iter_boxes(head):
        if typ == "mdat":
            mdat_pos = pos + header
            break
    if duration <= 1 or filesize <= 0:
        raise RuntimeError("нет sidx и неизвестны duration/filesize")
    pad_s = 8.0
    b0 = int(max(0.0, start - pad_s) / duration * filesize)
    b1 = int(min(duration, end + pad_s) / duration * filesize)
    b1 = max(b1, b0 + 64 * 1024)
    b1 = min(b1, filesize - 1) if filesize else b1
    init_end = (mdat_pos - 1) if mdat_pos and mdat_pos > 8 else min(len(head), 2 * 1024 * 1024) - 1
    media_start = max(b0, init_end + 1)
    _write_init_and_media(
        ydl, url, headers, dest, init_end, media_start, b1, filesize
    )


def _first_pts(path: Path) -> float:
    for sel in ("v:0", "a:0"):
        proc = run_cmd(
            [
                which_ffprobe(),
                "-v",
                "error",
                "-select_streams",
                sel,
                "-show_entries",
                "packet=pts_time",
                "-of",
                "csv=p=0",
                "-read_intervals",
                "%+#4",
                str(path),
            ],
            capture=True,
            check=False,
        )
        for line in (proc.stdout or "").splitlines():
            token = line.split(",")[0].strip()
            try:
                val = float(token)
            except ValueError:
                continue
            if val == val and val >= 0:
                return val
    return 0.0


def _remux_slice(
    parts: list[Path], dest: Path, start: float, end: float
) -> tuple[bool, str]:
    if not parts:
        return False, "нет кусков"
    duration = max(0.5, end - start)
    ffmpeg = which_ffmpeg()
    cmd: list[str] = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
    for part in parts:
        # The compact file starts at the first downloaded segment, but keeps
        # absolute YouTube PTS. Seeking by the absolute stream timestamp makes
        # ffmpeg seek past this compact file and exit 0 with an empty output.
        relative_ss = max(0.0, start - _first_pts(part))
        if relative_ss > 0.05:
            cmd.extend(["-ss", f"{relative_ss:.3f}"])
        cmd.extend(["-i", str(part)])
    if len(parts) >= 2:
        cmd.extend(["-map", "0:v:0", "-map", "1:a:0"])
    cmd.extend(
        [
            "-t",
            f"{duration:.3f}",
            *ffmpeg_vencode(movflags=True),
            str(dest),
        ]
    )
    try:
        proc = run_cmd(cmd, check=False, capture=True)
    except OSError as exc:
        return False, f"ffmpeg: {exc}"
    if proc.returncode != 0 or not is_valid_video(dest):
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        if err:
            hint = err[-1]
        elif dest.exists():
            hint = (
                f"код {proc.returncode}, пустой/битый файл {dest.stat().st_size} Б "
                f"({probe_height(dest)}p, {probe_duration(dest):.2f}s)"
            )
        else:
            hint = f"код {proc.returncode}, файл не создан"
        _unlink_invalid(dest)
        return False, f"ffmpeg: {hint[:240]}"
    return True, ""


def _try_section_range(
    dest: Path,
    start: float,
    end: float,
    inputs: list[dict],
    vod_duration: float,
) -> tuple[bool, str]:
    """YouTube googlevideo: `&range=` query, not HTTP Range (ffmpeg -ss → 403)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    _unlink_invalid(dest)
    if not inputs:
        return False, "нет URL потока"
    raws: list[Path] = []
    try:
        with yt_dlp.YoutubeDL(_ydl_base()) as ydl:
            for i, fmt in enumerate(inputs):
                raw = dest.parent / f"{dest.stem}.r{i}.bin"
                raws.append(raw)
                _download_time_slice(ydl, fmt, start, end, raw, vod_duration)
        return _remux_slice(raws, dest, start, end)
    except Exception as exc:
        _unlink_invalid(dest)
        return False, str(exc)[:240]
    finally:
        for path in raws:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass


def _try_section_ffmpeg(
    dest: Path, start: float, end: float, inputs: list[dict]
) -> tuple[bool, str]:
    """HLS only: -ss on the playlist fetches just the needed segments."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    _unlink_invalid(dest)
    if not inputs:
        return False, "нет URL потока"
    if not all(_is_hls(item) for item in inputs):
        return False, "ffmpeg -ss на googlevideo даёт 403"
    ss = max(0.0, start)
    duration = max(0.5, end - start)
    ffmpeg = which_ffmpeg()
    cmd: list[str] = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
    for item in inputs:
        headers = item.get("http_headers") or {}
        cmd.extend(
            [
                "-rw_timeout",
                "15000000",
                "-reconnect",
                "1",
                "-reconnect_streamed",
                "1",
                "-reconnect_delay_max",
                "8",
            ]
        )
        ua = headers.get("User-Agent") or headers.get("user-agent")
        if ua:
            cmd.extend(["-user_agent", str(ua)])
        header = _ffmpeg_headers(headers)
        if header:
            cmd.extend(["-headers", header])
        cmd.extend(["-ss", f"{ss:.3f}", "-i", str(item["url"])])
    if len(inputs) >= 2:
        cmd.extend(["-map", "0:v:0", "-map", "1:a:0"])
    cmd.extend(
        [
            "-t",
            f"{duration:.3f}",
            *ffmpeg_vencode(movflags=True),
            str(dest),
        ]
    )
    try:
        proc = run_cmd(cmd, check=False, capture=True)
    except OSError as exc:
        return False, f"ffmpeg: {exc}"
    if proc.returncode != 0 or not is_valid_video(dest):
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        hint = err[-1] if err else f"код {proc.returncode}"
        _unlink_invalid(dest)
        return False, f"ffmpeg: {hint[:240]}"
    return True, ""


def _finalize_download(dest: Path) -> Path | None:
    video_exts = {".mp4", ".mkv", ".webm", ".mov"}
    candidates = []
    if dest.exists():
        candidates.append(dest)
    candidates.extend(
        p
        for p in dest.parent.glob(f"{dest.stem}.*")
        if p.suffix.lower() in video_exts
    )
    seen: set[Path] = set()
    for found in candidates:
        if found in seen:
            continue
        seen.add(found)
        if is_valid_video(found):
            if found != dest:
                dest.unlink(missing_ok=True)
                found.replace(dest)
            return dest
        try:
            found.unlink()
        except OSError:
            pass
    return None


def _try_section_ydl(
    url: str, dest: Path, start: float, end: float, fmt: str
) -> tuple[bool, str]:
    """HLS sections via yt-dlp. Progressive HTTP must not go through ffmpeg -ss."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    _unlink_invalid(dest)
    logger = _BufLogger()
    opts = {
        **_ydl_base(quiet=False),
        "format": fmt,
        "merge_output_format": "mp4",
        "outtmpl": str(dest.parent / f"{dest.stem}.%(ext)s"),
        "overwrites": True,
        "logger": logger,
        "noprogress": True,
        "download_ranges": download_range_func(None, [(max(0.0, start), max(start + 0.5, end))]),
        "force_keyframes_at_cuts": False,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])
    except Exception as exc:
        extra = str(exc).strip() or (logger.lines[-1] if logger.lines else "")
        return False, extra[:240]
    if _finalize_download(dest) is None:
        extra = (logger.lines[-1] if logger.lines else "") or "файл не собрался"
        return False, extra[:240]
    return True, ""


def source_path_for_height(work: Path, height: int) -> Path:
    """Preview VOD stays `source.mp4`; 1080p never overwrites it."""
    if _as_int(height) <= FULL_SOURCE_MAX_HEIGHT:
        return work / "source.mp4"
    return work / f"source.{int(height)}p.mp4"


def source_meets_height(path: Path | None, height: int) -> bool:
    if path is None or not is_valid_video(path, min_bytes=500_000):
        return False
    return probe_height(path) >= _as_int(height) - SOURCE_HEIGHT_SLACK


def pick_source_cache(work: Path, height: int, *, video_id: str = "") -> Path:
    found = find_source_video(work, video_id=video_id, min_height=height)
    if found:
        return found
    return source_path_for_height(work, height)


def ensure_full_source(
    url: str,
    work: Path,
    *,
    height: int = 1080,
    expected_duration: float = 0.0,
    explicit: Path | None = None,
    video_id: str = "",
) -> Path:
    """Full VOD into output/<id>/. Reuses a file tall enough; resumes .part."""
    work.mkdir(parents=True, exist_ok=True)
    if explicit is not None:
        path = explicit.expanduser().resolve()
        if not is_valid_video(path, min_bytes=80_000):
            raise RuntimeError(f"Файл --source не похож на видео: {path}")
        if not source_meets_height(path, height):
            raise RuntimeError(
                f"{path.name} {probe_height(path)}p ниже нужных {height}p"
            )
        return path
    found = find_source_video(
        work,
        video_id=video_id,
        expected_duration=expected_duration,
        min_height=height,
    )
    if found:
        return found

    dest = source_path_for_height(work, height)
    stem = dest.with_suffix("").name
    rejected_height = probe_height(dest) if dest.is_file() else 0
    rejected_duration = probe_duration(dest) if dest.is_file() else 0.0
    last_err: Exception | None = None
    for fmt in _video_formats(height):
        if dest.is_file() and (
            not source_meets_height(dest, height)
            or not is_complete_source(dest, expected_duration=expected_duration)
        ):
            try:
                dest.unlink()
            except OSError:
                pass
        opts = {
            **_ydl_base(quiet=False),
            "format": fmt,
            "merge_output_format": "mp4",
            "outtmpl": str(work / f"{stem}.%(ext)s"),
            "overwrites": True,
            "continuedl": True,
            "noprogress": False,
        }
        opts.pop("logger", None)
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([url])
            found = find_source_video(
                work,
                video_id=video_id,
                expected_duration=expected_duration,
                min_height=height,
            )
            if found:
                return found
            finalized = _finalize_download(dest)
            if (
                finalized
                and is_complete_source(finalized, expected_duration=expected_duration)
                and source_meets_height(finalized, height)
            ):
                return finalized
        except Exception as exc:
            last_err = exc
            continue
    actual = probe_height(dest) if dest.is_file() else rejected_height
    actual_duration = probe_duration(dest) if dest.is_file() else rejected_duration
    details: list[str] = []
    if actual:
        details.append(f"в кэше было {actual}p")
    if expected_duration >= 30 and actual_duration < expected_duration * 0.97:
        details.append(
            f"длительность {actual_duration:.0f}s вместо ~{expected_duration:.0f}s"
        )
    got = f" ({', '.join(details)})" if details else ""
    msg = (
        f"Нет исходного видео {height}p{got} в {work}. Положите туда "
        f"{dest.name} (или любой mp4/mkv/webm нужной высоты), "
        f"скачайте сами, либо поправьте VPN/cookies."
    )
    if last_err:
        msg += f" yt-dlp: {last_err}"
    raise RuntimeError(msg)


def cut_section_from_file(source: Path, dest: Path, start: float, end: float) -> Path:
    """Frame-accurate cut. Never `-c copy`: that starts at the previous keyframe."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    _unlink_invalid(dest)
    start = max(0.0, start)
    duration = max(0.5, end - start)
    ffmpeg = which_ffmpeg()
    run_cmd(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start:.3f}",
            "-i",
            str(source),
            "-t",
            f"{duration:.3f}",
            *ffmpeg_vencode(movflags=True),
            str(dest),
        ],
        capture=True,
    )
    if not is_valid_video(dest):
        raise RuntimeError(f"Локальная нарезка не дала видео: {dest.name}")
    return dest


def download_section(
    url: str,
    dest: Path,
    start: float,
    end: float,
    height: int = 1080,
    source_cache: Path | None = None,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if is_valid_video(dest) and source_meets_height(dest, height):
        return dest
    if dest.exists() and not source_meets_height(dest, height):
        try:
            dest.unlink()
        except OSError:
            pass
    _unlink_invalid(dest)
    start = max(0.0, start)
    end = max(start + 0.5, end)

    if source_meets_height(source_cache, height):
        return cut_section_from_file(source_cache, dest, start, end)

    errors: list[str] = []
    info: dict | None = None
    fmt_id: str | None = None
    vod_dur = 0.0
    for refresh in (False, True):
        try:
            info = _cached_stream_info(url, refresh=refresh)
            fmt_id = _pick_format_id(info, height, prefer_hls=True)
        except Exception as exc:
            raise RuntimeError(
                f"Не скачался фрагмент {format_ts(start)}–{format_ts(end)} в {height}p "
                f"({exc}). Весь {height}p-стрим не качаю — только куски хайлайта."
            ) from exc
        if not fmt_id:
            raise RuntimeError(
                f"Не скачался фрагмент {format_ts(start)}–{format_ts(end)} в {height}p "
                "(нет формата без DRM/SABR). Весь стрим не качаю — только куски хайлайта."
            )

        inputs = _formats_for_id(info, fmt_id)
        vod_dur = float(info.get("duration") or 0)
        hls = bool(inputs) and all(_is_hls(item) for item in inputs)
        if hls:
            ok, err = _try_section_ffmpeg(dest, start, end, inputs)
            if ok and _section_tall_enough(dest, height):
                return dest
            if dest.exists():
                try:
                    dest.unlink()
                except OSError:
                    pass
            if err:
                errors.append(err)
            ok, err = _try_section_ydl(url, dest, start, end, fmt_id)
            if ok and _section_tall_enough(dest, height):
                return dest
            if dest.exists():
                try:
                    dest.unlink()
                except OSError:
                    pass
            if err:
                errors.append(err)
            https_id = _pick_format_id(info, height, prefer_hls=False)
            if https_id and https_id != fmt_id:
                fmt_id = https_id
                inputs = _formats_for_id(info, fmt_id)
                hls = False

        if not hls:
            ok, err = _try_section_range(dest, start, end, inputs, vod_dur)
            if ok and _section_tall_enough(dest, height):
                return dest
            if dest.exists():
                try:
                    dest.unlink()
                except OSError:
                    pass
            if err:
                errors.append(err)

        blob = " ".join(errors).lower()
        if refresh or not any(tok in blob for tok in ("403", "forbidden", "expired")):
            break

    allow_full = _as_int(height) <= FULL_SOURCE_MAX_HEIGHT
    if allow_full and source_cache is not None:
        src = ensure_full_source(
            url,
            source_cache.parent,
            height=height,
            expected_duration=vod_dur,
            video_id=source_cache.parent.name,
        )
        return cut_section_from_file(src, dest, start, end)

    detail = " | ".join(dict.fromkeys(errors[-3:])) if errors else "неизвестная ошибка"
    raise RuntimeError(
        f"Не скачался фрагмент {format_ts(start)}–{format_ts(end)} в {height}p "
        f"({detail}). Весь {height}p-стрим не качаю — только куски хайлайта."
    )


def _section_tall_enough(path: Path, height: int) -> bool:
    if not is_valid_video(path):
        return False
    got = probe_height(path)
    limit = _as_int(height)
    if got == 0 or got >= limit - SOURCE_HEIGHT_SLACK:
        return True
    return limit >= 1080 and got >= 720


def safe_filename(name: str, limit: int = 80) -> str:
    name = re.sub(r"[^\w\s\-а-яА-ЯёЁ]+", "", name, flags=re.UNICODE)
    name = _WS_RE.sub("_", name).strip("_")
    return (name or "video")[:limit]


def host_ok(url: str) -> bool:
    host = urlparse(url).netloc.lower()
    return "youtube.com" in host or "youtu.be" in host


def video_id_from_url(url: str) -> str | None:
    parsed = urlparse(url)
    if parsed.path == "/watch":
        from urllib.parse import parse_qs

        vids = parse_qs(parsed.query).get("v") or []
        if vids and re.fullmatch(r"[A-Za-z0-9_-]{11}", vids[0]):
            return vids[0]
    m = _YT_ID_RE.search(url)
    return m.group(1) if m else None


def probe_height(path: Path) -> int:
    try:
        proc = run_cmd(
            [
                which_ffprobe(),
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=height",
                "-of",
                "csv=p=0",
                str(path),
            ],
            capture=True,
            check=False,
        )
        return int(float((proc.stdout or "").strip().splitlines()[0]))
    except Exception:
        return 0


def probe_duration(path: Path) -> float:
    try:
        proc = run_cmd(
            [
                which_ffprobe(),
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "csv=p=0",
                str(path),
            ],
            capture=True,
            check=False,
        )
        return float((proc.stdout or "").strip())
    except Exception:
        return 0.0


def is_complete_source(
    path: Path, *, expected_duration: float = 0.0, min_bytes: int = 500_000
) -> bool:
    if not is_valid_video(path, min_bytes=min_bytes):
        return False
    if expected_duration < 30:
        return True
    dur = probe_duration(path)
    return dur >= expected_duration * 0.97


def find_source_video(
    work: Path,
    *,
    video_id: str = "",
    expected_duration: float = 0.0,
    min_height: int = 0,
) -> Path | None:
    """Reuse a full VOD already in the video folder (any name / any downloader)."""
    if not work.exists():
        return None
    preferred: list[Path] = []
    names: list[str] = []
    if min_height > FULL_SOURCE_MAX_HEIGHT:
        names.append(f"source.{int(min_height)}p")
    names.extend(["source", "video", "stream"])
    if video_id:
        names.append(video_id)
    for name in names:
        for ext in VIDEO_EXTS:
            preferred.append(work / f"{name}{ext}")
    seen: set[Path] = set()

    def usable(path: Path) -> bool:
        if not is_complete_source(path, expected_duration=expected_duration):
            return False
        if min_height <= 0:
            return True
        return source_meets_height(path, min_height)

    for path in preferred:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        if usable(path):
            return path
    extras: list[Path] = []
    for path in work.iterdir():
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTS:
            continue
        if path.name.endswith(".part") or path in seen:
            continue
        extras.append(path)
    extras.sort(
        key=lambda p: (probe_height(p), p.stat().st_size),
        reverse=True,
    )
    for path in extras:
        if usable(path):
            return path
    return None


def extract_wav(src: Path, wav: Path) -> Path:
    wav.parent.mkdir(parents=True, exist_ok=True)
    if wav.exists() and wav.stat().st_size > 10_000:
        return wav
    ffmpeg = which_ffmpeg()
    run_cmd(
        [
            ffmpeg,
            "-y",
            "-i",
            str(src),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(wav),
        ],
        capture=True,
    )
    if not wav.exists() or wav.stat().st_size < 1000:
        raise RuntimeError(f"Не удалось вытащить аудио из {src.name}")
    return wav
