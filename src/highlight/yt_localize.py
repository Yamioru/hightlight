from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from pathlib import Path
from typing import Any, Callable

from google import genai
from google.auth.transport.requests import Request
from google.genai import types
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from highlight.config import (
    DEFAULT_YT_LANGUAGE,
    ROOT,
    parse_json_loose,
    sleep_backoff,
)
from highlight.gemini_client import (
    api_key_id,
    block_pair,
    client_for,
    log_gemini_request,
    next_pair,
    note_key_swap,
    note_success,
    ready_pairs,
    resolve_keys,
    skip_missing_pair,
    wait_s_pairs,
)
from highlight.gemini_limit import classify_quota

# YouTube auto-dubbing language catalog (Help Center matrix), excl. Russian default.
# Codes are BCP-47 for videos.localizations. From Russian audio YouTube usually
# auto-dubs only into English; the rest still helps search via translated metadata.
AUTO_DUB_LOCALES: tuple[tuple[str, str], ...] = (
    ("en", "English"),
    ("es", "Spanish"),
    ("hi", "Hindi"),
    ("pt", "Portuguese"),
    ("ar", "Arabic"),
    ("id", "Indonesian"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("de", "German"),
    ("fr", "French"),
    ("tr", "Turkish"),
    ("vi", "Vietnamese"),
    ("zh-Hans", "Chinese (Simplified)"),
    ("uk", "Ukrainian"),
    ("pl", "Polish"),
)

YT_SCOPES = ("https://www.googleapis.com/auth/youtube.force-ssl",)
DEFAULT_TOKEN_PATH = ROOT / ".yt_oauth_token.json"
_TITLE_MAX = 100
_GEMINI_TIMEOUT_MS = 40_000
# Fast non-thinking models only. Pipeline GEMINI_MODEL (3.6-flash) is too slow here.
_LOCALIZE_MODELS = (
    "gemini-2.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-2.0-flash",
    "gemini-2.5-flash",
    "gemini-flash-latest",
)
_logged_localize_model = False

ProgressCb = Callable[[str], None] | None

_CHAPTER_LINE = re.compile(
    r"^(\d{1,2}:\d{2}(?::\d{2})?)\s*[—–\-]\s*(.+)$"
)
_STREAM_URL = re.compile(r"(https?://\S+)")
_HEAD_TC = re.compile(r"^таймкоды\s*:", re.I)
_HEAD_STREAM = re.compile(r"^на стриме\s*:", re.I)


def oauth_client_path() -> Path:
    import os

    raw = (os.getenv("YT_OAUTH_CLIENT") or "").strip()
    if not raw:
        raise RuntimeError(
            "Нет YT_OAUTH_CLIENT в .env. Скачайте OAuth Client JSON "
            "(Desktop app) из Google Cloud Console и укажите путь. "
            "Одного API Key недостаточно — для записи в Studio нужен OAuth."
        )
    path = Path(raw).expanduser()
    if not path.is_file():
        raise RuntimeError(f"Файл OAuth-клиента не найден: {path}")
    return path


def token_path() -> Path:
    import os

    raw = (os.getenv("YT_OAUTH_TOKEN") or "").strip()
    return Path(raw).expanduser() if raw else DEFAULT_TOKEN_PATH


def youtube_service(*, force_login: bool = False):
    """OAuth desktop flow; token cached for next runs."""
    tok = token_path()
    creds: Credentials | None = None
    if tok.is_file() and not force_login:
        creds = Credentials.from_authorized_user_file(str(tok), YT_SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except Exception as exc:
                msg = str(exc).lower()
                if "invalid_grant" in msg:
                    raise
                # Transient refresh flake — one more try after a short pause.
                time.sleep(2.0)
                creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                str(oauth_client_path()), YT_SCOPES
            )
            creds = flow.run_local_server(port=0, prompt="consent")
        tok.parent.mkdir(parents=True, exist_ok=True)
        tok.write_text(creds.to_json(), encoding="utf-8")
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def parse_title_file(path: Path) -> tuple[str, str]:
    """Return (title, full description) from highlight title.txt."""
    title, prose, chapters, stream = split_title_file(path)
    parts = [prose] if prose else []
    if chapters:
        parts.append("Таймкоды:")
        parts.extend(f"{ts} — {label}" for ts, label in chapters)
    if stream:
        if parts:
            parts.append("")
        parts.append("На стриме:")
        parts.extend(f"{label}  {url}" for label, url in stream)
    description = "\n".join(parts).strip() or title
    return title, description


def split_title_file(
    path: Path,
) -> tuple[str, str, list[tuple[str, str]], list[tuple[str, str]]]:
    """title, prose, [(ts, chapter)], [(label, url)]."""
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n").strip()
    if not text:
        raise RuntimeError(f"Пустой файл: {path}")
    lines = text.split("\n")
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i >= len(lines):
        raise RuntimeError(f"В {path.name} нет заголовка")
    title = lines[i].strip()
    i += 1
    while i < len(lines) and not lines[i].strip():
        i += 1
    while i < len(lines) and lines[i].strip():
        line = lines[i].strip()
        if _HEAD_TC.match(line) or _HEAD_STREAM.match(line):
            break
        if len(line) > 80 or line.endswith((".", "!", "?", "…")):
            break
        i += 1
    while i < len(lines) and not lines[i].strip():
        i += 1

    prose_lines: list[str] = []
    chapters: list[tuple[str, str]] = []
    stream: list[tuple[str, str]] = []
    mode = "prose"
    while i < len(lines):
        raw = lines[i]
        line = raw.strip()
        i += 1
        if not line:
            if mode == "prose" and prose_lines:
                prose_lines.append("")
            continue
        if _HEAD_TC.match(line):
            mode = "chapters"
            continue
        if _HEAD_STREAM.match(line):
            mode = "stream"
            continue
        if mode == "prose":
            prose_lines.append(line)
            continue
        if mode == "chapters":
            m = _CHAPTER_LINE.match(line)
            if m:
                chapters.append((m.group(1), m.group(2).strip()))
            continue
        # stream: "Label  https://..."
        um = _STREAM_URL.search(line)
        if um:
            label = line[: um.start()].strip()
            stream.append((label or "Момент", um.group(1)))
        else:
            stream.append((line, ""))
    prose = "\n".join(prose_lines).strip()
    return title, prose, chapters, stream


def _clip_title(title: str) -> str:
    t = (title or "").strip()
    if len(t) <= _TITLE_MAX:
        return t
    return t[: _TITLE_MAX - 1].rstrip() + "…"


def _localize_models() -> tuple[str, ...]:
    import os

    extra = (os.getenv("GEMINI_LOCALIZE_MODEL") or "").strip()
    ordered: list[str] = []
    for name in ((extra,) if extra else ()) + _LOCALIZE_MODELS:
        if name and name not in ordered:
            ordered.append(name)
    return tuple(ordered)


def _client(key: str | None = None) -> genai.Client:
    """Compat wrapper — prefer client_for(key) for multi-key."""
    return client_for(key or resolve_keys()[0], timeout_ms=_GEMINI_TIMEOUT_MS)


def _gemini_json(prompt: str, *, temperature: float = 0.2) -> dict[str, Any]:
    global _logged_localize_model
    keys = resolve_keys()
    models = _localize_models()
    last_err: Exception | None = None
    last_key = keys[0]
    # Walk ready (key, model) pairs; block per-key slots on quota.
    deadline = time.monotonic() + 180.0
    while time.monotonic() < deadline:
        pairs = ready_pairs(keys, models)
        if not pairs:
            wait = wait_s_pairs(keys, models)
            if wait is None:
                break
            time.sleep(min(wait, 10.0))
            continue
        key, model = pairs[0]
        if key != last_key:
            note_key_swap(last_key, key, "localize")
            last_key = key
        client = client_for(key, timeout_ms=_GEMINI_TIMEOUT_MS)
        use_temp = True
        thinking = True
        switched = False
        for attempt in range(3):
            started = time.perf_counter()
            try:

                def _call(
                    cfg_temp: bool = use_temp,
                    cfg_think: bool = thinking,
                ) -> dict[str, Any]:
                    cfg: dict[str, Any] = {"response_mime_type": "application/json"}
                    if cfg_temp:
                        cfg["temperature"] = temperature
                    if cfg_think:
                        try:
                            cfg["thinking_config"] = types.ThinkingConfig(
                                thinking_budget=0
                            )
                        except Exception:
                            pass
                    response = client.models.generate_content(
                        model=model,
                        contents=prompt,
                        config=types.GenerateContentConfig(**cfg),
                    )
                    data = parse_json_loose((response.text or "").strip())
                    if not isinstance(data, dict):
                        raise ValueError("Gemini вернул не объект")
                    return data

                with ThreadPoolExecutor(max_workers=1) as pool:
                    fut = pool.submit(_call)
                    try:
                        data = fut.result(timeout=_GEMINI_TIMEOUT_MS / 1000 + 5)
                    except FuturesTimeout as exc:
                        raise TimeoutError(
                            f"Gemini {model} не ответил за {_GEMINI_TIMEOUT_MS // 1000}с"
                        ) from exc
                log_gemini_request(
                    source="localize",
                    label="localize",
                    key=key,
                    model=model,
                    prompt=prompt,
                    attempt=attempt + 1,
                    ok=True,
                    elapsed_ms=(time.perf_counter() - started) * 1000.0,
                    response_chars=len(json.dumps(data, ensure_ascii=False)),
                )
                if not _logged_localize_model:
                    print(f"Gemini localize: {model} [{api_key_id(key)}]")
                    _logged_localize_model = True
                note_success(key, model)
                return data
            except Exception as exc:
                last_err = exc
                log_gemini_request(
                    source="localize",
                    label="localize",
                    key=key,
                    model=model,
                    prompt=prompt,
                    attempt=attempt + 1,
                    ok=False,
                    elapsed_ms=(time.perf_counter() - started) * 1000.0,
                    error=str(exc),
                )
                msg = str(exc).lower()
                if thinking and any(
                    w in msg for w in ("thinking", "budget", "not supported")
                ):
                    thinking = False
                    continue
                if use_temp and any(
                    w in msg
                    for w in (
                        "temperature",
                        "sampling",
                        "thinking",
                        "not supported",
                        "unknown",
                    )
                ):
                    use_temp = False
                    continue
                if "429" in msg or "resource exhausted" in msg or "quota" in msg:
                    quota = classify_quota(exc)
                    if quota:
                        kind, wait_s = quota
                        block_pair(key, model, kind, wait_s)
                        nxt = next_pair(keys, models, key, model)
                        if nxt and nxt[0] != key:
                            note_key_swap(key, nxt[0], f"лимит {kind.upper()}")
                    switched = True
                    break
                if "not found" in msg or ("invalid" in msg and "model" in msg):
                    skip_missing_pair(key, model)
                    switched = True
                    break
                if "timeout" in msg or "timed out" in msg:
                    switched = True
                    break
                sleep_backoff(attempt, base=2.0)
        if switched:
            continue
        # exhausted attempts on this pair without switching — cool briefly
        block_pair(key, model, "rpm", 5.0)
    raise RuntimeError(f"Gemini не ответил: {last_err}")


def _rebuild_description(
    prose: str,
    chapters: list[tuple[str, str]],
    stream: list[tuple[str, str]],
    *,
    tc_head: str,
    stream_head: str,
    chapter_labels: list[str],
    stream_labels: list[str],
) -> str:
    parts: list[str] = []
    if prose:
        parts.append(prose)
    if chapters:
        if parts:
            parts.append("")
        parts.append(tc_head)
        for (ts, _), label in zip(chapters, chapter_labels):
            parts.append(f"{ts} — {label}")
    if stream:
        if parts:
            parts.append("")
        parts.append(stream_head)
        for (_old, url), label in zip(stream, stream_labels):
            if url:
                parts.append(f"{label}  {url}")
            else:
                parts.append(label)
    return "\n".join(parts).strip()


def translate_packaging(
    title: str,
    description: str,
    locales: list[tuple[str, str]] | None = None,
    *,
    prose: str = "",
    chapters: list[tuple[str, str]] | None = None,
    stream: list[tuple[str, str]] | None = None,
    resume_path: Path | None = None,
    fresh: bool = False,
    on_progress: ProgressCb = None,
) -> dict[str, dict[str, str]]:
    """Translate packaging into auto-dub locales via Gemini (small payloads).

    Saves to resume_path after every successful chunk so Ctrl+C doesn't lose work.
    """
    chapters = chapters or []
    stream = stream or []
    if not prose:
        prose = description
        chapters = []
        stream = []
    chapter_ru = [label for _, label in chapters]
    stream_ru = [label for label, _ in stream]
    targets = list(locales or AUTO_DUB_LOCALES)
    out: dict[str, dict[str, str]] = {}
    if resume_path and resume_path.is_file() and not fresh:
        try:
            raw = json.loads(resume_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for code, item in raw.items():
                    if (
                        isinstance(item, dict)
                        and str(item.get("title") or "").strip()
                        and str(item.get("description") or "").strip()
                    ):
                        out[str(code)] = {
                            "title": _clip_title(str(item["title"])),
                            "description": str(item["description"]).strip(),
                        }
        except Exception:
            out = {}
        if out and on_progress:
            on_progress(f"продолжаю с {len(out)} уже сохранённых локалей")

    pending = [(c, n) for c, n in targets if c not in out]
    if not pending:
        if on_progress:
            on_progress("все локали уже в файле — перевод пропускаю")
        return out

    payload = {
        "title": title,
        "prose": prose,
        "chapter_titles": chapter_ru,
        "stream_labels": stream_ru,
        "section_headers": {"timecodes": "Таймкоды:", "on_stream": "На стриме:"},
    }

    def _save() -> None:
        if resume_path is None:
            return
        resume_path.parent.mkdir(parents=True, exist_ok=True)
        resume_path.write_text(
            json.dumps(out, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if on_progress:
            on_progress(f"сохранил {len(out)}/{len(targets)} → {resume_path.name}")

    def _ingest(chunk: list[tuple[str, str]], data: dict[str, Any]) -> list[str]:
        locs = data.get("localizations") or data
        if not isinstance(locs, dict):
            raise RuntimeError("Gemini: нет localizations")
        missing: list[str] = []
        for code, _name in chunk:
            item = locs.get(code) or locs.get(code.replace("-", "_"))
            if not isinstance(item, dict):
                missing.append(code)
                continue
            t = _clip_title(str(item.get("title") or "").strip())
            p = str(item.get("prose") or prose).strip()
            ch_labels = item.get("chapter_titles") or chapter_ru
            st_labels = item.get("stream_labels") or stream_ru
            if not isinstance(ch_labels, list):
                ch_labels = chapter_ru
            if not isinstance(st_labels, list):
                st_labels = stream_ru
            ch_labels = [str(x) for x in ch_labels[: len(chapter_ru)]]
            while len(ch_labels) < len(chapter_ru):
                ch_labels.append(chapter_ru[len(ch_labels)])
            st_labels = [str(x) for x in st_labels[: len(stream_ru)]]
            while len(st_labels) < len(stream_ru):
                st_labels.append(stream_ru[len(st_labels)])
            tc_h = str(item.get("timecodes_header") or "Timestamps:").strip() or "Timestamps:"
            st_h = str(item.get("on_stream_header") or "On stream:").strip() or "On stream:"
            d = _rebuild_description(
                p,
                chapters,
                stream,
                tc_head=tc_h if tc_h.endswith(":") else tc_h + ":",
                stream_head=st_h if st_h.endswith(":") else st_h + ":",
                chapter_labels=ch_labels,
                stream_labels=st_labels,
            )
            if not t or not d:
                missing.append(code)
                continue
            out[code] = {"title": t, "description": d}
        return missing

    def _ask(chunk: list[tuple[str, str]]) -> dict[str, Any]:
        codes = [c for c, _ in chunk]
        names = ", ".join(f"{code} ({name})" for code, name in chunk)
        prompt = f"""Ты локализатор YouTube. Исходный язык — русский.
Переведи поля на языки: {names}.

Верни ТОЛЬКО JSON:
{{
  "localizations": {{
    "en": {{
      "title": "...",
      "prose": "...",
      "chapter_titles": ["...", "..."],
      "stream_labels": ["...", "..."],
      "timecodes_header": "Timestamps:",
      "on_stream_header": "On stream:"
    }}
  }}
}}

Правила:
- Ключи языков строго: {json.dumps(codes)}
- title ≤ {_TITLE_MAX} символов, смысл тот же
- chapter_titles: тот же порядок и длина массива, что в исходнике ({len(chapter_ru)})
- stream_labels: тот же порядок и длина ({len(stream_ru)})
- Не переводи URL и не добавляй их
- Без рекламы и дисклеймеров

Исходник JSON:
{json.dumps(payload, ensure_ascii=False)}
"""
        return _gemini_json(prompt)

    if on_progress:
        on_progress(
            f"перевод Gemini: {len(pending)} языков одним запросом "
            f"({', '.join(c for c, _ in pending[:6])}…)"
        )
    leftover = list(pending)
    try:
        missing_codes = _ingest(leftover, _ask(leftover))
        leftover = [(c, n) for c, n in leftover if c in set(missing_codes)]
        _save()
        if leftover and on_progress:
            on_progress(
                f"добираю {len(leftover)} локалей: {', '.join(c for c, _ in leftover)}"
            )
    except Exception as exc:
        if on_progress:
            on_progress(f"один запрос не прошёл ({exc}) — два параллельных")
        leftover = list(pending)

    if leftover:
        mid = max(1, (len(leftover) + 1) // 2)
        halves = [leftover[:mid], leftover[mid:]]
        halves = [h for h in halves if h]
        errors: list[str] = []
        with ThreadPoolExecutor(max_workers=len(halves)) as pool:
            futs = [pool.submit(_ask, half) for half in halves]
            for half, fut in zip(halves, futs):
                try:
                    _ingest(half, fut.result())
                except Exception as exc:
                    errors.append(f"{', '.join(c for c, _ in half)}: {exc}")
        _save()
        still = [(c, n) for c, n in leftover if c not in out]
        if still:
            detail = "; ".join(errors) or "нет JSON по языкам"
            raise RuntimeError(
                f"Gemini не перевёл: {', '.join(c for c, _ in still)} ({detail})"
            )

    if on_progress:
        on_progress(f"ok: {len(out)} локалей")
    return out


def upload_thumbnail(
    video_id: str,
    cover: Path,
    *,
    force_login: bool = False,
    on_progress: ProgressCb = None,
) -> None:
    from googleapiclient.http import MediaFileUpload

    if not cover.is_file():
        raise RuntimeError(f"Нет обложки: {cover}")
    if on_progress:
        on_progress(f"обложка: {cover.name}")
    yt = youtube_service(force_login=force_login)
    media = MediaFileUpload(str(cover), mimetype="image/jpeg", resumable=True)
    try:
        yt.thumbnails().set(videoId=video_id, media_body=media).execute()
    except HttpError as exc:
        raise RuntimeError(f"YouTube thumbnails.set: {exc}") from exc


def localize_video_from_title_file(
    video_id: str,
    title_file: Path,
    *,
    dry_run: bool = False,
    force_login: bool = False,
    fresh: bool = False,
    cover: Path | None = None,
    upload_cover: bool = True,
    tags: list[str] | None = None,
    out_json: Path | None = None,
    on_progress: ProgressCb = None,
) -> dict[str, dict[str, str]]:
    from highlight.config import (
        resolve_upload_category,
        resolve_upload_tags,
        stream_dir_from_title,
        youtube_tags_info,
    )

    title, prose, chapters, stream = split_title_file(title_file)
    _, description = parse_title_file(title_file)
    dump_path = out_json or title_file.with_name("localizations.json")
    if on_progress:
        on_progress(f"title: {title[:60]}…")
        on_progress(
            f"проза {len(prose)} симв., глав {len(chapters)}, ссылок стрима {len(stream)}"
        )
    locs = translate_packaging(
        title,
        description,
        prose=prose,
        chapters=chapters,
        stream=stream,
        resume_path=dump_path,
        fresh=fresh,
        on_progress=on_progress,
    )
    dump_path.write_text(
        json.dumps(locs, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if on_progress:
        on_progress(f"сохранил черновик: {dump_path}")
    if dry_run:
        return locs
    work = stream_dir_from_title(title_file)
    if tags is not None:
        tag_list = list(tags)
    else:
        tag_list = resolve_upload_tags(title_file, work=work)
        info = youtube_tags_info(work)
        if on_progress:
            on_progress(f"теги: {info['hint']}")
    category_id = resolve_upload_category(title_file, work=work)
    push_localizations(
        video_id,
        locs,
        title=title,
        description=description,
        tags=tag_list,
        category_id=category_id,
        force_login=force_login,
        on_progress=on_progress,
    )
    if not upload_cover:
        if on_progress:
            on_progress("обложку пропустил (--no-cover)")
        return locs
    cover_path = cover
    if cover_path is None:
        guess = title_file.with_name("cover.jpg")
        if guess.is_file():
            cover_path = guess
    if cover_path is not None and cover_path.is_file():
        upload_thumbnail(
            video_id,
            cover_path,
            force_login=False,
            on_progress=on_progress,
        )
    elif on_progress:
        on_progress("обложку не заливал (нет cover.jpg)")
    return locs


def push_localizations(
    video_id: str,
    localizations: dict[str, dict[str, str]],
    *,
    title: str | None = None,
    description: str | None = None,
    tags: list[str] | None = None,
    category_id: str | None = None,
    default_language: str = DEFAULT_YT_LANGUAGE,
    force_login: bool = False,
    on_progress: ProgressCb = None,
) -> dict[str, Any]:
    """Write RU snippet (+ tags) and localizations via videos.update."""
    from highlight.config import fit_youtube_tags

    if on_progress:
        on_progress("OAuth YouTube…")
    yt = youtube_service(force_login=force_login)
    if on_progress:
        on_progress(f"читаю видео {video_id}…")
    try:
        resp = (
            yt.videos()
            .list(part="snippet,localizations", id=video_id)
            .execute()
        )
    except HttpError as exc:
        raise RuntimeError(f"YouTube API list: {exc}") from exc
    items = resp.get("items") or []
    if not items:
        raise RuntimeError(
            f"Видео {video_id} не найдено или нет доступа у этого Google-аккаунта."
        )
    video = items[0]
    snippet = video.setdefault("snippet", {})
    lang = (default_language or DEFAULT_YT_LANGUAGE).strip() or DEFAULT_YT_LANGUAGE
    snippet["defaultLanguage"] = lang
    snippet["defaultAudioLanguage"] = lang
    if title:
        snippet["title"] = title[:100]
        if on_progress:
            on_progress(f"RU title: {title[:60]}…")
    if description:
        snippet["description"] = description
        if on_progress:
            on_progress(f"RU description: {len(description)} симв.")
    if tags is not None:
        fitted = fit_youtube_tags(tags)
        snippet["tags"] = fitted
        if on_progress:
            on_progress(f"теги: {len(fitted)} шт.")
    if category_id and str(category_id).strip().isdigit():
        snippet["categoryId"] = str(category_id).strip()
    if not snippet.get("title"):
        raise RuntimeError("У видео пустой snippet.title")
    if "categoryId" not in snippet:
        snippet["categoryId"] = "22"
    existing = video.get("localizations") or {}
    if not isinstance(existing, dict):
        existing = {}
    merged = {**existing, **localizations}
    video["localizations"] = merged
    if on_progress:
        on_progress(f"заливаю snippet + {len(localizations)} языков…")
    try:
        updated = (
            yt.videos()
            .update(part="snippet,localizations", body=video)
            .execute()
        )
    except HttpError as exc:
        raise RuntimeError(f"YouTube API update: {exc}") from exc
    return updated
