from __future__ import annotations

import json
import shutil
import time
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from highlight.chapters import format_title_file
from highlight.config import (
    BOOKEND_KINDS,
    DOWNLOAD_PAD,
    SHORT_CTA_DEFAULT,
    SHORT_H,
    SHORT_HASHTAGS,
    SHORT_INTERNAL_SILENCE_SEC,
    SHORT_MAX_SEC,
    SHORT_MIN_STORY_SEC,
    SHORT_RAW_PAD_SEC,
    SHORT_SKIP_STUB_SEC,
    SHORT_END_PAD_SEC,
    SHORT_END_AUDIO_FADE_SEC,
    SHORT_END_VIDEO_FADE_SEC,
    SHORT_TOP_MAX_RATIO,
    SHORT_TOP_MIN_RATIO,
    SHORT_TOP_RATIO,
    SHORT_W,
    SKIP_AFADE_SEC,
    apply_short_highlight_link,
    ffmpeg_encoder_notice,
    ffmpeg_vencode,
    format_ts_short,
    gemini_map_concurrency,
    load_highlight_youtube_id,
    save_highlight_youtube_id,
    write_json,
)
from highlight.cover import extract_frame, render_cover, render_short_cta_png
from highlight.clip_verify import ScriptVerifyDropped, verify_short_story
from highlight.editor import cut_normalized, prepare_clips
from highlight.models import Candidate, HighlightClip, HighlightMeta, Mode, ShortPlan, Utterance
from highlight.selector import (
    fit_short_cta,
    map_candidates,
    pick_short_candidates,
    pick_short_moments,
)
from highlight.snap import clip_from_candidate
from highlight.speech_trim import (
    clamp_fades_to_speech,
    fragments_for_work,
    refine_short_plans,
    snap_story_end_to_words,
    snap_story_start_to_topic,
    split_clips_on_local_speech,
    trim_story_to_topic,
)
from highlight.splash import (
    box_center_in,
    box_iou,
    confident_webcam_box,
    expand_webcam_slot,
)
from highlight.webcam_pick import load_manual_webcam_box
from highlight.youtube import (
    download_section,
    is_valid_video,
    pick_source_cache,
    probe_height,
    source_meets_height,
)

ProgressCb = Callable[[str], None] | None
SHORT_CANDIDATES_FILE = "short_candidates.json"
SHORT_DRAFT_DIR = "shorts_draft"


def _clip_span(clip: HighlightClip | None) -> str:
    if clip is None:
        return ""
    return f"{format_ts_short(clip.start)}–{format_ts_short(clip.end)}"


def resolve_highlight_dir(target: str, output: Path = Path("output")) -> Path:
    raw = Path(target)
    if raw.is_dir() and (raw / "highlight.json").is_file():
        return raw.resolve()
    if (output / target / "highlight" / "highlight.json").is_file():
        return (output / target / "highlight").resolve()
    if raw.is_dir():
        return raw.resolve()
    guess = output / target / "highlight"
    return guess.resolve()


def highlight_dir_from_title(title_path: Path) -> tuple[Path | None, bool]:
    """Return (highlight_dir, is_short_title) for a title.txt path."""
    src = title_path.resolve()
    parent = src.parent
    if parent.name == "short":
        return parent.parent, True
    if parent.parent.name == "shorts" and parent.name.isdigit():
        return parent.parent.parent, True
    if (parent / "highlight.json").is_file() or src.name == "title.txt":
        return parent, False
    return None, False


def _parse_youtube_id(raw: str) -> str:
    vid = (raw or "").strip()
    if not vid:
        return ""
    if "youtube.com" in vid or "youtu.be" in vid or vid.startswith("http"):
        from highlight.youtube import video_id_from_url

        return video_id_from_url(vid) or ""
    return vid


def resolve_highlight_yt_id(highlight_dir: Path, explicit: str | None = None) -> str:
    vid = _parse_youtube_id(explicit or "")
    if vid:
        save_highlight_youtube_id(highlight_dir, vid)
        return vid
    return load_highlight_youtube_id(highlight_dir)


def short_dir_for_rank(highlight_dir: Path, rank: int) -> Path:
    if int(rank) <= 1:
        return highlight_dir / "short"
    return highlight_dir / "shorts" / str(int(rank))


def short_draft_dir_for_rank(highlight_dir: Path, rank: int) -> Path:
    return highlight_dir / SHORT_DRAFT_DIR / str(max(1, int(rank)))


def short_dir_rel(rank: int) -> str:
    if int(rank) <= 1:
        return "short"
    return f"shorts/{int(rank)}"


def load_shorts_index(highlight_dir: Path) -> list[dict[str, Any]]:
    path = highlight_dir / "shorts.json"
    if not path.is_file():
        hero = highlight_dir / "short"
        if (hero / "short.json").is_file() or (hero / "short.mp4").is_file():
            return [{"rank": 1, "include_hooks": True, "dir": "short", "title": ""}]
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    rows = raw.get("shorts") if isinstance(raw, dict) else None
    if not isinstance(rows, list):
        return []
    out: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        rank = max(1, int(row.get("rank") or 1))
        rel = str(row.get("dir") or short_dir_rel(rank)).replace("\\", "/")
        out.append(
            {
                "rank": rank,
                "include_hooks": bool(row.get("include_hooks", rank == 1)),
                "dir": rel,
                "title": str(row.get("title") or ""),
            }
        )
    return out


def write_shorts_index(
    highlight_dir: Path, plans: list[ShortPlan], *, merge: bool = False
) -> Path:
    rows = [
        {
            "rank": p.rank,
            "include_hooks": p.include_hooks,
            "dir": short_dir_rel(p.rank),
            "title": p.title,
        }
        for p in plans
    ]
    if merge:
        # Manual picks rebuild only some ranks; keep rows for the other finals.
        by_rank = {int(r["rank"]): r for r in load_shorts_index(highlight_dir)}
        for row in rows:
            by_rank[int(row["rank"])] = row
        rows = [by_rank[k] for k in sorted(by_rank)]
    path = highlight_dir / "shorts.json"
    write_json(path, {"shorts": rows})
    return path


def load_short_plan_file(path: Path) -> ShortPlan | None:
    if not path.is_file():
        return None
    try:
        return ShortPlan.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        return None


def _story_blueprint_key(plan: ShortPlan) -> tuple[tuple[float, float], ...]:
    return tuple(
        (round(piece.start, 3), round(piece.end, 3))
        for piece in _story_render_pieces(plan)
    )


def _same_story_blueprint(short_dir: Path, plan: ShortPlan) -> bool:
    existing = load_short_plan_file(short_dir / "short.json")
    if existing is None:
        return False
    return _story_blueprint_key(existing) == _story_blueprint_key(plan)


def plan_from_locked_draft(highlight_dir: Path, candidate: ShortPlan) -> ShortPlan:
    """Reuse the 240p draft cut; overlay the user's text edits and 1080p crop."""
    dest = short_draft_dir_for_rank(highlight_dir, candidate.rank)
    plan = load_short_plan_file(dest / "short.json")
    if plan is None or plan.story is None:
        raise RuntimeError(
            f"Нет чертежа черновика #{candidate.rank} — сначала соберите черновики."
        )
    # Сборка черновика может расширять края за пределы окна кандидата
    # (topic-core, паддинги), поэтому «тот же момент» = большое пересечение,
    # а не точное совпадение или вложенность таймкодов.
    if candidate.story is not None and plan.story is not None:
        inter = min(plan.story.end, candidate.story.end) - max(
            plan.story.start, candidate.story.start
        )
        shorter = min(plan.story.duration, candidate.story.duration)
        if shorter <= 0 or inter < 0.4 * shorter:
            raise RuntimeError(
                f"Черновик #{candidate.rank} от другого момента. Соберите черновики заново."
            )
    # Текст могли править вручную после сборки черновика — берём свежий.
    plan.title = candidate.title or plan.title
    plan.cta = candidate.cta or plan.cta
    if candidate.game_crop_norm:
        plan.game_crop_norm = list(candidate.game_crop_norm)
    plan.include_hooks = candidate.include_hooks
    plan.rank = candidate.rank
    return plan


def load_short_candidates(highlight_dir: Path) -> list[ShortPlan]:
    path = highlight_dir / SHORT_CANDIDATES_FILE
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    rows = raw.get("candidates") if isinstance(raw, dict) else None
    if not isinstance(rows, list):
        return []
    plans: list[ShortPlan] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            plans.append(ShortPlan.from_dict(row))
        except Exception:
            continue
    return sorted(plans, key=lambda p: p.rank)


def save_short_candidate_crop(
    highlight_dir: Path, rank: int, norm: list[float]
) -> ShortPlan:
    plans = load_short_candidates(highlight_dir)
    plan = next((p for p in plans if p.rank == int(rank)), None)
    if plan is None:
        raise RuntimeError(f"Нет кандидата шортса #{rank}.")
    if len(norm) != 4:
        raise RuntimeError("Нужны координаты [left, top, right, bottom].")
    left, top, right, bottom = [max(0.0, min(1.0, float(x))) for x in norm]
    if right - left < 0.05 or bottom - top < 0.05:
        raise RuntimeError("Нижняя область слишком маленькая.")
    plan.game_crop_norm = [left, top, right, bottom]
    write_json(
        highlight_dir / SHORT_CANDIDATES_FILE,
        {"candidates": [item.to_dict() for item in plans]},
    )
    return plan


def _sync_short_text(short_dir: Path, *, title: str, cta: str) -> None:
    """Rewrite title/cta in an already built draft/final, keeping description."""
    plan_path = short_dir / "short.json"
    if plan_path.is_file():
        plan = load_short_plan_file(plan_path)
        if plan is not None:
            plan.title = title
            plan.cta = cta
            write_json(plan_path, plan.to_dict())
            (short_dir / "title.txt").write_text(
                format_title_file(plan.title, [], plan.description or SHORT_HASHTAGS),
                encoding="utf-8",
            )
            return
    title_path = short_dir / "title.txt"
    if title_path.is_file():
        from highlight.yt_localize import parse_title_file

        _old_title, description = parse_title_file(title_path)
        title_path.write_text(
            format_title_file(title, [], description),
            encoding="utf-8",
        )


def save_short_candidate_text(
    highlight_dir: Path,
    rank: int,
    *,
    title: str | None = None,
    cta: str | None = None,
) -> ShortPlan:
    """Manual edit of the TOP-10 static text.

    Drafts are deliberately NOT synced: _short_output_ready compares the
    candidate's title/cta with the draft's short.json, so an edit makes the
    old draft stale and the next draft build re-renders it with the new text.
    The built final (if any) is synced so title.txt stays right for upload;
    plan_from_locked_draft overlays the fresh text onto the draft cut anyway.
    """
    plans = load_short_candidates(highlight_dir)
    plan = next((p for p in plans if p.rank == int(rank)), None)
    if plan is None:
        raise RuntimeError(f"Нет кандидата шортса #{rank}.")
    if title is not None:
        clean = " ".join(str(title).split())
        if not clean or len(clean) > 100:
            raise RuntimeError("Название: 1–100 символов.")
        plan.title = clean
    if cta is not None:
        clean = " ".join(str(cta).split())
        if not clean or len(clean) > 40:
            raise RuntimeError(
                "Строка-завязка: 1–40 символов, иначе не влезет на полоску."
            )
        plan.cta = clean
    write_json(
        highlight_dir / SHORT_CANDIDATES_FILE,
        {"candidates": [item.to_dict() for item in plans]},
    )
    _sync_short_text(
        short_dir_for_rank(highlight_dir, plan.rank), title=plan.title, cta=plan.cta
    )
    return plan


def ensure_short_candidate_frame(highlight_dir: Path, rank: int) -> Path:
    plans = load_short_candidates(highlight_dir)
    plan = next((p for p in plans if p.rank == int(rank)), None)
    if plan is None or plan.story is None:
        raise RuntimeError(f"Нет кандидата шортса #{rank}.")
    frames = highlight_dir / "short_candidate_frames"
    frames.mkdir(parents=True, exist_ok=True)
    frame = frames / f"{int(rank):02d}.jpg"
    if frame.is_file() and frame.stat().st_size > 2000:
        return frame
    work = highlight_dir.parent
    source = work / "source.mp4"
    if is_valid_video(source):
        extract_frame(source, frame, plan.story.start + min(2.0, plan.story.duration / 3))
        return frame
    sample = frames / f"{int(rank):02d}.mp4"
    from highlight.youtube import download_section

    download_section(
        plan.stream_url
        or f"https://www.youtube.com/watch?v={plan.video_id or work.name}",
        sample,
        plan.story.start,
        min(plan.story.end, plan.story.start + 8.0),
        height=360,
        source_cache=None,
    )
    extract_frame(sample, frame, min(2.0, max(0.3, plan.story.duration / 3)))
    return frame


def generate_short_candidates(
    highlight_dir: Path,
    *,
    highlight: HighlightMeta,
    utterances: list[Utterance],
    uploader: str = "",
    fresh: bool = False,
    min_start: float = 0.0,
    on_progress: ProgressCb = None,
) -> list[ShortPlan]:
    existing = [] if fresh else load_short_candidates(highlight_dir)
    if existing:
        if on_progress:
            on_progress(f"TOP-{len(existing)} моментов из {SHORT_CANDIDATES_FILE}")
        return existing
    if on_progress:
        on_progress("Gemini выбирает TOP-10 моментов для шортсов…")
    plans = pick_short_candidates(
        highlight,
        utterances,
        uploader=uploader,
        count=10,
        min_start=min_start,
    )
    work = highlight_dir.parent
    fragments = fragments_for_work(work, utterances)
    if fragments:
        plans = refine_short_plans(plans, fragments, on_progress=on_progress)
    write_json(
        highlight_dir / SHORT_CANDIDATES_FILE,
        {"candidates": [plan.to_dict() for plan in plans]},
    )
    if on_progress:
        on_progress(f"кандидатов для ручного выбора: {len(plans)}")
    return plans


def generate_stream_short_candidates(
    output_root: Path,
    *,
    stream_id: str = "",
    url: str = "",
    fresh: bool = False,
    on_progress: ProgressCb = None,
) -> tuple[str, list[ShortPlan]]:
    """Analyze/reuse the whole stream and rank shorts without building a highlight."""
    from highlight.config import (
        ASR_DEVICE_DEFAULT,
        DEFAULT_ASR,
        WHISPER_MODEL_DEFAULT,
    )
    from highlight.pipeline import _load_utterances as load_pipeline_utterances
    from highlight.topics import (
        filter_candidates,
        find_avoid_topics_file,
        find_skip_topics_file,
        load_avoid_topics,
        load_skip_topics,
    )
    from highlight.transcript import tag_speech_kinds
    from highlight.youtube import complete_stream_meta, extract_meta, video_id_from_url

    sid = (stream_id or video_id_from_url(url or "") or "").strip()
    work = output_root.resolve() / sid if sid else None
    meta_raw: dict[str, Any] = {}
    if work is not None and (work / "meta.json").is_file():
        try:
            meta_raw = json.loads((work / "meta.json").read_text(encoding="utf-8"))
        except Exception:
            meta_raw = {}

    info: dict[str, Any] = {}
    if not meta_raw:
        if not url:
            raise RuntimeError("Нужна ссылка на YouTube для нового стрима.")
        if on_progress:
            on_progress("метаданные YouTube…")
        video, info = extract_meta(url)
        sid = video.id
        work = output_root.resolve() / sid
        work.mkdir(parents=True, exist_ok=True)
        complete_stream_meta(video, info)
        meta_raw = asdict(video)
        write_json(work / "meta.json", meta_raw)
    assert work is not None
    url = url or str(meta_raw.get("webpage_url") or meta_raw.get("url") or "")
    if not url:
        url = f"https://www.youtube.com/watch?v={sid}"
    if "game" not in meta_raw:
        from highlight.models import VideoMeta

        video = VideoMeta(
            id=sid or str(meta_raw.get("id") or ""),
            title=str(meta_raw.get("title") or sid),
            duration=float(meta_raw.get("duration") or 0),
            url=url,
            uploader=str(meta_raw.get("uploader") or ""),
            webpage_url=str(meta_raw.get("webpage_url") or url),
            category_id=str(meta_raw.get("category_id") or "20"),
            category_name=str(meta_raw.get("category_name") or "Gaming"),
        )
        complete_stream_meta(video, None, cached=meta_raw)
        meta_raw["category_id"] = video.category_id
        meta_raw["category_name"] = video.category_name
        meta_raw["game"] = video.game
        meta_raw["game_en"] = video.game_en
        write_json(work / "meta.json", meta_raw)

    try:
        utterances = _load_utterances(work)
    except RuntimeError:
        if not info:
            video, info = extract_meta(url)
        else:
            from highlight.models import VideoMeta

            video = VideoMeta(
                id=sid,
                title=str(meta_raw.get("title") or sid),
                duration=float(meta_raw.get("duration") or 0),
                url=url,
                uploader=str(meta_raw.get("uploader") or ""),
                webpage_url=str(meta_raw.get("webpage_url") or url),
            )
        if on_progress:
            on_progress("ASR стрима (готовые чанки будут переиспользованы)…")
        utterances = load_pipeline_utterances(
            url,
            video,
            info,
            work,
            from_cache=True,
            asr=DEFAULT_ASR,
            whisper_model=WHISPER_MODEL_DEFAULT,
            device=ASR_DEVICE_DEFAULT,
        )
    utterances = tag_speech_kinds(utterances)
    write_json(work / "utterances.json", [asdict(u) for u in utterances])

    skip_topics = load_skip_topics(find_skip_topics_file(work, None))
    avoid_topics = load_avoid_topics(find_avoid_topics_file(work, None))
    candidates_path = work / "candidates.json"
    candidates: list[Candidate] = []
    if candidates_path.is_file():
        try:
            rows = json.loads(candidates_path.read_text(encoding="utf-8"))
            candidates = [
                Candidate(**{k: v for k, v in row.items() if k in Candidate.__dataclass_fields__})
                for row in rows
                if isinstance(row, dict)
            ]
        except Exception:
            candidates = []
    if not candidates:
        if on_progress:
            on_progress(
                f"Gemini анализирует весь стрим по окнам "
                f"(параллельно до {gemini_map_concurrency()})…"
            )
        candidates = map_candidates(
            utterances,
            on_progress=(
                (lambda current, total: on_progress(f"готово {current}/{total}"))
                if on_progress
                else None
            ),
            skip_topics=skip_topics,
            avoid_topics=avoid_topics,
        )
        write_json(candidates_path, [asdict(c) for c in candidates])
    candidates, _ = filter_candidates(
        candidates, utterances, skip_topics, avoid_topics
    )
    clips = [clip_from_candidate(c) for c in candidates]
    if not clips:
        raise RuntimeError("Во всём стриме не найдено моментов для шортсов.")
    synthetic = HighlightMeta(
        mode="mix",
        title=str(meta_raw.get("title") or sid),
        title_alt=[],
        cover_lines=[],
        description="",
        tags=[],
        thumbnail_start=0.0,
        clips=clips,
        video_id=sid,
        source_title=str(meta_raw.get("title") or sid),
    )
    highlight_dir = work / "highlight"
    highlight_dir.mkdir(parents=True, exist_ok=True)
    plans = generate_short_candidates(
        highlight_dir,
        highlight=synthetic,
        utterances=utterances,
        uploader=str(meta_raw.get("uploader") or ""),
        fresh=fresh,
        min_start=0.0,
        on_progress=on_progress,
    )
    first_story = plans[0].story if plans else None
    webcam_sample = work / "media_shortlist_360p" / "cut" / "clip_000.mp4"
    if first_story is not None and not is_valid_video(webcam_sample):
        try:
            from highlight.youtube import download_section

            if on_progress:
                on_progress("скачиваю короткий кадр-образец для ручной вебки…")
            download_section(
                url,
                webcam_sample,
                first_story.start,
                min(first_story.end, first_story.start + 12.0),
                height=360,
                source_cache=None,
            )
        except Exception as exc:
            if on_progress:
                on_progress(f"образец вебки не скачался: {exc}")
    return sid, plans


def iter_short_dirs(highlight_dir: Path) -> list[Path]:
    highlight_dir = highlight_dir.resolve()
    dirs: list[Path] = []
    seen: set[Path] = set()
    for row in load_shorts_index(highlight_dir):
        path = (highlight_dir / str(row["dir"])).resolve()
        if path in seen:
            continue
        seen.add(path)
        dirs.append(path)
    hero = (highlight_dir / "short").resolve()
    if hero.is_dir() and hero not in seen:
        dirs.insert(0, hero)
    return dirs


def sync_short_highlight_link(highlight_dir: Path, yt_id: str) -> Path | None:
    """Rewrite every short title.txt + short.json with the uploaded highlight URL."""
    highlight_dir = highlight_dir.resolve()
    vid = _parse_youtube_id(yt_id)
    if not vid:
        return None
    save_highlight_youtube_id(highlight_dir, vid)
    last: Path | None = None
    for short_dir in iter_short_dirs(highlight_dir):
        hit = _sync_one_short_link(short_dir, vid)
        if hit is not None:
            last = hit
    return last


def _sync_one_short_link(short_dir: Path, vid: str) -> Path | None:
    plan_path = short_dir / "short.json"
    title_path = short_dir / "title.txt"
    if not plan_path.is_file() and not title_path.is_file():
        return None
    if plan_path.is_file():
        plan = ShortPlan.from_dict(json.loads(plan_path.read_text(encoding="utf-8")))
        plan.description = apply_short_highlight_link(plan.description or "", vid)
        write_json(plan_path, plan.to_dict())
        title_path.write_text(
            format_title_file(plan.title, [], plan.description or SHORT_HASHTAGS),
            encoding="utf-8",
        )
        return title_path
    from highlight.yt_localize import parse_title_file

    title, description = parse_title_file(title_path)
    title_path.write_text(
        format_title_file(
            title, [], apply_short_highlight_link(description, vid)
        ),
        encoding="utf-8",
    )
    return title_path


def build_short(
    highlight_dir: Path,
    *,
    work: Path | None = None,
    url: str | None = None,
    quality: int = 1080,
    fresh: bool = False,
    keep_plan: bool = False,
    skip_download: bool = False,
    no_cover: bool = False,
    highlight: HighlightMeta | None = None,
    utterances: list[Utterance] | None = None,
    clip_paths: list[Path] | None = None,
    uploader: str = "",
    highlight_yt_id: str | None = None,
    selected_ranks: list[int] | None = None,
    on_progress: ProgressCb = None,
) -> Path:
    """Build all shorts; return the rank-1 output path (or title.txt if skip_download)."""
    paths = build_shorts(
        highlight_dir,
        work=work,
        url=url,
        quality=quality,
        fresh=fresh,
        keep_plan=keep_plan,
        skip_download=skip_download,
        no_cover=no_cover,
        highlight=highlight,
        utterances=utterances,
        clip_paths=clip_paths,
        uploader=uploader,
        highlight_yt_id=highlight_yt_id,
        selected_ranks=selected_ranks,
        on_progress=on_progress,
    )
    if not paths:
        raise RuntimeError("Шортсы не собрались.")
    return paths[0]


def build_shorts(
    highlight_dir: Path,
    *,
    work: Path | None = None,
    url: str | None = None,
    quality: int = 1080,
    fresh: bool = False,
    keep_plan: bool = False,
    skip_download: bool = False,
    no_cover: bool = False,
    highlight: HighlightMeta | None = None,
    utterances: list[Utterance] | None = None,
    clip_paths: list[Path] | None = None,
    uploader: str = "",
    highlight_yt_id: str | None = None,
    selected_ranks: list[int] | None = None,
    on_progress: ProgressCb = None,
) -> list[Path]:
    """Create or rebuild 1–4 vertical shorts next to the highlight."""
    highlight_dir = highlight_dir.resolve()
    work = (work or highlight_dir.parent).resolve()
    if highlight is not None:
        meta = highlight
    elif (highlight_dir / "highlight.json").is_file():
        meta = _load_highlight_meta(highlight_dir)
    elif selected_ranks is not None:
        available = load_short_candidates(highlight_dir)
        selected_clips = [p.story for p in available if p.story is not None]
        raw_meta: dict[str, Any] = {}
        try:
            raw_meta = json.loads((work / "meta.json").read_text(encoding="utf-8"))
        except Exception:
            pass
        meta = HighlightMeta(
            mode="mix",
            title=str(raw_meta.get("title") or work.name),
            title_alt=[],
            cover_lines=[],
            description="",
            tags=[],
            thumbnail_start=0.0,
            clips=selected_clips,
            video_id=work.name,
            source_title=str(raw_meta.get("title") or work.name),
        )
    else:
        meta = _load_highlight_meta(highlight_dir)
    if not meta.clips:
        raise RuntimeError(f"Пустой highlight.json в {highlight_dir}")
    video_id = meta.video_id or work.name
    meta.video_id = video_id
    stream_url = url or f"https://www.youtube.com/watch?v={video_id}"
    if keep_plan:
        fresh = False
    keep_cuts = selected_ranks is not None
    if selected_ranks is not None:
        wanted = {max(1, int(rank)) for rank in selected_ranks}
        candidates = [p for p in load_short_candidates(highlight_dir) if p.rank in wanted]
        plans = []
        for candidate in candidates:
            plan = plan_from_locked_draft(highlight_dir, candidate)
            plan.rank = int(candidate.rank)
            plan.video_id = video_id
            plan.stream_url = stream_url
            plans.append(plan)
            if on_progress:
                span = _clip_span(plan.story)
                extra = f" {span}" if span else ""
                on_progress(
                    f"1080p #{plan.rank}: нарезка как черновик{extra}"
                )
        if not plans:
            raise RuntimeError("Отметьте хотя бы один момент из TOP-10.")
        if load_manual_webcam_box(highlight_dir, (1000, 1000)) is None:
            raise RuntimeError(
                "Сначала загрузите кадр, выделите вебку и нажмите «Сохранить область»."
            )
        quality = 1080
        if on_progress:
            on_progress(
                f"выбрано вручную: {len(plans)}, 1080p без Gemini/Whisper — те же таймкоды"
            )
    else:
        plans = _load_or_pick_plans(
            highlight_dir,
            meta,
            work=work,
            utterances=utterances,
            uploader=uploader,
            video_id=video_id,
            stream_url=stream_url,
            fresh=fresh,
            on_progress=on_progress,
        )
    if not plans:
        raise RuntimeError("В хайлайте нет хуков и story — шортс собирать не из чего.")
    if not keep_cuts:
        plans = _trim_plans_with_cues(
            plans, work, utterances, on_progress=on_progress
        )
    write_shorts_index(highlight_dir, plans, merge=keep_cuts)
    yt_id = resolve_highlight_yt_id(highlight_dir, highlight_yt_id)
    if yt_id and on_progress:
        on_progress(f"ссылка на хайлайт: https://youtu.be/{yt_id}")
    if not keep_cuts:
        try:
            from highlight.asr_local import warmup_word_model

            wav = work / "cache" / "audio.wav"
            warmup_word_model(
                wav_path=wav if wav.is_file() else None, on_progress=on_progress
            )
        except Exception:
            pass
    keep_ranks = {p.rank for p in plans}
    extras = highlight_dir / "shorts"
    if extras.is_dir() and fresh and not keep_cuts:
        for child in extras.iterdir():
            if child.is_dir() and child.name.isdigit() and int(child.name) not in keep_ranks:
                shutil.rmtree(child, ignore_errors=True)
    outs: list[Path] = []
    for plan in plans:
        dest = short_dir_for_rank(highlight_dir, plan.rank)
        if on_progress:
            hooks_tag = "хуки+" if plan.include_hooks else "без хуков "
            on_progress(f"шортс {plan.rank}/{len(plans)} {hooks_tag}«{plan.title}»")
        try:
            outs.append(
                _build_one_short(
                    dest,
                    plan,
                    highlight_dir=highlight_dir,
                    highlight=meta,
                    work=work,
                    url=stream_url,
                    quality=quality,
                    skip_download=skip_download,
                    no_cover=no_cover,
                    clip_paths=clip_paths,
                    utterances=utterances,
                    yt_id=yt_id,
                    on_progress=on_progress,
                    keep_cuts=keep_cuts,
                )
            )
        except ScriptVerifyDropped as exc:
            if on_progress:
                on_progress(str(exc))
        except Exception as exc:
            if on_progress:
                on_progress(f"ОШИБКА #{plan.rank}: {exc}")
    return outs


def _synthetic_highlight_meta(work: Path, clips: list[HighlightClip]) -> HighlightMeta:
    raw_meta: dict[str, Any] = {}
    try:
        raw_meta = json.loads((work / "meta.json").read_text(encoding="utf-8"))
    except Exception:
        pass
    title = str(raw_meta.get("title") or work.name)
    return HighlightMeta(
        mode="mix",
        title=title,
        title_alt=[],
        cover_lines=[],
        description="",
        tags=[],
        thumbnail_start=0.0,
        clips=list(clips),
        video_id=work.name,
        source_title=title,
    )


def build_short_drafts(
    highlight_dir: Path,
    *,
    work: Path | None = None,
    url: str | None = None,
    quality: int = 240,
    on_progress: ProgressCb = None,
    skip_done: bool = False,
) -> list[Path]:
    """Render every TOP-10 candidate at low quality with auto webcam + game crop."""
    highlight_dir = highlight_dir.resolve()
    work = (work or highlight_dir.parent).resolve()
    candidates = [p for p in load_short_candidates(highlight_dir) if p.story is not None]
    if not candidates:
        raise RuntimeError("Нет TOP-10 в short_candidates.json — сначала соберите список.")
    story_clips = [p.story for p in candidates if p.story is not None]
    if (highlight_dir / "highlight.json").is_file():
        try:
            meta = _load_highlight_meta(highlight_dir)
        except Exception:
            meta = _synthetic_highlight_meta(work, story_clips)
    else:
        meta = _synthetic_highlight_meta(work, story_clips)
    if not meta.clips:
        meta.clips = list(story_clips)
    video_id = meta.video_id or work.name
    meta.video_id = video_id
    stream_url = url or f"https://www.youtube.com/watch?v={video_id}"
    yt_id = resolve_highlight_yt_id(highlight_dir, None)
    if on_progress:
        redo = "" if skip_done else ", все заново"
        on_progress(
            f"черновики TOP-{len(candidates)}: {quality}p, авто вебка и низ, без субтитров{redo}"
        )
    wav = work / "cache" / "audio.wav"
    try:
        from highlight.asr_local import warmup_word_model

        warmup_word_model(
            wav_path=wav if wav.is_file() else None, on_progress=on_progress
        )
    except Exception:
        pass
    candidates = _trim_plans_with_cues(
        candidates, work, None, on_progress=on_progress
    )
    write_json(
        highlight_dir / SHORT_CANDIDATES_FILE,
        {"candidates": [plan.to_dict() for plan in candidates]},
    )
    outs: list[Path] = []
    for i, candidate in enumerate(candidates, 1):
        plan = deepcopy(candidate)
        plan.video_id = video_id
        plan.stream_url = stream_url
        plan.game_crop_norm = []
        dest = short_draft_dir_for_rank(highlight_dir, plan.rank)
        if skip_done and _short_output_ready(dest, plan):
            if on_progress:
                span = _clip_span(plan.story)
                extra = f" {span}" if span else ""
                on_progress(
                    f"черновик {i}/{len(candidates)} #{plan.rank}{extra} уже готов, пропускаю"
                )
            outs.append(dest / "short.mp4")
            continue
        if on_progress:
            span = _clip_span(plan.story)
            extra = f" {span}" if span else ""
            on_progress(
                f"черновик {i}/{len(candidates)} #{plan.rank}{extra} «{plan.title}»"
            )
        try:
            outs.append(
                _build_one_short(
                    dest,
                    plan,
                    highlight_dir=highlight_dir,
                    highlight=meta,
                    work=work,
                    url=stream_url,
                    quality=quality,
                    skip_download=False,
                    no_cover=True,
                    clip_paths=None,
                    utterances=None,
                    yt_id=yt_id,
                    on_progress=on_progress,
                    auto_layout=True,
                    no_captions=True,
                )
            )
        except ScriptVerifyDropped as exc:
            if on_progress:
                on_progress(str(exc))
        except Exception as exc:
            if on_progress:
                on_progress(f"ОШИБКА черновик #{plan.rank}: {exc}")
    return outs


def _load_or_pick_plans(
    highlight_dir: Path,
    meta: HighlightMeta,
    *,
    work: Path,
    utterances: list[Utterance] | None,
    uploader: str,
    video_id: str,
    stream_url: str,
    fresh: bool,
    on_progress: ProgressCb,
) -> list[ShortPlan]:
    if not fresh:
        loaded = _plans_from_disk(highlight_dir)
        if loaded:
            if on_progress:
                on_progress(f"план {len(loaded)} шортс(ов) из shorts.json / short.json")
            return loaded
    uts = utterances if utterances is not None else _load_utterances(work)
    if on_progress:
        on_progress("Gemini выбирает 1–4 супер-шортса…")
    plans = pick_short_moments(meta, uts, uploader=uploader)
    fragments = fragments_for_work(work, uts)
    if fragments:
        plans = refine_short_plans(plans, fragments, on_progress=on_progress)
    for plan in plans:
        plan.video_id = video_id
        plan.stream_url = stream_url
        plan.source_title = plan.source_title or meta.source_title
        if on_progress:
            story_s = f"{plan.story.duration:.1f}s" if plan.story else "нет"
            kind = "хуки+" if plan.include_hooks else "story"
            on_progress(f"  #{plan.rank} {kind} story {story_s} «{plan.title}»")
    return [p for p in plans if p.hooks or p.story is not None]


def _plans_from_disk(highlight_dir: Path) -> list[ShortPlan]:
    index = load_shorts_index(highlight_dir)
    plans: list[ShortPlan] = []
    for row in index:
        path = highlight_dir / str(row["dir"]) / "short.json"
        if not path.is_file():
            continue
        try:
            plan = ShortPlan.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            continue
        plan.rank = int(row.get("rank") or plan.rank or 1)
        plans.append(plan)
    if plans:
        return plans
    hero = highlight_dir / "short" / "short.json"
    if hero.is_file():
        try:
            plan = ShortPlan.from_dict(json.loads(hero.read_text(encoding="utf-8")))
            plan.rank = 1
            return [plan]
        except Exception:
            return []
    return []


def _build_one_short(
    short_dir: Path,
    plan: ShortPlan,
    *,
    highlight_dir: Path,
    highlight: HighlightMeta,
    work: Path,
    url: str,
    quality: int,
    skip_download: bool,
    no_cover: bool,
    clip_paths: list[Path] | None,
    utterances: list[Utterance] | None,
    yt_id: str,
    on_progress: ProgressCb,
    auto_layout: bool = False,
    no_captions: bool = False,
    keep_cuts: bool = False,
) -> Path:
    short_dir.mkdir(parents=True, exist_ok=True)
    plan_path = short_dir / "short.json"
    if not plan.hooks and plan.story is None:
        raise RuntimeError(f"Пустой план шортса #{plan.rank}")
    uts = utterances if utterances is not None else []
    if not keep_cuts:
        if not uts:
            try:
                uts = _load_utterances(work)
            except RuntimeError:
                uts = []
        fragments = fragments_for_work(work, uts)
        if fragments:
            plan = refine_short_plans([plan], fragments, on_progress=on_progress)[0]
    elif not no_captions and not uts:
        try:
            uts = _load_utterances(work)
        except RuntimeError:
            uts = []
    if plan.story is not None and not keep_cuts:
        wav = work / "cache" / "audio.wav"
        topic = _short_topic_text(plan)
        plan = replace(
            plan,
            story=trim_story_to_topic(
                plan.story,
                fragments,
                topic,
                max_sec=SHORT_MAX_SEC,
                min_sec=SHORT_MIN_STORY_SEC,
            ),
        )
        if wav.is_file() and plan.story is not None:
            try:
                from highlight.asr_local import transcribe_window_words

                onset = transcribe_window_words(
                    wav,
                    plan.story.start,
                    min(plan.story.end, plan.story.start + 18.0),
                )
            except Exception:
                onset = []
            if onset:
                plan = replace(
                    plan,
                    story=snap_story_start_to_topic(plan.story, onset, topic),
                )
        pieces = split_clips_on_local_speech(
            [plan.story],
            wav if wav.is_file() else None,
            fragments,
            on_progress=on_progress,
            max_silence_sec=SHORT_INTERNAL_SILENCE_SEC,
        )
        pieces = drop_skip_stubs(pieces)
        if pieces:
            outer = replace(
                pieces[0],
                start=pieces[0].start,
                end=pieces[-1].end,
                script=(plan.story.script if plan.story else pieces[0].script),
                hook=(plan.story.hook if plan.story else pieces[0].hook),
                reason=(plan.story.reason if plan.story else pieces[0].reason),
            )
            checked = verify_short_story(
                outer,
                wav if wav.is_file() else None,
                fragments,
                uts,
                on_progress=on_progress,
            )
            if checked is None:
                raise ScriptVerifyDropped(
                    f"Шортс #{plan.rank}: вырезка не про ту историю"
                )
            pieces[0] = replace(
                pieces[0],
                start=checked.start,
                edge_debug=checked.edge_debug,
            )
            pieces[-1] = replace(pieces[-1], end=checked.end)
            if len(pieces) == 1:
                pieces[0] = replace(
                    pieces[0],
                    start=checked.start,
                    end=checked.end,
                    edge_debug=checked.edge_debug,
                    script=checked.script,
                )
            if pieces[0].start >= pieces[-1].end - 0.4:
                pieces = [
                    replace(
                        pieces[0],
                        start=checked.start,
                        end=checked.end,
                        edge_debug=checked.edge_debug,
                        script=checked.script,
                    )
                ]
        if wav.is_file() and pieces:
            last = pieces[-1]
            try:
                from highlight.asr_local import transcribe_window_words

                tail = transcribe_window_words(
                    wav,
                    max(last.start, last.end - 8.0),
                    last.end + 1.2,
                )
            except Exception:
                tail = []
            if tail:
                pieces[-1] = snap_story_end_to_words(last, tail)
        clamp_fades_to_speech(pieces)
        pieces = ensure_short_end_pad(pieces)
        pieces = clamp_short_pieces_duration(pieces)
        plan = _apply_story_pieces(plan, pieces)
    elif keep_cuts and plan.story is not None and on_progress:
        on_progress(f"нарезка как в черновике {_clip_span(plan.story)}")
    reuse_clips = _same_story_blueprint(short_dir, plan)
    plan.cta = _resolve_hook_text(plan)
    plan.cta_place = "seam"
    plan.description = apply_short_highlight_link(plan.description or "", yt_id)
    write_json(plan_path, plan.to_dict())
    title_path = short_dir / "title.txt"
    title_path.write_text(
        format_title_file(plan.title, [], plan.description or SHORT_HASHTAGS),
        encoding="utf-8",
    )
    if skip_download:
        if on_progress:
            on_progress(f"--skip-download: {short_dir.name}/short.json и title.txt")
        return title_path
    land = _prepare_landscape_clips(
        short_dir,
        plan,
        highlight=highlight,
        work=work,
        url=url,
        quality=quality,
        clip_paths=clip_paths,
        on_progress=on_progress,
        reuse_clips=reuse_clips,
    )
    if not land:
        raise RuntimeError(f"Нет исходников для шортса #{plan.rank} (хуки/story).")
    uts_for_cap: list[Utterance] = []
    if not no_captions:
        uts_for_cap = uts
    out = _compose_vertical(
        land,
        short_dir,
        highlight_dir=highlight_dir,
        highlight=highlight,
        work=work,
        plan=plan,
        utterances=uts_for_cap,
        on_progress=on_progress,
        auto_layout=auto_layout,
        no_captions=no_captions,
    )
    if not no_cover:
        _render_short_cover(
            out,
            short_dir / "cover.jpg",
            plan,
            mode=highlight.mode,
            on_progress=on_progress,
        )
    if on_progress:
        span = _clip_span(plan.story)
        extra = f" {span}" if span else ""
        on_progress(f"готово: {out}{extra}")
    return out


def _short_topic_text(plan: ShortPlan) -> str:
    story = plan.story
    parts = [
        plan.title,
        plan.cta,
        plan.reason,
        plan.description,
        " ".join(plan.cover_lines or []),
        " ".join(plan.tags or []),
    ]
    if story is not None:
        parts.extend([story.hook, story.reason, story.script])
    return " ".join(p for p in parts if p)


def _load_highlight_meta(highlight_dir: Path) -> HighlightMeta:
    path = highlight_dir / "highlight.json"
    if not path.is_file():
        raise RuntimeError(f"Нет {path}. Сначала соберите хайлайт.")
    raw = json.loads(path.read_text(encoding="utf-8"))
    clips: list[HighlightClip] = []
    for row in raw.get("clips") or []:
        if not isinstance(row, dict):
            continue
        fields = {k: v for k, v in row.items() if k in HighlightClip.__dataclass_fields__}
        clips.append(HighlightClip(**fields))
    mode_raw = str(raw.get("mode") or "mix")
    mode: Mode = mode_raw if mode_raw in {"mix", "hype", "stories"} else "mix"  # type: ignore[assignment]
    return HighlightMeta(
        mode=mode,
        title=str(raw.get("title") or ""),
        title_alt=list(raw.get("title_alt") or []),
        cover_lines=list(raw.get("cover_lines") or []),
        description=str(raw.get("description") or ""),
        tags=list(raw.get("tags") or []),
        thumbnail_start=float(raw.get("thumbnail_start") or 0),
        clips=clips,
        video_id=str(raw.get("video_id") or ""),
        source_title=str(raw.get("source_title") or ""),
    )


def _trim_plans_with_cues(
    plans: list[ShortPlan],
    work: Path,
    utterances: list[Utterance] | None,
    *,
    on_progress: ProgressCb = None,
) -> list[ShortPlan]:
    """One Gemini batch for untrimmed stories; no-op if cues already applied."""
    uts = list(utterances or [])
    if not uts:
        try:
            uts = _load_utterances(work)
        except RuntimeError:
            uts = []
    fragments = fragments_for_work(work, uts)
    if not fragments:
        return plans
    return refine_short_plans(plans, fragments, on_progress=on_progress)


def _load_utterances(work: Path) -> list[Utterance]:
    for path in (
        work / "asr" / "utterances_local.json",
        work / "utterances.json",
    ):
        if not path.is_file():
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        out: list[Utterance] = []
        for row in raw:
            if not isinstance(row, dict):
                continue
            fields = {k: v for k, v in row.items() if k in Utterance.__dataclass_fields__}
            out.append(Utterance(**fields))
        if out:
            return out
    raise RuntimeError(
        f"Нет расшифровки в {work / 'asr'} — нужен utterances_local.json "
        "чтобы выбрать story для шортса."
    )


def _prepare_landscape_clips(
    short_dir: Path,
    plan: ShortPlan,
    *,
    highlight: HighlightMeta,
    work: Path,
    url: str,
    quality: int,
    clip_paths: list[Path] | None,
    on_progress: ProgressCb,
    reuse_clips: bool = True,
) -> list[Path]:
    clips_dir = short_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    media_cut = _media_cut_dir(work)
    hook_n = 0
    if plan.include_hooks:
        for i, clip in enumerate(highlight.clips):
            if clip.kind != "hook":
                continue
            dest = clips_dir / f"hook_{hook_n:03d}.mp4"
            hook_n += 1
            src = None
            if clip_paths and i < len(clip_paths) and is_valid_video(clip_paths[i]):
                src = clip_paths[i]
            elif media_cut is not None:
                cand = media_cut / f"clip_{i:03d}.mp4"
                if is_valid_video(cand):
                    src = cand
            if src is not None:
                if dest.resolve() != src.resolve():
                    if not is_valid_video(dest) or abs(_probe_duration(dest) - clip.duration) > 0.12:
                        shutil.copy2(src, dest)
                out.append(dest)
                continue
            if on_progress:
                on_progress(f"качаю хук {hook_n}…")
            _download_clip(url, clip, dest, work=work, quality=quality)
            out.append(dest)

    if plan.story is not None:
        pieces = _story_render_pieces(plan)
        raw_src: Path | None = None
        raw_t0 = 0.0
        for pi, piece in enumerate(pieces):
            dest = (
                clips_dir / "story.mp4"
                if len(pieces) == 1
                else clips_dir / f"story_{pi:03d}.mp4"
            )
            if not (reuse_clips and _story_clip_ok(dest, piece)):
                parent = _parent_story_clip(highlight, piece)
                parent_src = _parent_story_file(highlight, piece, clip_paths, media_cut)
                if _local_source_covers(parent_src, parent, piece) and _source_tall_enough(
                    parent_src, quality
                ):
                    ss = max(0.0, piece.start - parent.start)
                    if on_progress:
                        on_progress(
                            f"режу story {_clip_span(piece)} из клипа хайлайта @ {ss:.1f}s"
                        )
                    cut_normalized(
                        parent_src,
                        dest,
                        ss=ss,
                        duration=piece.duration,
                        height=quality,
                    )
                else:
                    if raw_src is None:
                        raw_src, raw_t0, _raw_t1 = _ensure_story_raw(
                            short_dir,
                            pieces,
                            url=url,
                            work=work,
                            quality=quality,
                            on_progress=on_progress,
                        )
                    ss = max(0.0, piece.start - raw_t0)
                    if on_progress:
                        on_progress(
                            f"режу story {_clip_span(piece)} из сырца @ {ss:.1f}s"
                        )
                    cut_normalized(
                        raw_src,
                        dest,
                        ss=ss,
                        duration=piece.duration,
                        height=quality,
                    )
            out.append(dest)
    return [p for p in out if is_valid_video(p)]


def drop_skip_stubs(
    pieces: list[HighlightClip],
    *,
    min_keep_sec: float = SHORT_MIN_STORY_SEC,
    max_stub_sec: float = SHORT_SKIP_STUB_SEC,
) -> list[HighlightClip]:
    """Drop a short off-topic lead-in/tail separated by silence from the real beat."""
    if len(pieces) < 2:
        return pieces
    kept = list(pieces)
    while len(kept) >= 2 and kept[0].duration <= max_stub_sec:
        rest = sum(p.duration for p in kept[1:])
        if rest < min_keep_sec:
            break
        if (kept[1].edge_debug or {}).get("join") != "skip":
            break
        kept = kept[1:]
    while len(kept) >= 2 and kept[-1].duration <= max_stub_sec:
        rest = sum(p.duration for p in kept[:-1])
        if rest < min_keep_sec:
            break
        if (kept[-1].edge_debug or {}).get("join") != "skip":
            break
        kept = kept[:-1]
    if not kept:
        return pieces
    first_debug = dict(kept[0].edge_debug or {})
    if first_debug.get("join") == "skip":
        first_debug.pop("join", None)
        kept[0] = replace(kept[0], edge_debug=first_debug)
    return kept


def ensure_short_end_pad(
    pieces: list[HighlightClip],
    *,
    pad: float = SHORT_END_PAD_SEC,
    audio_fade: float = SHORT_END_AUDIO_FADE_SEC,
    video_fade: float = SHORT_END_VIDEO_FADE_SEC,
) -> list[HighlightClip]:
    """Keep the last word intact, then 0.1s hold and 0.3s fade to silence."""
    if not pieces or pad <= 0:
        return pieces
    last = pieces[-1]
    debug = dict(last.edge_debug or {})
    try:
        speech_end = (
            float(debug["speech_end"]) if debug.get("speech_end") is not None else last.end
        )
    except (TypeError, ValueError):
        speech_end = last.end
    new_end = max(last.end, speech_end + pad + audio_fade)
    if new_end - last.start < 0.5:
        return pieces
    debug["speech_end"] = speech_end
    debug["fade_out"] = audio_fade
    debug["video_fade_out"] = video_fade
    out = list(pieces)
    out[-1] = replace(last, end=new_end, edge_debug=debug)
    return out


def clamp_short_pieces_duration(
    pieces: list[HighlightClip],
    *,
    max_sec: float = SHORT_MAX_SEC,
) -> list[HighlightClip]:
    """Keep the rendered short at YouTube's 59s cap even after pad/extend."""
    if not pieces or max_sec <= 0:
        return pieces
    total = sum(p.duration for p in pieces)
    if total <= max_sec + 0.05:
        return pieces
    overflow = total - max_sec
    out = list(pieces)
    while overflow > 0.05 and out:
        last = out[-1]
        keep = last.duration - overflow
        if keep >= 0.5:
            out[-1] = replace(last, end=last.start + keep)
            break
        overflow -= last.duration
        out.pop()
    return out or pieces[:1]


def _apply_story_pieces(plan: ShortPlan, pieces: list[HighlightClip]) -> ShortPlan:
    story = plan.story
    if story is None or not pieces:
        return plan
    first, last = pieces[0], pieces[-1]
    debug = dict(story.edge_debug or {})
    if len(pieces) > 1:
        debug["story_pieces"] = [
            {
                "start": round(p.start, 3),
                "end": round(p.end, 3),
                "join": (p.edge_debug or {}).get("join") or "",
                "fade_in": (p.edge_debug or {}).get("fade_in"),
                "fade_out": (p.edge_debug or {}).get("fade_out"),
                "video_fade_out": (p.edge_debug or {}).get("video_fade_out"),
                "speech_start": (p.edge_debug or {}).get("speech_start"),
                "speech_end": (p.edge_debug or {}).get("speech_end"),
            }
            for p in pieces
        ]
    else:
        debug.pop("story_pieces", None)
        piece_debug = first.edge_debug or {}
        for key in ("speech_start", "speech_end", "fade_in", "fade_out", "video_fade_out"):
            if key in piece_debug:
                debug[key] = piece_debug[key]
        debug.pop("join", None)
    debug["silence_split"] = True
    if (first.edge_debug or {}).get("script_verify"):
        debug["script_verify"] = first.edge_debug["script_verify"]
    story = replace(
        story,
        start=first.start,
        end=last.end,
        script=first.script or story.script,
        edge_debug=debug,
        edge_text=first.edge_text or story.edge_text,
    )
    return replace(plan, story=story)


def _short_output_ready(dest: Path, plan: ShortPlan | None = None) -> bool:
    mp4 = dest / "short.mp4"
    if (dest / "short.__cta.mp4").is_file() or (dest / "short.__build.mp4").is_file():
        return False
    if not is_valid_video(mp4):
        return False
    if plan is None:
        return True
    saved = dest / "short.json"
    if not saved.is_file():
        return False
    try:
        raw = json.loads(saved.read_text(encoding="utf-8"))
    except Exception:
        return False
    if str(raw.get("title") or "") != (plan.title or ""):
        return False
    # Сравниваем с тем, что сборка реально впечатает из текущих полей
    # кандидата (cta может нормализоваться через cover_lines/title).
    if str(raw.get("cta") or "") != _resolve_hook_text(plan):
        return False
    story = raw.get("story") if isinstance(raw.get("story"), dict) else {}
    debug = story.get("edge_debug") if isinstance(story, dict) else None
    if not (
        isinstance(debug, dict)
        and debug.get("silence_split")
        and debug.get("script_verify")
    ):
        return False
    # Черновик устарел, если кандидата перетримали после его сборки. Сборка
    # наследует topic_trim_span из кандидата и дальше его не меняет, даже
    # когда рендер расширяет края story (topic-core, паддинги).
    span = debug.get("topic_trim_span")
    if span and plan.story is not None:
        try:
            s0, e0 = float(span[0]), float(span[1])
        except (TypeError, ValueError, IndexError):
            return False
        if abs(s0 - plan.story.start) > 0.75 or abs(e0 - plan.story.end) > 0.75:
            return False
    return True


def _win_file_busy(exc: OSError) -> bool:
    win = getattr(exc, "winerror", None)
    return win in {5, 32} or getattr(exc, "errno", None) in {11, 13, 16}


def _replace_video(src: Path, dest: Path) -> None:
    """Replace dest with src even if the UI preview still has dest open (WinError 32)."""
    last: OSError | None = None
    for i in range(12):
        try:
            src.replace(dest)
            return
        except OSError as exc:
            last = exc
            if not _win_file_busy(exc):
                raise
            try:
                shutil.copyfile(src, dest)
                src.unlink(missing_ok=True)
                return
            except OSError as copy_exc:
                last = copy_exc
                if not _win_file_busy(copy_exc):
                    raise
            time.sleep(0.25 * (i + 1))
    if last is not None:
        raise last


def _story_render_pieces(plan: ShortPlan) -> list[HighlightClip]:
    if plan.story is None:
        return []
    rows = (plan.story.edge_debug or {}).get("story_pieces")
    if not isinstance(rows, list) or len(rows) < 2:
        return [plan.story]
    pieces: list[HighlightClip] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            start = float(row.get("start") or 0)
            end = float(row.get("end") or 0)
        except (TypeError, ValueError):
            continue
        if end - start < 0.4:
            continue
        debug = dict(plan.story.edge_debug or {})
        join = str(row.get("join") or "")
        if join:
            debug["join"] = join
        for key in ("fade_in", "fade_out", "speech_start", "speech_end", "video_fade_out"):
            if row.get(key) is not None:
                debug[key] = row[key]
        pieces.append(
            HighlightClip(
                start=start,
                end=end,
                kind=plan.story.kind,
                score=plan.story.score,
                hook=plan.story.hook,
                reason=plan.story.reason,
                script=plan.story.script,
                complete=plan.story.complete,
                protected=plan.story.protected,
                flavor=plan.story.flavor,
                edge_text=plan.story.edge_text,
                edge_debug=debug,
            )
        )
    if not pieces:
        return [plan.story]
    clamp_fades_to_speech(pieces)
    last = pieces[-1]
    debug = dict(last.edge_debug or {})
    if debug.get("video_fade_out") is not None:
        debug["fade_out"] = SHORT_END_AUDIO_FADE_SEC
        pieces[-1] = replace(last, edge_debug=debug)
    return pieces


def _story_clip_ok(path: Path, story: HighlightClip) -> bool:
    if not is_valid_video(path):
        return False
    try:
        return abs(_probe_duration(path) - story.duration) <= 0.04
    except Exception:
        return False


def _local_source_covers(
    src: Path | None, src_clip: HighlightClip | None, piece: HighlightClip
) -> bool:
    if src is None or src_clip is None or not is_valid_video(src):
        return False
    return (
        piece.start >= src_clip.start - 0.08 and piece.end <= src_clip.end + 0.08
    )


def _source_tall_enough(path: Path | None, quality: int) -> bool:
    if path is None:
        return False
    got = probe_height(path)
    if got <= 0:
        return int(quality) <= 360
    return got >= int(quality) - 8


def _story_content_span(pieces: list[HighlightClip]) -> tuple[float, float]:
    return min(p.start for p in pieces), max(p.end for p in pieces)


def _story_raw_span(pieces: list[HighlightClip]) -> tuple[float, float]:
    start, end = _story_content_span(pieces)
    pad = SHORT_RAW_PAD_SEC
    raw_start = max(0.0, start - pad)
    raw_end = max(end + pad, start + SHORT_MAX_SEC + pad)
    return raw_start, raw_end


def _story_raw_paths(short_dir: Path) -> tuple[Path, Path]:
    clips_dir = short_dir / "clips"
    return clips_dir / "story_raw.mp4", clips_dir / "story_raw.json"


def _read_story_raw_meta(meta_path: Path) -> tuple[float, float, int] | None:
    if not meta_path.is_file():
        return None
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None
    try:
        start = float(raw.get("start"))
        end = float(raw.get("end"))
        height = int(raw.get("height") or 0)
    except (TypeError, ValueError):
        return None
    if end <= start + 0.4:
        return None
    return start, end, height


def _ensure_story_raw(
    short_dir: Path,
    pieces: list[HighlightClip],
    *,
    url: str,
    work: Path,
    quality: int,
    on_progress: ProgressCb,
) -> tuple[Path, float, float]:
    """One padded YouTube fetch; later trim/extend only recuts this file."""
    content_start, content_end = _story_content_span(pieces)
    dest, meta_path = _story_raw_paths(short_dir)
    dest.parent.mkdir(parents=True, exist_ok=True)
    saved = _read_story_raw_meta(meta_path)
    if (
        saved is not None
        and is_valid_video(dest)
        and saved[2] >= int(quality) - 8
        and saved[0] <= content_start + 0.05
        and saved[1] >= content_end - 0.05
    ):
        if on_progress:
            on_progress(
                f"story-сырец уже есть {format_ts_short(saved[0])}–{format_ts_short(saved[1])}"
            )
        return dest, saved[0], saved[1]
    need_start, need_end = _story_raw_span(pieces)
    raw_start, raw_end = need_start, need_end
    if saved is not None:
        raw_start = min(saved[0], need_start)
        raw_end = max(saved[1], need_end)
    source_cache = pick_source_cache(work, quality, video_id=work.name)
    cache = source_cache if source_meets_height(source_cache, quality) else None
    if dest.exists():
        try:
            dest.unlink()
        except OSError:
            pass
    if on_progress:
        kind = "из source.mp4" if cache is not None else "с YouTube"
        on_progress(
            f"качаю широкий story-сырец {format_ts_short(raw_start)}–{format_ts_short(raw_end)} {kind}…"
        )
    download_section(
        url,
        dest,
        raw_start,
        raw_end,
        height=quality,
        source_cache=cache,
    )
    if not is_valid_video(dest):
        raise RuntimeError(
            f"Не скачался story-сырец {format_ts_short(raw_start)}–{format_ts_short(raw_end)}"
        )
    write_json(
        meta_path,
        {"start": raw_start, "end": raw_end, "height": int(quality)},
    )
    return dest, raw_start, raw_end


def _parent_story_clip(
    highlight: HighlightMeta, story: HighlightClip
) -> HighlightClip | None:
    mid = (story.start + story.end) / 2
    for clip in highlight.clips:
        if clip.kind in BOOKEND_KINDS:
            continue
        if clip.start - 0.2 <= mid <= clip.end + 0.2:
            return clip
    return None


def _parent_story_file(
    highlight: HighlightMeta,
    story: HighlightClip,
    clip_paths: list[Path] | None,
    media_cut: Path | None,
) -> Path | None:
    parent = _parent_story_clip(highlight, story)
    if parent is None:
        return None
    try:
        idx = highlight.clips.index(parent)
    except ValueError:
        return None
    if clip_paths and idx < len(clip_paths) and is_valid_video(clip_paths[idx]):
        return clip_paths[idx]
    if media_cut is not None:
        cand = media_cut / f"clip_{idx:03d}.mp4"
        if is_valid_video(cand):
            return cand
    return None


def _download_clip(
    url: str,
    clip: HighlightClip,
    dest: Path,
    *,
    work: Path,
    quality: int,
) -> Path:
    source_cache = pick_source_cache(work, quality, video_id=work.name)
    tmp = dest.parent.parent / "_dl"
    paths = prepare_clips(
        url,
        [clip],
        tmp,
        height=quality,
        download_pad=DOWNLOAD_PAD,
        source_cache=source_cache if source_meets_height(source_cache, quality) else None,
    )
    if not paths or not is_valid_video(paths[0]):
        raise RuntimeError(f"Не скачался клип {clip.kind} {clip.start:.0f}s")
    shutil.copy2(paths[0], dest)
    return dest


def _media_cut_dir(work: Path) -> Path | None:
    best: Path | None = None
    best_q = -1
    for folder in work.glob("media_*"):
        cut = folder / "cut"
        if not cut.is_dir():
            continue
        q = _quality_from_media_name(folder.name)
        if q >= best_q and any(cut.glob("clip_*.mp4")):
            best, best_q = cut, q
    return best


def _quality_from_media_name(name: str) -> int:
    if not name.endswith("p"):
        return 0
    tail = name.rsplit("_", 1)[-1]
    try:
        return int(tail[:-1])
    except ValueError:
        return 0


def _compose_vertical(
    landscape: list[Path],
    short_dir: Path,
    *,
    highlight_dir: Path,
    highlight: HighlightMeta,
    work: Path,
    plan: ShortPlan,
    utterances: list[Utterance] | None = None,
    on_progress: ProgressCb,
    auto_layout: bool = False,
    no_captions: bool = False,
) -> Path:
    from highlight.config import run_cmd, which_ffmpeg, which_ffprobe

    ffmpeg = which_ffmpeg()
    if on_progress:
        on_progress(ffmpeg_encoder_notice())
    vert_dir = short_dir / "vertical"
    if vert_dir.exists():
        shutil.rmtree(vert_dir, ignore_errors=True)
    vert_dir.mkdir(parents=True, exist_ok=True)
    boxes_path = short_dir / "boxes.json"
    boxes: dict[str, Any] = {}
    sw0, sh0 = _probe_wh(landscape[0])
    manual = None if auto_layout else load_manual_webcam_box(highlight_dir, (sw0, sh0))
    game_crop_norm = None if auto_layout else plan.game_crop_norm
    if auto_layout and on_progress:
        on_progress("черновик: авто вебка и низ")
    if manual:
        canonical = manual
        boxes["_canonical"] = list(canonical)
        boxes["_manual"] = True
        if on_progress:
            on_progress(
                f"вебка вручную {canonical[2] - canonical[0]}×{canonical[3] - canonical[1]} "
                f"@ ({canonical[0]},{canonical[1]})"
            )
    else:
        canonical = _resolve_canonical_webcam(
            landscape, short_dir / "_frames", on_progress=on_progress
        )
        boxes["_manual"] = False
        if canonical:
            boxes["_canonical"] = list(canonical)
            if on_progress:
                on_progress(
                    f"вебка (лицо) {canonical[2] - canonical[0]}×{canonical[3] - canonical[1]} "
                    f"@ ({canonical[0]},{canonical[1]})"
                )
        else:
            boxes["_canonical"] = None
            if on_progress:
                on_progress(
                    "вебку не нашёл. Выделите вручную: highlight webcam "
                    f"{highlight_dir.parent.name}"
                )

    top_h = _webcam_top_h(canonical, sw0, sh0)
    bot_h = SHORT_H - top_h
    boxes["_top_h"] = top_h
    boxes["_auto_layout"] = bool(auto_layout)
    boxes["_game_crop_norm"] = list(game_crop_norm or [])
    if on_progress:
        on_progress(f"шапка вебки {SHORT_W}×{top_h} (шов y={top_h})")

    parts: list[Path] = []
    windows: list[dict] = []
    used = 0.0
    for i, src in enumerate(landscape):
        dur = _probe_duration(src)
        remain_budget = SHORT_MAX_SEC - used
        if remain_budget < 0.4:
            break
        take = min(dur, remain_budget)
        if manual:
            sw, sh = _probe_wh(src)
            box = load_manual_webcam_box(highlight_dir, (sw, sh))
        else:
            box = _box_for_clip(
                src, canonical, short_dir / "_frames", on_progress=on_progress
            )
        boxes[src.name] = list(box) if box else None
        if on_progress:
            tag = "вебка" if box else "без вебки"
            if box and canonical and not manual and box != canonical:
                tag += " (сдвинулась)"
            on_progress(f"9:16 {src.name} {tag}")
        dest = vert_dir / f"v_{i:03d}.mp4"
        fade_in, fade_out = _vertical_fade_durs(src, plan, highlight, i, len(landscape))
        video_fade = 0.0
        if i == len(landscape) - 1:
            src_clip = _source_clip_for(src, highlight, plan)
            try:
                video_fade = float(
                    ((src_clip.edge_debug if src_clip is not None else None) or {}).get(
                        "video_fade_out"
                    )
                    or 0
                )
            except (TypeError, ValueError):
                video_fade = 0.0
        _render_vertical_clip(
            ffmpeg,
            src,
            dest,
            box=box,
            duration=take if take < dur - 0.05 else None,
            top_h=top_h,
            bot_h=bot_h,
            game_crop_norm=game_crop_norm,
            fade_in=fade_in,
            fade_out=fade_out,
            video_fade_out=video_fade,
        )
        if is_valid_video(dest):
            parts.append(dest)
            taken = min(take, _probe_duration(dest))
            src_clip = _source_clip_for(src, highlight, plan)
            src_start = float(src_clip.start) if src_clip is not None else 0.0
            windows.append(
                {
                    "file": src.name,
                    "offset": used,
                    "take": taken,
                    "src_start": src_start,
                    "src_end": src_start + taken,
                }
            )
            used += taken
    write_json(boxes_path, boxes)
    if not parts:
        raise RuntimeError("Не собрались вертикальные клипы шортса.")

    concat_list = vert_dir / "concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in parts) + "\n",
        encoding="utf-8",
    )
    out = short_dir / "short.mp4"
    built = short_dir / "short.__build.mp4"
    if on_progress:
        on_progress(f"склейка short.mp4 (~{used:.0f} с)…")
    from highlight.config import run_cmd as _run

    _run(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-stats",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            *ffmpeg_vencode(movflags=True),
            str(built),
        ],
        capture=False,
    )
    if not is_valid_video(built):
        raise RuntimeError("ffmpeg не собрал short.mp4")
    _replace_video(built, out)
    _burn_short_cta(
        ffmpeg, out, short_dir, plan, top_h=top_h, on_progress=on_progress
    )
    if not no_captions:
        from highlight.short_captions import burn_short_captions

        cap = burn_short_captions(
            ffmpeg,
            out,
            short_dir,
            windows=windows,
            work=work,
            top_h=top_h,
            utterances=utterances or [],
            on_progress=on_progress,
        )
        if on_progress and cap.is_file():
            on_progress(f"готово: {cap.name}")
    _ = which_ffprobe
    return out


def _bad_short_cta(text: str) -> bool:
    blob = (text or "").casefold().replace("ё", "е")
    banned = (
        "на канале",
        "больше истор",
        "полный хайлайт",
        "продолжение в",
        "ссылк",
        "подпиш",
        "досмотр",
        "до конца",
        "не переключ",
        "на стрим",
        "заходи",
        "заходите",
        "приходи",
        "приходите",
        "загляни",
        "загляните",
        "переходи",
        "переходите",
        "смотри ",
        "смотрите ",
        "подписывай",
        "подпишись",
        "нажми",
        "жми",
    )
    return any(phrase in blob for phrase in banned)


def _resolve_hook_text(plan: ShortPlan) -> str:
    candidates = [
        (plan.cta or "").strip(),
        " ".join(
            str(x).strip() for x in (plan.cover_lines or []) if str(x).strip()
        ),
        (plan.title or "").strip(),
        SHORT_CTA_DEFAULT,
    ]
    for raw in candidates:
        if not raw or _bad_short_cta(raw):
            continue
        text = fit_short_cta(raw)
        if text and not _bad_short_cta(text):
            return text
    return SHORT_CTA_DEFAULT


def _burn_short_cta(
    ffmpeg: str,
    video: Path,
    short_dir: Path,
    plan: ShortPlan,
    *,
    top_h: int,
    on_progress: ProgressCb,
) -> None:
    from highlight.config import run_cmd

    text = _resolve_hook_text(plan)
    png = short_dir / "cta.png"
    render_short_cta_png(
        png,
        text,
        place="seam",
        size=(SHORT_W, SHORT_H),
        seam_y=_even(top_h),
    )
    tmp = short_dir / "short.__cta.mp4"
    if tmp.exists():
        tmp.unlink()
    if on_progress:
        on_progress(f"надпись «{text}» под вебкой, сверху игрового кадра")
    proc = run_cmd(
        [
            ffmpeg,
            "-y",
            "-i",
            str(video),
            "-loop",
            "1",
            "-i",
            str(png),
            "-filter_complex",
            "[0:v][1:v]overlay=0:0:eof_action=pass[v]",
            "-map",
            "[v]",
            "-map",
            "0:a?",
            *ffmpeg_vencode(),
            "-shortest",
            "-movflags",
            "+faststart",
            str(tmp),
        ],
        capture=True,
        check=False,
    )
    if proc.returncode == 0 and is_valid_video(tmp):
        _replace_video(tmp, video)
        return
    if on_progress:
        on_progress("надпись не наложилась — оставляю шортс без текста")
    if tmp.exists():
        tmp.unlink()


def _detect_box(src: Path, frame_dir: Path) -> tuple[int, int, int, int] | None:
    hit = _detect_box_scored(src, frame_dir)
    return None if hit is None else hit[0]


def _detect_box_scored(
    src: Path, frame_dir: Path, *, t: float | None = None
) -> tuple[tuple[int, int, int, int], float] | None:
    frame_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{t:.2f}" if t is not None else "auto"
    frame = frame_dir / f"{src.stem}_{stamp}.jpg"
    try:
        dur = _probe_duration(src)
        ts = t if t is not None else min(1.2, max(0.3, dur * 0.45))
        ts = min(max(0.15, ts), max(0.15, dur - 0.12))
        extract_frame(src, frame, ts)
        img = Image.open(frame).convert("RGB")
        return confident_webcam_box(img)
    except Exception:
        return None


def _resolve_canonical_webcam(
    paths: list[Path],
    frame_dir: Path,
    *,
    on_progress: ProgressCb,
) -> tuple[int, int, int, int] | None:
    """Find the webcam slot where YuNet is sure, then freeze that overlay region."""
    hits: list[tuple[float, tuple[int, int, int, int], int, int]] = []
    for i, src in enumerate(paths):
        sw, sh = _probe_wh(src)
        dur = _probe_duration(src)
        is_story = "story" in src.name.lower()
        fracs = (0.25, 0.45, 0.65, 0.85) if is_story or i == len(paths) - 1 else (0.4, 0.7)
        for frac in fracs:
            ts = max(0.2, min(dur - 0.12, dur * frac))
            hit = _detect_box_scored(src, frame_dir, t=ts)
            if hit is None:
                continue
            box, score = hit
            hits.append((score, box, sw, sh))
    if not hits:
        for src in paths:
            sw, sh = _probe_wh(src)
            hit = _detect_box_scored(src, frame_dir)
            if hit is None:
                continue
            box, score = hit
            hits.append((score, box, sw, sh))
    if not hits:
        return None
    corners: dict[str, list[tuple[int, int, int, int]]] = {}
    sizes: dict[str, tuple[int, int]] = {}
    for _score, box, sw, sh in hits:
        key = _corner_key(box, sw, sh)
        corners.setdefault(key, []).append(box)
        sizes[key] = (sw, sh)
    best_key = max(corners, key=lambda k: len(corners[k]))
    cluster = corners[best_key]
    sw, sh = sizes[best_key]
    return expand_webcam_slot(_median_box(cluster), sw, sh)


def _corner_key(box: tuple[int, int, int, int], width: int, height: int) -> str:
    cx = (box[0] + box[2]) / 2 / max(1, width)
    cy = (box[1] + box[3]) / 2 / max(1, height)
    return ("T" if cy < 0.5 else "B") + ("L" if cx < 0.5 else "R")


def _median_box(
    boxes: list[tuple[int, int, int, int]]
) -> tuple[int, int, int, int]:
    def mid(idx: int) -> int:
        vals = sorted(b[idx] for b in boxes)
        return vals[len(vals) // 2]

    return (mid(0), mid(1), mid(2), mid(3))


def _box_for_clip(
    src: Path,
    canonical: tuple[int, int, int, int] | None,
    frame_dir: Path,
    *,
    on_progress: ProgressCb,
) -> tuple[int, int, int, int] | None:
    if canonical is None:
        return _detect_box(src, frame_dir)
    dur = _probe_duration(src)
    local = _detect_box_scored(src, frame_dir, t=min(dur * 0.45, max(0.3, dur - 0.2)))
    if local is None:
        return canonical
    box, _score = local
    if box_iou(box, canonical) >= 0.28 or box_center_in(box, canonical):
        return canonical
    sw, sh = _probe_wh(src)
    moved = expand_webcam_slot(box, sw, sh)
    if on_progress:
        on_progress(f"  вебка сдвинулась в {src.name}")
    return moved


def _vertical_fade_durs(
    src: Path,
    plan: ShortPlan,
    highlight: HighlightMeta,
    index: int,
    n: int,
) -> tuple[float, float]:
    clip = _source_clip_for(src, highlight, plan)
    nxt = None
    if index + 1 < n and plan.story is not None:
        pieces = _story_render_pieces(plan)
        if len(pieces) > 1 and src.name.lower().startswith("story"):
            try:
                pi = int(src.stem.split("_")[1]) if "_" in src.stem else 0
            except (IndexError, ValueError):
                pi = 0
            if pi + 1 < len(pieces):
                nxt = pieces[pi + 1]
    fade_in = 0.04
    fade_out = 0.04
    if clip is not None:
        fade_in = float((clip.edge_debug or {}).get("fade_in") or 0.04)
        fade_out = float((clip.edge_debug or {}).get("fade_out") or 0.04)
        if clip.kind == "hook":
            fade_in = 0.0
            fade_out = min(fade_out, 0.15)
        if (clip.edge_debug or {}).get("join") == "skip":
            fade_in = min(fade_in, SKIP_AFADE_SEC)
    if nxt is not None and (nxt.edge_debug or {}).get("join") == "skip":
        fade_out = min(fade_out, SKIP_AFADE_SEC)
    elif n > 1 and index < n - 1 and src.name.lower().startswith("story"):
        fade_out = min(max(fade_out, 0.04), SKIP_AFADE_SEC)
    return fade_in, fade_out


def _render_vertical_clip(
    ffmpeg: str,
    src: Path,
    dest: Path,
    *,
    box: tuple[int, int, int, int] | None,
    duration: float | None,
    top_h: int,
    bot_h: int,
    game_crop_norm: list[float] | None = None,
    fade_in: float = 0.0,
    fade_out: float = 0.0,
    video_fade_out: float = 0.0,
) -> None:
    from highlight.config import run_cmd

    sw, sh = _probe_wh(src)
    fc = _vertical_filter(
        sw,
        sh,
        box,
        top_h=top_h,
        bot_h=bot_h,
        game_crop_norm=game_crop_norm,
    )
    take = duration if duration is not None else _probe_duration(src)
    af_parts: list[str] = []
    if fade_in > 0.01:
        af_parts.append(f"afade=t=in:st=0:d={min(fade_in, max(0.05, take / 3.0)):.3f}")
    v_out = "[vout]"
    if fade_out > 0.01:
        d = min(fade_out, max(0.05, take / 3.0))
        st = max(0.02, take - d)
        end_t = st + d
        af_parts.append(
            f"afade=t=out:st={st:.3f}:d={d:.3f},"
            f"volume=0:enable='gte(t,{end_t:.3f})'"
        )
    if video_fade_out > 0.01:
        vd = min(video_fade_out, max(0.05, take / 3.0))
        vst = max(0.02, take - vd)
        fc += f";[vout]fade=t=out:st={vst:.3f}:d={vd:.3f}:color=black[vfade]"
        v_out = "[vfade]"
    argv = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
    if duration is not None:
        argv += ["-t", f"{max(0.4, duration):.3f}"]
    argv += [
        "-i",
        str(src),
        "-filter_complex",
        fc,
        "-map",
        v_out,
        "-map",
        "0:a?",
        *ffmpeg_vencode(),
        "-shortest",
    ]
    if af_parts:
        argv += ["-af", ",".join(af_parts)]
    argv.append(str(dest))
    run_cmd(argv, capture=True)


def _vertical_filter(
    sw: int,
    sh: int,
    box: tuple[int, int, int, int] | None,
    *,
    top_h: int,
    bot_h: int,
    game_crop_norm: list[float] | None = None,
) -> str:
    if box is None:
        if game_crop_norm and len(game_crop_norm) == 4:
            gx, gy, gw, gh = _norm_game_crop(game_crop_norm, sw, sh)
            bottom = (
                f"[s2]crop={gw}:{gh}:{gx}:{gy},"
                f"scale={SHORT_W}:{bot_h}:force_original_aspect_ratio=increase,"
                f"crop={SHORT_W}:{bot_h},setsar=1,format=yuv420p[bot];"
            )
        else:
            bottom = (
                f"[s2]scale={SHORT_W}:{bot_h}:force_original_aspect_ratio=increase,"
                f"crop={SHORT_W}:{bot_h},setsar=1,format=yuv420p[bot];"
            )
        return (
            f"[0:v]split=2[s1][s2];"
            f"[s1]scale={SHORT_W}:{top_h}:force_original_aspect_ratio=increase,"
            f"crop={SHORT_W}:{top_h},setsar=1,format=yuv420p[top];"
            f"{bottom}"
            f"[top][bot]vstack=inputs=2,format=yuv420p[vout]"
        )
    l, t, r, b = _clamp_box(box, sw, sh)
    cam_w, cam_h = _even(r - l), _even(b - t)
    cam_x, cam_y = _even(l), _even(t)
    if cam_x + cam_w > sw:
        cam_w = _even(sw - cam_x)
    if cam_y + cam_h > sh:
        cam_h = _even(sh - cam_y)
    if cam_w < 8 or cam_h < 8:
        return _vertical_filter(sw, sh, None, top_h=top_h, bot_h=bot_h)
    if game_crop_norm and len(game_crop_norm) == 4:
        gx, gy, gw, gh = _norm_game_crop(game_crop_norm, sw, sh)
    else:
        gx, gy, gw, gh = _game_crop(
            (cam_x, cam_y, cam_x + cam_w, cam_y + cam_h), sw, sh
        )
    return (
        f"[0:v]split=2[s1][s2];"
        f"[s1]crop={cam_w}:{cam_h}:{cam_x}:{cam_y},"
        f"scale={SHORT_W}:{top_h}:force_original_aspect_ratio=increase,"
        f"crop={SHORT_W}:{top_h},setsar=1,format=yuv420p[top];"
        f"[s2]crop={gw}:{gh}:{gx}:{gy},"
        f"scale={SHORT_W}:{bot_h}:force_original_aspect_ratio=increase,"
        f"crop={SHORT_W}:{bot_h},setsar=1,format=yuv420p[bot];"
        f"[top][bot]vstack=inputs=2,format=yuv420p[vout]"
    )


def _norm_game_crop(
    norm: list[float], sw: int, sh: int
) -> tuple[int, int, int, int]:
    left, top, right, bottom = [max(0.0, min(1.0, float(x))) for x in norm[:4]]
    x = max(0, min(sw - 2, int(round(left * sw))))
    y = max(0, min(sh - 2, int(round(top * sh))))
    w = _even(max(2, int(round((right - left) * sw))))
    h = _even(max(2, int(round((bottom - top) * sh))))
    w = min(w, _even(sw - x))
    h = min(h, _even(sh - y))
    return x, y, max(2, w), max(2, h)


def _webcam_top_h(
    box: tuple[int, int, int, int] | None,
    sw: int,
    sh: int,
) -> int:
    lo = _even(int(SHORT_H * SHORT_TOP_MIN_RATIO))
    hi = _even(int(SHORT_H * SHORT_TOP_MAX_RATIO))
    if box is None or sw < 8 or sh < 8:
        h = _even(int(SHORT_H * SHORT_TOP_RATIO))
        return max(lo, min(hi, h))
    l, t, r, b = _clamp_box(box, sw, sh)
    cam_w = max(2, r - l)
    cam_h = max(2, b - t)
    h = _even(int(SHORT_W * cam_h / cam_w))
    return max(lo, min(hi, h))


def _source_clip_for(
    src: Path,
    highlight: HighlightMeta,
    plan: ShortPlan,
) -> HighlightClip | None:
    name = src.name.lower()
    if name.startswith("hook_"):
        try:
            idx = int(src.stem.split("_")[1])
        except (IndexError, ValueError):
            return None
        hooks = [c for c in highlight.clips if c.kind == "hook"]
        if 0 <= idx < len(hooks):
            return hooks[idx]
        if 0 <= idx < len(plan.hooks):
            return plan.hooks[idx]
        return None
    if name.startswith("story"):
        pieces = _story_render_pieces(plan) if plan.story is not None else []
        if "_" in src.stem and pieces:
            try:
                idx = int(src.stem.split("_")[1])
            except (IndexError, ValueError):
                idx = 0
            if 0 <= idx < len(pieces):
                return pieces[idx]
        if plan.story is not None:
            return plan.story
    return None


def _clamp_box(
    box: tuple[int, int, int, int], w: int, h: int
) -> tuple[int, int, int, int]:
    l, t, r, b = box
    l = max(0, min(_even(l), w - 4))
    t = max(0, min(_even(t), h - 4))
    r = max(l + 4, min(_even(r), w))
    b = max(t + 4, min(_even(b), h))
    if (r - l) % 2:
        r = min(w, r + 1)
    if (b - t) % 2:
        b = min(h, b + 1)
    return l, t, r, b


def _game_crop(
    box: tuple[int, int, int, int], w: int, h: int
) -> tuple[int, int, int, int]:
    l, t, r, b = box
    cands = [
        (0, 0, _even(l), _even(h)),
        (_even(r), 0, _even(w - r), _even(h)),
        (0, 0, _even(w), _even(t)),
        (0, _even(b), _even(w), _even(h - b)),
    ]
    usable = [c for c in cands if c[2] >= 64 and c[3] >= 64]
    if not usable:
        return 0, 0, _even(w), _even(h)
    gx, gy, gw, gh = max(usable, key=lambda c: c[2] * c[3])
    if gw < w * 0.32 or gh < h * 0.32:
        return 0, 0, _even(w), _even(h)
    return gx, gy, gw, gh


def _even(n: int) -> int:
    n = int(n)
    return n if n % 2 == 0 else n - 1


def _render_short_cover(
    video: Path,
    dest: Path,
    plan: ShortPlan,
    *,
    mode: Mode,
    on_progress: ProgressCb,
) -> None:
    if on_progress:
        on_progress("обложка шортса…")
    frame = dest.with_name("thumb_frame.jpg")
    t = plan.hooks_sec + (plan.story.duration * 0.35 if plan.story else 1.0)
    try:
        total = _probe_duration(video)
        t = min(max(0.4, t), max(0.4, total - 0.3))
    except Exception:
        t = 1.0
    extract_frame(video, frame, t)
    lines = plan.cover_lines[:2] or ["шортс", "хайлайт"]
    render_cover(
        frame,
        dest,
        mode=mode,
        lines=lines,
        size=(SHORT_W, SHORT_H),
        badge="шортс",
    )


def _probe_duration(path: Path) -> float:
    from highlight.config import run_cmd, which_ffprobe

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
    )
    try:
        return float(proc.stdout.strip())
    except ValueError:
        return 1.0


def _probe_wh(path: Path) -> tuple[int, int]:
    from highlight.config import run_cmd, which_ffprobe

    proc = run_cmd(
        [
            which_ffprobe(),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0:s=x",
            str(path),
        ],
        capture=True,
    )
    raw = (proc.stdout or "").strip().split("x")
    try:
        return int(raw[0]), int(raw[1])
    except (IndexError, ValueError):
        h = probe_height(path) or 1080
        return 1920 if h >= 720 else 426, h
