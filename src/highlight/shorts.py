from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from highlight.chapters import format_title_file
from highlight.config import (
    DOWNLOAD_PAD,
    SHORT_CTA_DEFAULT,
    SHORT_H,
    SHORT_HASHTAGS,
    SHORT_MAX_SEC,
    SHORT_TOP_MAX_RATIO,
    SHORT_TOP_MIN_RATIO,
    SHORT_TOP_RATIO,
    SHORT_W,
    apply_short_highlight_link,
    ffmpeg_encoder_notice,
    ffmpeg_vencode,
    load_highlight_youtube_id,
    save_highlight_youtube_id,
    write_json,
)
from highlight.cover import extract_frame, render_cover, render_short_cta_png
from highlight.editor import cut_normalized, prepare_clips
from highlight.models import HighlightClip, HighlightMeta, Mode, ShortPlan, Utterance
from highlight.selector import pick_short_moment
from highlight.splash import (
    box_center_in,
    box_iou,
    confident_webcam_box,
    expand_webcam_slot,
)
from highlight.webcam_pick import load_manual_webcam_box
from highlight.youtube import (
    is_valid_video,
    pick_source_cache,
    probe_height,
    source_meets_height,
)

ProgressCb = Callable[[str], None] | None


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


def sync_short_highlight_link(highlight_dir: Path, yt_id: str) -> Path | None:
    """Rewrite short/title.txt + short.json with the uploaded highlight URL."""
    highlight_dir = highlight_dir.resolve()
    vid = _parse_youtube_id(yt_id)
    if not vid:
        return None
    save_highlight_youtube_id(highlight_dir, vid)
    short_dir = highlight_dir / "short"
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
    on_progress: ProgressCb = None,
) -> Path:
    """Create or rebuild a 9:16 short next to the highlight."""
    highlight_dir = highlight_dir.resolve()
    work = (work or highlight_dir.parent).resolve()
    meta = highlight or _load_highlight_meta(highlight_dir)
    if not meta.clips:
        raise RuntimeError(f"Пустой highlight.json в {highlight_dir}")
    short_dir = highlight_dir / "short"
    short_dir.mkdir(parents=True, exist_ok=True)
    plan_path = short_dir / "short.json"
    video_id = meta.video_id or work.name
    meta.video_id = video_id
    stream_url = url or f"https://www.youtube.com/watch?v={video_id}"

    if keep_plan:
        fresh = False
    plan: ShortPlan | None = None
    if not fresh and plan_path.is_file():
        try:
            plan = ShortPlan.from_dict(json.loads(plan_path.read_text(encoding="utf-8")))
            if on_progress:
                on_progress("план шортса из short.json")
        except Exception:
            plan = None
    if plan is None:
        uts = utterances if utterances is not None else _load_utterances(work)
        if on_progress:
            on_progress("Gemini выбирает story-затравку…")
        plan = pick_short_moment(meta, uts, uploader=uploader)
        plan.video_id = video_id
        plan.stream_url = stream_url
        plan.source_title = plan.source_title or meta.source_title
        write_json(plan_path, plan.to_dict())
        if on_progress:
            story_s = f"{plan.story.duration:.1f}s" if plan.story else "нет"
            on_progress(
                f"хуки {plan.hooks_sec:.1f}s + story {story_s} "
                f"(бюджет {plan.remain_sec:.1f}s)"
            )
    if not plan.hooks and plan.story is None:
        raise RuntimeError("В хайлайте нет хуков и story — шортс собирать не из чего.")

    plan.cta = _resolve_hook_text(plan)
    plan.cta_place = "seam"

    yt_id = resolve_highlight_yt_id(highlight_dir, highlight_yt_id)
    plan.description = apply_short_highlight_link(plan.description or "", yt_id)
    write_json(plan_path, plan.to_dict())
    title_path = short_dir / "title.txt"
    title_path.write_text(
        format_title_file(plan.title, [], plan.description or SHORT_HASHTAGS),
        encoding="utf-8",
    )
    if yt_id and on_progress:
        on_progress(f"ссылка на хайлайт: https://youtu.be/{yt_id}")
    if skip_download:
        if on_progress:
            on_progress("--skip-download: short.json и title.txt, видео не собираю")
        return title_path

    land = _prepare_landscape_clips(
        short_dir,
        plan,
        highlight=meta,
        work=work,
        url=stream_url,
        quality=quality,
        clip_paths=clip_paths,
        on_progress=on_progress,
    )
    if not land:
        raise RuntimeError("Нет исходников для шортса (хуки/story).")

    uts_for_cap = utterances
    if uts_for_cap is None:
        try:
            uts_for_cap = _load_utterances(work)
        except RuntimeError:
            uts_for_cap = []
    out = _compose_vertical(
        land,
        short_dir,
        highlight_dir=highlight_dir,
        highlight=meta,
        work=work,
        plan=plan,
        utterances=uts_for_cap,
        on_progress=on_progress,
    )
    if not no_cover:
        _render_short_cover(
            out,
            short_dir / "cover.jpg",
            plan,
            mode=meta.mode,
            on_progress=on_progress,
        )
    if on_progress:
        on_progress(f"готово: {out}")
    return out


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
) -> list[Path]:
    clips_dir = short_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    media_cut = _media_cut_dir(work)
    hook_n = 0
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
        dest = clips_dir / "story.mp4"
        if not _story_clip_ok(dest, plan.story):
            parent_src = _parent_story_file(highlight, plan.story, clip_paths, media_cut)
            if parent_src is not None:
                parent = _parent_story_clip(highlight, plan.story)
                ss = max(0.0, plan.story.start - parent.start) if parent else 0.0
                if on_progress:
                    on_progress(f"режу story из клипа хайлайта @ {ss:.1f}s")
                cut_normalized(
                    parent_src,
                    dest,
                    ss=ss,
                    duration=plan.story.duration,
                    height=quality,
                )
            else:
                if on_progress:
                    on_progress("качаю story-кусок…")
                _download_clip(url, plan.story, dest, work=work, quality=quality)
        out.append(dest)
    return [p for p in out if is_valid_video(p)]


def _story_clip_ok(path: Path, story: HighlightClip) -> bool:
    if not is_valid_video(path):
        return False
    try:
        return abs(_probe_duration(path) - story.duration) <= 0.12
    except Exception:
        return False


def _parent_story_clip(
    highlight: HighlightMeta, story: HighlightClip
) -> HighlightClip | None:
    mid = (story.start + story.end) / 2
    for clip in highlight.clips:
        if clip.kind != "story":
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
    manual = load_manual_webcam_box(highlight_dir, (sw0, sh0))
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
        _render_vertical_clip(
            ffmpeg,
            src,
            dest,
            box=box,
            duration=take if take < dur - 0.05 else None,
            top_h=top_h,
            bot_h=bot_h,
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
            str(out),
        ],
        capture=False,
    )
    if not is_valid_video(out):
        raise RuntimeError("ffmpeg не собрал short.mp4")
    _burn_short_cta(
        ffmpeg, out, short_dir, plan, top_h=top_h, on_progress=on_progress
    )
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


def _legacy_highlight_cta(text: str) -> bool:
    blob = (text or "").casefold()
    if "хайлайт" not in blob and "highlight" not in blob:
        return False
    return "описан" in blob or "ссылк" in blob or "описании" in blob


def _resolve_hook_text(plan: ShortPlan) -> str:
    raw = (plan.cta or "").strip()
    if raw and not _legacy_highlight_cta(raw):
        return raw
    lines = [str(x).strip() for x in (plan.cover_lines or []) if str(x).strip()]
    if lines:
        return " ".join(lines[:2])
    title = (plan.title or "").strip()
    if title:
        return title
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
        on_progress(f"надпись «{text}» на стыке вебки")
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
        if video.exists():
            video.unlink()
        tmp.replace(video)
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


def _render_vertical_clip(
    ffmpeg: str,
    src: Path,
    dest: Path,
    *,
    box: tuple[int, int, int, int] | None,
    duration: float | None,
    top_h: int,
    bot_h: int,
) -> None:
    from highlight.config import run_cmd

    sw, sh = _probe_wh(src)
    fc = _vertical_filter(sw, sh, box, top_h=top_h, bot_h=bot_h)
    argv = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
    if duration is not None:
        argv += ["-t", f"{max(0.4, duration):.3f}"]
    argv += [
        "-i",
        str(src),
        "-filter_complex",
        fc,
        "-map",
        "[vout]",
        "-map",
        "0:a?",
        *ffmpeg_vencode(),
        "-shortest",
        str(dest),
    ]
    run_cmd(argv, capture=True)


def _vertical_filter(
    sw: int,
    sh: int,
    box: tuple[int, int, int, int] | None,
    *,
    top_h: int,
    bot_h: int,
) -> str:
    if box is None:
        return (
            f"[0:v]split=2[s1][s2];"
            f"[s1]scale={SHORT_W}:{top_h}:force_original_aspect_ratio=increase,"
            f"crop={SHORT_W}:{top_h},setsar=1,format=yuv420p[top];"
            f"[s2]scale={SHORT_W}:{bot_h}:force_original_aspect_ratio=increase,"
            f"crop={SHORT_W}:{bot_h},setsar=1,format=yuv420p[bot];"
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
    gx, gy, gw, gh = _game_crop((cam_x, cam_y, cam_x + cam_w, cam_y + cam_h), sw, sh)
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
    if "story" in name and plan.story is not None:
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
