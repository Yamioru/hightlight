from __future__ import annotations

import array
import shutil
from pathlib import Path
from typing import Callable

from PIL import Image

from highlight.config import (
    AUDIO_XFADE,
    BRIDGE_SEC,
    CUT_SEEK_STAMP,
    END_FADE_SEC,
    INTRO_HIT_FALLBACK,
    INTRO_HUSH_SEC,
    INTRO_RUMBLE_SEC,
    INTRO_SOUND,
    INTRO_ZOOM,
    SKIP_AFADE_SEC,
    SKIP_DIP_SEC,
    SKIP_DIP_WASH,
    SNAP_HEAD_FRAMES,
    SNAP_HEAD_SCALE,
    SNAP_TAIL_SEC,
    canvas_size,
    ffmpeg_encoder_notice,
    ffmpeg_vencode,
    find_intro_sound,
    run_cmd,
    vf_fit,
    which_ffmpeg,
    which_ffprobe,
)
from highlight.chapters import format_title_file
from highlight.cover import extract_frame, render_cover
from highlight.credits import render_credits
from highlight.models import HighlightClip, HighlightMeta, Mode
from highlight.splash import frame_has_streamer_face, intro_still, render_splash
from highlight.youtube import (
    SOURCE_HEIGHT_SLACK,
    download_section,
    is_valid_video,
    probe_height,
    source_meets_height,
)

ProgressCb = Callable[[str], None] | None


def prepare_clips(
    url: str,
    clips: list[HighlightClip],
    work: Path,
    *,
    height: int,
    download_pad: float,
    source_cache: Path | None = None,
    on_progress: ProgressCb = None,
) -> list[Path]:
    """Download padded sections once, then cut precisely from absolute times.

    A 240p `source.mp4` is only used for preview. For `-q 1080` only the
    highlight fragments are fetched at 1080p — never the whole stream.
    """
    raw_dir = work / "raw"
    cut_dir = work / "cut"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cut_dir.mkdir(parents=True, exist_ok=True)
    _invalidate_old_seeks(cut_dir, raw_dir)
    use_source = source_meets_height(source_cache, height)
    ingest = probe_height(source_cache) if use_source else height
    if _ingest_too_low(cut_dir, height):
        if on_progress:
            prev = _read_ingest_height(cut_dir)
            on_progress(
                f"клипы были из {prev or 'низкого'}p — качаю заново в {height}p"
            )
        _wipe_clip_files(cut_dir, raw_dir)
    _write_ingest_height(cut_dir, ingest)
    paths: list[Path] = []
    ffmpeg = which_ffmpeg()
    if on_progress:
        on_progress(ffmpeg_encoder_notice())
    for i, clip in enumerate(clips):
        if on_progress:
            on_progress(f"клип {i + 1}/{len(clips)} {clip.kind} {clip.start:.0f}s")
        raw = raw_dir / f"clip_{i:03d}.mp4"
        cut = cut_dir / f"clip_{i:03d}.mp4"
        need = True
        local_start = download_pad if clip.start >= download_pad else clip.start
        cut_src = source_cache if use_source else raw
        cut_ss = clip.start if use_source else local_start
        if is_valid_video(cut):
            try:
                if abs(_probe_duration(cut) - clip.duration) <= 0.08:
                    need = False
            except Exception:
                need = True
        if need:
            if raw.exists() and not use_source:
                raw.unlink()
            if cut.exists():
                cut.unlink()
        if not use_source:
            download_section(
                url,
                raw,
                max(0.0, clip.start - download_pad),
                clip.end + download_pad,
                height=height,
                source_cache=source_cache,
            )
        if need or not is_valid_video(cut):
            _cut_normalize(
                ffmpeg,
                src=cut_src,
                dest=cut,
                ss=cut_ss,
                duration=clip.duration,
                height=height,
            )
        probed = 0.0
        try:
            probed = _probe_duration(cut)
        except Exception:
            probed = 0.0
        expected = clip.duration
        short_by = max(0.0, expected - probed)
        clip.edge_debug = {
            **clip.edge_debug,
            "ffmpeg_ss": round(cut_ss, 3),
            "ffmpeg_t": round(expected, 3),
            "probed_duration": round(probed, 3),
            "short_by": round(short_by, 3),
            "seek_src": "source" if use_source else "ydl",
            "ingest_height": ingest,
        }
        paths.append(cut)
    return paths


def cut_normalized(
    src: Path,
    dest: Path,
    *,
    ss: float,
    duration: float,
    height: int,
) -> Path:
    """Public cut: -ss before -i, transcode to canvas (no stream copy)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    _cut_normalize(
        which_ffmpeg(),
        src=src,
        dest=dest,
        ss=ss,
        duration=duration,
        height=height,
    )
    return dest


def _ingest_stamp(cut_dir: Path) -> Path:
    return cut_dir / ".ingest_height"


def _read_ingest_height(cut_dir: Path) -> int:
    stamp = _ingest_stamp(cut_dir)
    if not stamp.exists():
        return 0
    try:
        return int(stamp.read_text(encoding="utf-8").strip().splitlines()[0])
    except (ValueError, OSError):
        return 0


def _write_ingest_height(cut_dir: Path, height: int) -> None:
    cut_dir.mkdir(parents=True, exist_ok=True)
    _ingest_stamp(cut_dir).write_text(str(int(height)), encoding="utf-8")


def _ingest_too_low(cut_dir: Path, height: int) -> bool:
    prev = _read_ingest_height(cut_dir)
    return prev < int(height) - SOURCE_HEIGHT_SLACK


def _wipe_clip_files(cut_dir: Path, raw_dir: Path) -> None:
    for folder in (cut_dir, raw_dir):
        if not folder.exists():
            continue
        for p in folder.glob("clip_*.mp4"):
            try:
                p.unlink()
            except OSError:
                pass


def _invalidate_old_seeks(cut_dir: Path, raw_dir: Path) -> None:
    stamp = cut_dir / ".seek"
    current = stamp.read_text(encoding="utf-8").strip() if stamp.exists() else ""
    if current == CUT_SEEK_STAMP:
        return
    for folder in (cut_dir, raw_dir):
        for p in folder.glob("clip_*.mp4"):
            try:
                p.unlink()
            except OSError:
                pass
    stamp.write_text(CUT_SEEK_STAMP, encoding="utf-8")


def assemble(
    clips: list[Path],
    meta: HighlightMeta,
    dest_dir: Path,
    *,
    mode: Mode,
    no_cover: bool,
    burn_subs: bool,
    work: Path,
    source_for_thumb: Path | None,
    thumb_time: float = 1.0,
    srt_path: Path | None = None,
    highlight_clips: list[HighlightClip] | None = None,
    nicks: list[str] | None = None,
    credits_music: Path | None = None,
    intro_sound: Path | None = None,
    on_progress: ProgressCb = None,
    height: int = 1080,
) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = which_ffmpeg()
    canvas = canvas_size(height)
    w, h = canvas

    hl = highlight_clips or []
    skip_fade_in: set[int] = set()
    if on_progress:
        on_progress("заставка intro…")
    intro_mp4 = _require_intro(
        ffmpeg,
        clips=clips,
        highlight_clips=hl,
        meta=meta,
        intro_sound=intro_sound,
        work=work,
        canvas=canvas,
    )
    skip_fade_in.add(0)

    if on_progress:
        on_progress("стилизация клипов…")
    styled = _style_clips(
        ffmpeg, clips, hl, work / "styled", canvas=canvas, on_progress=on_progress
    )
    parts = [intro_mp4]
    body = list(styled)
    bridge_at = _bridge_insert_index(hl)
    bridge_mp4 = None
    if bridge_at is not None and 0 < bridge_at < len(body):
        if on_progress:
            on_progress("переход хуки→приветствие…")
        bridge_mp4 = _render_bridge(
            ffmpeg,
            hook_src=body[bridge_at - 1],
            greet_src=body[bridge_at],
            dest=work / "bridge.mp4",
            work=work,
            canvas=canvas,
        )
        if bridge_mp4:
            body.insert(bridge_at, bridge_mp4)
            skip_fade_in.add(1 + bridge_at)
    for i, clip in enumerate(hl):
        part_i = 1 + i
        if bridge_at is not None and bridge_mp4 and i >= bridge_at:
            part_i += 1
        if clip.kind == "hook":
            skip_fade_in.add(part_i)
    parts.extend(body)

    if nicks:
        if on_progress:
            on_progress("титры чата…")
        credits_mp4 = work / "credits.mp4"
        made = render_credits(credits_mp4, nicks, music=credits_music, size=canvas)
        if made:
            parts.append(made)

    if on_progress:
        on_progress(f"края звука {len(parts)} частей…")
    faded = _apply_audio_edges(
        ffmpeg,
        parts,
        work / "faded",
        skip_fade_in=skip_fade_in,
        on_progress=on_progress,
        canvas=canvas,
        highlight_clips=hl,
        bridge_at=bridge_at if bridge_mp4 else None,
    )
    concat_list = work / "concat.txt"
    lines = [f"file '{p.resolve().as_posix()}'" for p in faded]
    concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out = dest_dir / "highlight.mp4"
    af = _audio_filter(mode)
    vf = vf_fit(w, h)
    if burn_subs and srt_path and srt_path.exists():
        sub = srt_path.as_posix().replace("\\", "/").replace(":", "\\:")
        vf += f",subtitles='{sub}'"
    total_min = sum(_probe_duration(p) for p in faded) / 60.0 if faded else 0.0
    if on_progress:
        on_progress(f"склейка highlight.mp4 (~{total_min:.0f} мин)…")
    run_cmd(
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
            "-vf",
            vf,
            "-af",
            af,
            *ffmpeg_vencode(movflags=True),
            str(out),
        ],
        capture=False,
    )

    if not no_cover:
        if on_progress:
            on_progress("обложка (SDXL/rembg)…")
        frame = dest_dir / "thumb_frame.jpg"
        src = source_for_thumb or (clips[0] if clips else out)
        local_t = thumb_time if source_for_thumb is not None else min(
            2.0, max(0.3, _probe_duration(src) * 0.35)
        )
        extract_frame(src, frame, local_t)
        splash_work = dest_dir / "splash"
        if splash_work.exists():
            shutil.rmtree(splash_work, ignore_errors=True)
        try:
            render_splash(
                frame,
                dest_dir / "cover.jpg",
                mode=mode,
                lines=meta.cover_lines,
                work=splash_work,
            )
        except Exception:
            render_cover(
                frame,
                dest_dir / "cover.jpg",
                mode=mode,
                lines=meta.cover_lines,
            )
    (dest_dir / "title.txt").write_text(
        format_title_file(meta.title, meta.title_alt, meta.description),
        encoding="utf-8",
    )
    quality_copy = dest_dir / f"highlight.{h}p.mp4"
    if quality_copy.resolve() != out.resolve():
        shutil.copy2(out, quality_copy)
    return out


def pick_thumb_from_clips(
    meta: HighlightMeta,
    clips: list[HighlightClip],
    paths: list[Path],
) -> tuple[Path, float] | None:
    """Prefer a frame with a real webcam face (greeting), not chat/gameplay."""
    usable = [(c, p) for c, p in zip(clips, paths) if is_valid_video(p)]
    if not usable:
        return None
    ordered = sorted(
        usable,
        key=lambda pair: (
            0 if pair[0].kind == "greeting" else 1 if pair[0].kind != "farewell" else 2,
            0
            if pair[0].start <= meta.thumbnail_start <= pair[0].end
            else abs((pair[0].start + pair[0].end) / 2 - meta.thumbnail_start),
        ),
    )
    tmp = paths[0].parent.parent / "thumb_probe.jpg"
    for clip, src in ordered:
        probes = [min(1.6, max(0.4, clip.duration * 0.2)), min(3.0, max(0.5, clip.duration * 0.4))]
        for local in probes:
            try:
                extract_frame(src, tmp, local)
            except Exception:
                continue
            if frame_has_streamer_face(tmp):
                return src, local
    chosen, src = ordered[0]
    local = min(2.0, max(0.4, chosen.duration * 0.25))
    return src, local


def clip_join_style(
    clip: HighlightClip, next_clip: HighlightClip | None = None
) -> str:
    """How to treat the video head/tail: hook copy, skip dip, or scale-in snap."""
    if clip.kind == "hook":
        return "hook"
    join = (clip.edge_debug or {}).get("join")
    nxt = (next_clip.edge_debug or {}).get("join") if next_clip is not None else None
    if join == "skip" or nxt == "skip":
        return "skip"
    return "snap"


def _style_clips(
    ffmpeg: str,
    paths: list[Path],
    clips: list[HighlightClip],
    dest_dir: Path,
    *,
    canvas: tuple[int, int] = (1920, 1080),
    on_progress: ProgressCb = None,
) -> list[Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    for i, src in enumerate(paths):
        dest = dest_dir / f"c_{i:03d}.mp4"
        clip = clips[i] if i < len(clips) else None
        kind = clip.kind if clip is not None else "story"
        nxt = clips[i + 1] if clip is not None and i + 1 < len(clips) else None
        style = clip_join_style(clip, nxt) if clip is not None else "snap"
        if on_progress:
            on_progress(f"стиль {i + 1}/{len(paths)} {kind}")
        if style == "hook":
            out.append(src)
            continue
        if style == "skip":
            head_dip = bool(clip and (clip.edge_debug or {}).get("join") == "skip")
            tail_dip = bool(nxt and (nxt.edge_debug or {}).get("join") == "skip")
            if SKIP_DIP_WASH:
                _snap_edges(ffmpeg, src, dest, head=False, canvas=canvas)
            else:
                _skip_dip_edges(
                    ffmpeg,
                    src,
                    dest,
                    head_dip=head_dip,
                    tail_dip=tail_dip,
                    canvas=canvas,
                )
        else:
            _snap_edges(ffmpeg, src, dest, head=True, canvas=canvas)
        if dest.exists() and dest.stat().st_size > 1000:
            out.append(dest)
            continue
        out.append(src)
    return out


def _snap_edges(
    ffmpeg: str,
    src: Path,
    dest: Path,
    *,
    head: bool,
    canvas: tuple[int, int] = (1920, 1080),
) -> None:
    """Scale-in 0.90→1.00 over a blurred copy (no crop). RGB split on the last frames."""
    try:
        dur = _probe_duration(src)
    except Exception:
        dur = 1.0
    if dur < 0.45:
        if dest.exists():
            dest.unlink()
        return
    head_n = SNAP_HEAD_FRAMES if head else 0
    start = SNAP_HEAD_SCALE if head else 1.0
    grow = 1.0 - start
    tail_t = max(0.0, dur - SNAP_TAIL_SEC)
    # min() commas must be escaped in ffmpeg expressions.
    scale_expr = (
        f"w='iw*min(1\\,{start:.3f}+{grow:.3f}*n/{max(1, head_n)})':"
        f"h='ih*min(1\\,{start:.3f}+{grow:.3f}*n/{max(1, head_n)})'"
        if head_n
        else "w=iw:h=ih"
    )
    w, h = canvas
    fit = (
        f"fps=30,scale={w}:{h}:force_original_aspect_ratio=decrease,"
        f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1"
    )
    graph = (
        f"[0:v]{fit},split[orig][blur];"
        "[blur]boxblur=18:5[bg];"
        f"[orig]scale={scale_expr}:eval=frame[fg];"
        "[bg][fg]overlay=(W-w)/2:(H-h)/2,"
        f"format=rgba,rgbashift=rh=8:bh=-8:enable='gte(t,{tail_t:.3f})',"
        "format=yuv420p[v]"
    )
    plain = (
        f"[0:v]{fit},split[orig][blur];"
        "[blur]boxblur=18:5[bg];"
        f"[orig]scale={scale_expr}:eval=frame[fg];"
        "[bg][fg]overlay=(W-w)/2:(H-h)/2,format=yuv420p[v]"
    )
    if dest.exists():
        dest.unlink()
    for fc in (graph, plain):
        proc = run_cmd(
            [
                ffmpeg,
                "-y",
                "-i",
                str(src),
                "-filter_complex",
                fc,
                "-map",
                "[v]",
                "-map",
                "0:a?",
                *ffmpeg_vencode(),
                "-shortest",
                str(dest),
            ],
            capture=True,
            check=False,
        )
        if proc.returncode == 0 and dest.exists() and dest.stat().st_size > 1000:
            return
        if dest.exists():
            dest.unlink()


def _skip_dip_edges(
    ffmpeg: str,
    src: Path,
    dest: Path,
    *,
    head_dip: bool,
    tail_dip: bool,
    canvas: tuple[int, int] = (1920, 1080),
) -> None:
    """Time-skip seam: fade through black, no SNAP_HEAD scale-in."""
    try:
        dur = _probe_duration(src)
    except Exception:
        dur = 1.0
    if dur < 0.45:
        if dest.exists():
            dest.unlink()
        return
    w, h = canvas
    vf = vf_fit(w, h)
    dip = min(SKIP_DIP_SEC, max(0.08, dur / 3.0))
    if head_dip:
        vf += f",fade=t=in:st=0:d={dip:.3f}:color=black"
    if tail_dip:
        st = max(0.0, dur - dip)
        vf += f",fade=t=out:st={st:.3f}:d={dip:.3f}:color=black"
    if dest.exists():
        dest.unlink()
    proc = run_cmd(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-vf",
            vf,
            "-af",
            "anull",
            *ffmpeg_vencode(),
            "-shortest",
            str(dest),
        ],
        capture=True,
        check=False,
    )
    if proc.returncode == 0 and dest.exists() and dest.stat().st_size > 1000:
        return
    if dest.exists():
        dest.unlink()
    run_cmd(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-vf",
            vf,
            *ffmpeg_vencode(),
            "-shortest",
            str(dest),
        ],
        capture=True,
        check=False,
    )


def _bridge_insert_index(clips: list[HighlightClip]) -> int | None:
    last_hook: int | None = None
    first_greet: int | None = None
    for i, clip in enumerate(clips):
        if clip.kind == "hook":
            last_hook = i
        elif clip.kind == "greeting" and first_greet is None:
            first_greet = i
    if last_hook is None or first_greet is None:
        return None
    if first_greet != last_hook + 1:
        return None
    return first_greet


def _render_bridge(
    ffmpeg: str,
    *,
    hook_src: Path,
    greet_src: Path,
    dest: Path,
    work: Path,
    canvas: tuple[int, int] = (1920, 1080),
) -> Path | None:
    """~1.2s hook→greeting: scale-in + RGB + xfade zoomin (no crop) + whoosh. Extra clip."""
    hook_jpg = work / "bridge_hook.jpg"
    greet_jpg = work / "bridge_greet.jpg"
    try:
        hook_dur = _probe_duration(hook_src)
    except Exception:
        hook_dur = 1.0
    try:
        extract_frame(hook_src, hook_jpg, max(0.05, hook_dur - 0.08))
        extract_frame(greet_src, greet_jpg, 0.12)
    except Exception:
        return None
    if not hook_jpg.exists() or not greet_jpg.exists():
        return None

    hook_vid = work / "bridge_hook.mp4"
    greet_vid = work / "bridge_greet.mp4"
    xfade_vid = work / "bridge_xfade.mp4"
    black_vid = work / "bridge_black.mp4"
    whoosh = work / "bridge_whoosh.wav"
    start = SNAP_HEAD_SCALE
    grow = 1.0 - start
    head_n = 18
    scale_expr = (
        f"w='iw*min(1\\,{start:.3f}+{grow:.3f}*n/{head_n})':"
        f"h='ih*min(1\\,{start:.3f}+{grow:.3f}*n/{head_n})'"
    )
    w, h = canvas
    pad = (
        f"fps=30,scale={w}:{h}:force_original_aspect_ratio=decrease,"
        f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1"
    )
    graphs = (
        (
            f"[0:v]{pad},split[orig][blur];"
            "[blur]boxblur=18:5[bg];"
            f"[orig]scale={scale_expr}:eval=frame[fg];"
            "[bg][fg]overlay=(W-w)/2:(H-h)/2,"
            "format=rgba,rgbashift=rh=10:bh=-10,format=yuv420p[v]"
        ),
        (
            f"[0:v]{pad},split[orig][blur];"
            "[blur]boxblur=18:5[bg];"
            f"[orig]scale={scale_expr}:eval=frame[fg];"
            "[bg][fg]overlay=(W-w)/2:(H-h)/2,format=yuv420p[v]"
        ),
        f"[0:v]{pad},format=yuv420p[v]",
    )
    hook_ok = False
    for fc in graphs:
        if hook_vid.exists():
            hook_vid.unlink()
        proc = run_cmd(
            [
                ffmpeg,
                "-y",
                "-loop",
                "1",
                "-framerate",
                "30",
                "-i",
                str(hook_jpg),
                "-filter_complex",
                fc,
                "-map",
                "[v]",
                "-t",
                "0.70",
                "-an",
                *ffmpeg_vencode(audio=False),
                str(hook_vid),
            ],
            capture=True,
            check=False,
        )
        if proc.returncode == 0 and hook_vid.exists() and hook_vid.stat().st_size > 1000:
            hook_ok = True
            break
    if not hook_ok:
        return None
    run_cmd(
        [
            ffmpeg,
            "-y",
            "-loop",
            "1",
            "-framerate",
            "30",
            "-i",
            str(greet_jpg),
            "-vf",
            vf_fit(w, h, extra=",format=yuv420p"),
            "-t",
            "0.75",
            "-an",
            *ffmpeg_vencode(audio=False),
            str(greet_vid),
        ],
        capture=True,
        check=False,
    )
    if not greet_vid.exists() or greet_vid.stat().st_size < 1000:
        return None
    if xfade_vid.exists():
        xfade_vid.unlink()
    xfade = run_cmd(
        [
            ffmpeg,
            "-y",
            "-i",
            str(hook_vid),
            "-i",
            str(greet_vid),
            "-filter_complex",
            "[0:v][1:v]xfade=transition=zoomin:duration=0.35:offset=0.35,format=yuv420p[v]",
            "-map",
            "[v]",
            "-an",
            *ffmpeg_vencode(audio=False),
            str(xfade_vid),
        ],
        capture=True,
        check=False,
    )
    vis = xfade_vid if xfade.returncode == 0 and xfade_vid.exists() and xfade_vid.stat().st_size > 1000 else hook_vid
    run_cmd(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=0x0e0806:s={w}x{h}:d=0.10:r=30",
            *ffmpeg_vencode(audio=False),
            str(black_vid),
        ],
        capture=True,
        check=False,
    )
    lst = work / "bridge_concat.txt"
    lines = [f"file '{vis.resolve().as_posix()}'"]
    if black_vid.exists() and black_vid.stat().st_size > 500:
        lines.append(f"file '{black_vid.resolve().as_posix()}'")
    lst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _bridge_whoosh(whoosh, BRIDGE_SEC)
    if dest.exists():
        dest.unlink()
    audio_in = ["-i", str(whoosh)] if whoosh.exists() else []
    map_a = ["-map", "0:v:0", "-map", "1:a:0", "-shortest"] if whoosh.exists() else ["-an"]
    proc = run_cmd(
        [
            ffmpeg,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(lst),
            *audio_in,
            *map_a,
            *ffmpeg_vencode(audio=bool(whoosh.exists())),
            "-t",
            f"{BRIDGE_SEC:.3f}",
            str(dest),
        ],
        capture=True,
        check=False,
    )
    if proc.returncode != 0 or not dest.exists() or dest.stat().st_size < 1000:
        if dest.exists():
            dest.unlink()
        return None
    return dest


def _bridge_whoosh(dest: Path, duration: float) -> Path | None:
    try:
        import math
        import wave

        import numpy as np
    except Exception:
        return None
    sr = 48000
    n = max(1, int(sr * duration))
    t = np.arange(n, dtype=np.float32) / sr
    rng = np.random.default_rng(3)
    noise = rng.standard_normal(n).astype(np.float32)
    env = np.clip(t / 0.12, 0.0, 1.0) * np.exp(-((t - 0.38).clip(min=0) * 7.5))
    sweep = np.sin(2 * math.pi * (160.0 + 2400.0 * t) * t).astype(np.float32) * 0.18
    audio = (noise * 0.32 + sweep) * env
    peak = float(np.max(np.abs(audio))) or 1.0
    pcm = (audio / peak * 0.72 * 32767.0).clip(-32767, 32767).astype(np.int16)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dest), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sr)
        fh.writeframes(pcm.tobytes())
    return dest if dest.exists() else None


def _cut_normalize(
    ffmpeg: str,
    *,
    src: Path,
    dest: Path,
    ss: float,
    duration: float,
    height: int,
) -> None:
    """Seek then transcode. `-ss` before `-i` + encode is fast and timestamp-accurate.

    Do not `-c copy`: that starts at the previous keyframe and `_cut_normalize`
    would then skip a wrong 3s pad.
    """
    w, h = canvas_size(height)
    vf = vf_fit(w, h)
    run_cmd(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{max(0.0, ss):.3f}",
            "-i",
            str(src),
            "-t",
            f"{max(0.4, duration):.3f}",
            "-vf",
            vf,
            "-af",
            "aresample=48000",
            *ffmpeg_vencode(),
            str(dest),
        ],
        capture=True,
    )


def _clip_for_part(
    part_i: int,
    clips: list[HighlightClip],
    *,
    bridge_at: int | None,
    n_parts: int,
) -> HighlightClip | None:
    """Map concat part index (intro=0, then body, optional credits) to a highlight clip."""
    if part_i <= 0:
        return None
    body_i = part_i - 1
    if bridge_at is not None:
        if body_i == bridge_at:
            return None
        if body_i > bridge_at:
            body_i -= 1
    if 0 <= body_i < len(clips):
        return clips[body_i]
    return None


def _fade_durs_for_clip(
    clip: HighlightClip | None,
    next_clip: HighlightClip | None,
    *,
    skip_in: bool,
) -> tuple[float, float]:
    click = 0.04
    if skip_in or clip is None:
        fade_in = 0.0
    elif clip.kind == "hook":
        fade_in = 0.0
    else:
        fade_in = float((clip.edge_debug or {}).get("fade_in") or click)
        if (clip.edge_debug or {}).get("join") == "skip":
            fade_in = min(fade_in, SKIP_AFADE_SEC)
    if clip is None:
        fade_out = 0.02 if skip_in else AUDIO_XFADE
    elif clip.kind == "hook":
        fade_out = AUDIO_XFADE
    else:
        fade_out = float((clip.edge_debug or {}).get("fade_out") or click)
        if next_clip is not None and (next_clip.edge_debug or {}).get("join") == "skip":
            fade_out = min(max(fade_out, click), SKIP_AFADE_SEC)
    return fade_in, fade_out


def _apply_audio_edges(
    ffmpeg: str,
    parts: list[Path],
    dest_dir: Path,
    *,
    skip_fade_in: set[int] | None = None,
    on_progress: ProgressCb = None,
    canvas: tuple[int, int] = (1920, 1080),
    highlight_clips: list[HighlightClip] | None = None,
    bridge_at: int | None = None,
) -> list[Path]:
    """Hard cut video; audio fade from clip edges (1s silence / mid-gap / skip)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    skip_in = skip_fade_in or set()
    last_i = len(parts) - 1
    hl = highlight_clips or []
    out_paths: list[Path] = []
    cw, ch = canvas
    for i, src in enumerate(parts):
        if on_progress:
            on_progress(f"fade {i + 1}/{len(parts)}")
        dest = dest_dir / f"p_{i:03d}.mp4"
        dur = _probe_duration(src)
        clip = _clip_for_part(i, hl, bridge_at=bridge_at, n_parts=len(parts))
        nxt = _clip_for_part(i + 1, hl, bridge_at=bridge_at, n_parts=len(parts))
        fade_in, fade_out = _fade_durs_for_clip(
            clip, nxt, skip_in=(i in skip_in)
        )
        fade_in = min(fade_in, max(0.0, dur / 3.0))
        fade_out = min(fade_out, max(0.02, dur / 3.0))
        vf = vf_fit(cw, ch)
        af_parts: list[str] = []
        if i == last_i and dur > 0.4:
            fade_d = min(float(END_FADE_SEC), max(0.5, dur - 0.2))
            fade_st = max(0.0, dur - fade_d)
            vf += f",fade=t=out:st={fade_st:.3f}:d={fade_d:.3f}"
            if fade_in > 0.01:
                af_parts.append(f"afade=t=in:st=0:d={fade_in:.3f}")
            af_parts.append(f"afade=t=out:st={fade_st:.3f}:d={fade_d:.3f}")
        else:
            if fade_in > 0.01:
                af_parts.append(f"afade=t=in:st=0:d={fade_in:.3f}")
            click = fade_out if fade_out > 0.01 else 0.02
            fade_out_st = max(0.02, dur - click)
            af_parts.append(f"afade=t=out:st={fade_out_st:.3f}:d={click:.3f}")
        af = ",".join(af_parts) if af_parts else "anull"
        run_cmd(
            [
                ffmpeg,
                "-y",
                "-i",
                str(src),
                "-vf",
                vf,
                "-af",
                af,
                *ffmpeg_vencode(),
                str(dest),
            ],
            capture=True,
        )
        out_paths.append(dest)
    return out_paths


def _audio_filter(mode: Mode) -> str:
    if mode == "stories":
        return "loudnorm=I=-16:TP=-1.5:LRA=11"
    return "acompressor=threshold=-18dB:ratio=3:attack=20:release=250,loudnorm=I=-16:TP=-1.5:LRA=11"


def intro_duration(sound: Path | None = None) -> float:
    path = find_intro_sound(sound)
    if path is None:
        return 0.0
    try:
        return _probe_duration(path)
    except Exception:
        return 0.0


def bridge_duration(clips: list[HighlightClip] | None) -> float:
    return BRIDGE_SEC if _bridge_insert_index(clips or []) is not None else 0.0


def _probe_duration(path: Path) -> float:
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


def _require_intro(
    ffmpeg: str,
    *,
    clips: list[Path],
    highlight_clips: list[HighlightClip],
    meta: HighlightMeta,
    intro_sound: Path | None,
    work: Path,
    canvas: tuple[int, int] = (1920, 1080),
) -> Path:
    audio = find_intro_sound(intro_sound)
    if audio is None:
        raise RuntimeError(
            f"Нет стинга заставки. Положите mp3 в {INTRO_SOUND} или укажите --intro-sound."
        )
    dest = work / "intro.mp4"
    made = _render_intro(
        ffmpeg,
        clips=clips,
        highlight_clips=highlight_clips,
        meta=meta,
        audio=audio,
        dest=dest,
        work=work,
        canvas=canvas,
    )
    if made is None:
        log = work / "intro_ffmpeg.log"
        hint = f" Лог: {log}" if log.exists() else ""
        raise RuntimeError(f"Не удалось собрать заставку intro.mp4.{hint}")
    return made


def mux_intro_ahead(intro: Path, body: Path, dest: Path) -> Path:
    """Prepend intro: copy video, concatenate audio with a filter (never mixed -c copy)."""
    import subprocess

    ffmpeg = which_ffmpeg()
    dest.parent.mkdir(parents=True, exist_ok=True)
    work_dir = intro.parent
    lst = work_dir / "_intro_concat.txt"
    logf = work_dir / "_intro_mux.log"
    video = work_dir / "_intro_video.mp4"
    audio = work_dir / "_intro_audio.m4a"
    tmp = work_dir / (dest.stem + ".__intro.tmp.mp4")
    lst.write_text(
        f"file '{intro.resolve().as_posix()}'\nfile '{body.resolve().as_posix()}'\n",
        encoding="utf-8",
    )
    for p in (video, audio, tmp):
        if p.exists():
            p.unlink()
    if logf.exists():
        logf.unlink()

    def _run(args: list[str]) -> int:
        with logf.open("a", encoding="utf-8", errors="replace") as fh:
            fh.write("\n$ " + " ".join(args) + "\n")
            proc = subprocess.run(
                args,
                stdout=fh,
                stderr=subprocess.STDOUT,
                check=False,
            )
        return proc.returncode

    code_v = _run(
        [
            ffmpeg,
            "-y",
            "-fflags",
            "+genpts",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(lst),
            "-c:v",
            "copy",
            "-an",
            str(video),
        ]
    )
    code_a = _run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(intro),
            "-i",
            str(body),
            "-filter_complex",
            "[0:a]aformat=sample_rates=48000:channel_layouts=stereo[a0];"
            "[1:a]aformat=sample_rates=48000:channel_layouts=stereo[a1];"
            "[a0][a1]concat=n=2:v=0:a=1[a]",
            "-map",
            "[a]",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(audio),
        ]
    )
    code = _run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(video),
            "-i",
            str(audio),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-shortest",
            "-movflags",
            "+faststart",
            str(tmp),
        ]
    )
    ok = code_v == 0 and code_a == 0 and code == 0 and tmp.exists() and tmp.stat().st_size > 1000
    if not ok:
        if tmp.exists():
            tmp.unlink()
        code = _run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(intro),
                "-i",
                str(body),
                "-filter_complex",
                "[0:v]fps=30,format=yuv420p,setsar=1[v0];"
                "[1:v]fps=30,format=yuv420p,setsar=1[v1];"
                "[0:a]aformat=sample_rates=48000:channel_layouts=stereo[a0];"
                "[1:a]aformat=sample_rates=48000:channel_layouts=stereo[a1];"
                "[v0][a0][v1][a1]concat=n=2:v=1:a=1[v][a]",
                "-map",
                "[v]",
                "-map",
                "[a]",
                *ffmpeg_vencode(movflags=True),
                str(tmp),
            ]
        )
    for p in (video, audio, lst):
        if p.exists():
            p.unlink()
    if code != 0 or not tmp.exists() or tmp.stat().st_size < 1000:
        tail = logf.read_text(encoding="utf-8", errors="replace")[-1500:] if logf.exists() else ""
        raise RuntimeError("Не удалось вклеить заставку в highlight.mp4: " + tail)
    if dest.exists() and dest.resolve() != tmp.resolve():
        dest.unlink()
    tmp.replace(dest)
    return dest


def _render_intro(
    ffmpeg: str,
    *,
    clips: list[Path],
    highlight_clips: list[HighlightClip],
    meta: HighlightMeta,
    audio: Path,
    dest: Path,
    work: Path,
    canvas: tuple[int, int] = (1920, 1080),
) -> Path | None:
    """Full-frame still. Rumble zooms into webcam, hush holds, Steve hit pulls back. No fade-in."""
    try:
        duration = _probe_duration(audio)
    except Exception:
        return None
    if duration < 0.4:
        return None
    cw, ch = canvas
    still = work / "intro_still.jpg"
    src_jpg = work / "intro_src.jpg"
    if not _extract_intro_source(clips, highlight_clips, meta, src_jpg):
        Image.new("RGB", canvas, (14, 8, 6)).save(src_jpg, "JPEG", quality=90)
    try:
        still_path, cam_box = intro_still(src_jpg, still, size=canvas)
    except Exception:
        return None
    if not still_path.exists() or still_path.stat().st_size < 1000:
        return None

    fps = 30
    n = max(1, int(round(duration * fps)))
    hit = _audio_hit_time(audio, duration, work)
    rumble_n = min(int(round(INTRO_RUMBLE_SEC * fps)), max(1, n - 3))
    hush_n = min(int(round(INTRO_HUSH_SEC * fps)), max(1, n - rumble_n - 2))
    hit_n = min(n - 2, max(rumble_n + hush_n, int(round(hit * fps))))

    img = Image.open(still_path).convert("RGB").resize(canvas, Image.Resampling.LANCZOS)
    w, h = img.size
    wide = (0.0, 0.0, float(w), float(h))
    cam = _intro_end_box(w, h, cam_box)
    frames_dir = work / "intro_frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir, ignore_errors=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        t = _intro_zoom_progress(i, rumble_n, hit_n, n)
        _crop_window_frame(img, _lerp_box(wide, cam, t)).save(
            frames_dir / f"{i:04d}.jpg", "JPEG", quality=92
        )

    if dest.exists():
        dest.unlink()
    proc = run_cmd(
        [
            ffmpeg,
            "-y",
            "-framerate",
            str(fps),
            "-i",
            (frames_dir / "%04d.jpg").as_posix(),
            "-i",
            str(audio),
            "-vf",
            vf_fit(cw, ch, extra=",format=yuv420p"),
            *ffmpeg_vencode(),
            "-shortest",
            "-t",
            f"{duration:.3f}",
            str(dest),
        ],
        capture=True,
        check=False,
    )
    shutil.rmtree(frames_dir, ignore_errors=True)
    if proc.returncode != 0 or not dest.exists() or dest.stat().st_size < 1000:
        (work / "intro_ffmpeg.log").write_text(
            (proc.stderr or proc.stdout or "")[-4000:],
            encoding="utf-8",
            errors="replace",
        )
        if dest.exists():
            dest.unlink()
        return None
    return dest


def _extract_intro_source(
    clips: list[Path],
    highlight_clips: list[HighlightClip],
    meta: HighlightMeta,
    dest: Path,
) -> bool:
    picked = pick_thumb_from_clips(meta, highlight_clips, clips) if highlight_clips else None
    if picked:
        src, local = picked
        try:
            extract_frame(src, dest, local)
            return dest.exists() and dest.stat().st_size >= 1000
        except Exception:
            pass
    for src in clips:
        if not src.exists() or src.stat().st_size < 1000:
            continue
        try:
            extract_frame(src, dest, 0.5)
            if dest.exists() and dest.stat().st_size >= 1000:
                return True
        except Exception:
            continue
    return False


def _intro_zoom_progress(i: int, rumble_n: int, hit_n: int, n: int) -> float:
    """1 = webcam. Rumble 0→1, hush holds, Steve hit 1→0 back to the full stream."""
    if i < rumble_n:
        span = max(1, rumble_n - 1)
        return min(1.0, i / span)
    if i < hit_n:
        return 1.0
    span = max(1, n - 1 - hit_n)
    return max(0.0, 1.0 - (i - hit_n) / span)


def _intro_end_box(
    w: int, h: int, cam: tuple[int, int, int, int] | None
) -> tuple[float, float, float, float]:
    if cam is None:
        z = max(1.01, float(INTRO_ZOOM))
        cw, ch = w / z, h / z
        left = (w - cw) / 2.0
        top = (h - ch) / 2.0
        return (left, top, left + cw, top + ch)
    l, t, r, b = cam
    bw = max(2.0, float(r - l))
    bh = max(2.0, float(b - t))
    aspect = w / max(1.0, float(h))
    if bw / bh < aspect:
        nw, nh = bh * aspect, bh
    else:
        nw, nh = bw, bw / aspect
    nw = min(nw, float(w))
    nh = min(nh, float(h))
    cx, cy = (l + r) / 2.0, (t + b) / 2.0
    left = max(0.0, min(cx - nw / 2.0, w - nw))
    top = max(0.0, min(cy - nh / 2.0, h - nh))
    return (left, top, left + nw, top + nh)


def _lerp_box(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    t: float,
) -> tuple[float, float, float, float]:
    t = min(1.0, max(0.0, t))
    te = t * t * (3.0 - 2.0 * t)
    return (
        a[0] + (b[0] - a[0]) * te,
        a[1] + (b[1] - a[1]) * te,
        a[2] + (b[2] - a[2]) * te,
        a[3] + (b[3] - a[3]) * te,
    )


def _crop_window_frame(
    img: Image.Image, box: tuple[float, float, float, float]
) -> Image.Image:
    w, h = img.size
    l, t, r, b = box
    left = int(round(max(0.0, min(l, w - 2))))
    top = int(round(max(0.0, min(t, h - 2))))
    right = int(round(max(left + 2, min(r, w))))
    bottom = int(round(max(top + 2, min(b, h))))
    cw = (right - left) - ((right - left) % 2)
    ch = (bottom - top) - ((bottom - top) % 2)
    if cw < 2 or ch < 2:
        return img
    return img.crop((left, top, left + cw, top + ch)).resize((w, h), Image.Resampling.LANCZOS)


def _audio_hit_time(audio: Path, duration: float, work: Path) -> float:
    """Loudness peak in the second half of the mp3; fallback ~2.0s."""
    fallback = min(INTRO_HIT_FALLBACK, max(0.8, duration * 0.75))
    pcm = work / "intro_peak.f32"
    proc = run_cmd(
        [
            which_ffmpeg(),
            "-y",
            "-i",
            str(audio),
            "-ac",
            "1",
            "-ar",
            "8000",
            "-f",
            "f32le",
            str(pcm),
        ],
        capture=True,
        check=False,
    )
    try:
        if proc.returncode != 0 or not pcm.exists() or pcm.stat().st_size < 64:
            return fallback
        data = pcm.read_bytes()
        samples = array.array("f")
        samples.frombytes(data[: len(data) - (len(data) % 4)])
        n = len(samples)
        if n < 800:
            return fallback
        sr = 8000
        start = n // 2
        win = max(80, sr // 20)
        best_i = start
        best_e = -1.0
        step = max(1, win // 2)
        for i in range(start, n - win, step):
            chunk = samples[i : i + win]
            energy = 0.0
            for s in chunk:
                energy += s * s
            if energy > best_e:
                best_e = energy
                best_i = i
        if best_e <= 0:
            return fallback
        return min(duration - 0.05, max(duration * 0.5, best_i / sr))
    except Exception:
        return fallback
    finally:
        if pcm.exists():
            pcm.unlink()

