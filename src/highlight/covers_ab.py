from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Callable

from highlight.cover import extract_frame, render_cover, underground_grade
from highlight.models import Mode
from highlight.splash import render_splash
from PIL import Image

ProgressCb = Callable[[str], None] | None


def generate_cover_variants(
    highlight_dir: Path,
    *,
    on_progress: ProgressCb = None,
) -> list[Path]:
    """Generate alternate thumbnails for Studio A/B (Test & Compare).

    Writes into highlight_dir/covers_ab/ plus a short how-to.txt.
    """
    highlight_dir = highlight_dir.resolve()
    if not highlight_dir.is_dir():
        raise RuntimeError(f"Нет папки: {highlight_dir}")

    mode, lines = _load_cover_meta(highlight_dir)
    frame = _ensure_frame(highlight_dir, on_progress=on_progress)
    out_dir = highlight_dir / "covers_ab"
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[Path] = []
    baseline = highlight_dir / "cover.jpg"
    if baseline.is_file():
        dest = out_dir / "A_baseline.jpg"
        shutil.copy2(baseline, dest)
        results.append(dest)
        if on_progress:
            on_progress("A: текущая cover.jpg")

    dest_b = out_dir / "B_grade_text.jpg"
    if on_progress:
        on_progress("B: грейд + текст (без SDXL)")
    render_cover(frame, dest_b, mode=mode, lines=lines)
    results.append(dest_b)

    dest_c = out_dir / "C_splash_strong.jpg"
    if on_progress:
        on_progress("C: SDXL сильнее + лицо")
    try:
        render_splash(
            frame,
            dest_c,
            mode=mode,
            lines=lines,
            work=out_dir / "_work_c",
            strength=0.72,
            face_height_ratio=0.72,
        )
        results.append(dest_c)
    except Exception as exc:
        if on_progress:
            on_progress(f"C пропуск: {exc}")

    dest_d = out_dir / "D_big_face.jpg"
    if on_progress:
        on_progress("D: крупное лицо + мягкий SDXL")
    try:
        render_splash(
            frame,
            dest_d,
            mode=mode,
            lines=lines,
            work=out_dir / "_work_d",
            strength=0.45,
            face_height_ratio=0.88,
        )
        results.append(dest_d)
    except Exception as exc:
        if on_progress:
            on_progress(f"D пропуск: {exc}")

    alt_lines = _alt_lines(lines)
    dest_e = out_dir / "E_alt_text.jpg"
    if on_progress:
        on_progress(f"E: грейд + другой текст ({alt_lines})")
    render_cover(frame, dest_e, mode="hype", lines=alt_lines)
    results.append(dest_e)

    dest_f = out_dir / "F_no_text.jpg"
    if on_progress:
        on_progress("F: картинка без текста")
    try:
        render_splash(
            frame,
            dest_f,
            mode=mode,
            lines=lines,
            work=out_dir / "_work_f",
            strength=0.55,
            no_text=True,
        )
        results.append(dest_f)
    except Exception:
        img = underground_grade(Image.open(frame).convert("RGB"))
        img.save(dest_f, "JPEG", quality=92)
        results.append(dest_f)

    how = out_dir / "how_to_ab.txt"
    how.write_text(
        "A/B обложки для YouTube Studio\n"
        "==============================\n\n"
        "1. Studio → ролик → Details → Thumbnail → Test & Compare (если есть)\n"
        "   или просто смените обложку вручную на вариант с лучшим CTR.\n"
        "2. Варианты:\n"
        "   A_baseline     — то, что уже в cover.jpg\n"
        "   B_grade_text   — грейд кадра + текст, без SDXL\n"
        "   C_splash_strong— SDXL сильнее стилизует фон\n"
        "   D_big_face     — лицо крупнее\n"
        "   E_alt_text     — другой текст / hype-регистр\n"
        "   F_no_text      — без текста (проверить, нужен ли текст вообще)\n"
        "3. Смотрите CTR 24–72 ч. Победителя можно залить:\n"
        "   highlight translate VIDEO_ID --cover path\\to\\winner.jpg\n",
        encoding="utf-8",
    )
    if on_progress:
        on_progress(f"готово: {len(results)} файлов в {out_dir}")
    return results


def _load_cover_meta(highlight_dir: Path) -> tuple[Mode, list[str]]:
    plan = highlight_dir / "highlight.json"
    mode: Mode = "mix"
    lines = ["ну да", "хайлайт"]
    if plan.is_file():
        try:
            raw = json.loads(plan.read_text(encoding="utf-8"))
            m = str(raw.get("mode") or "mix")
            if m in {"mix", "hype", "stories"}:
                mode = m  # type: ignore[assignment]
            cl = [str(x).strip() for x in (raw.get("cover_lines") or []) if str(x).strip()]
            if cl:
                lines = (cl + ["хайлайт", "стрим"])[:2]
        except Exception:
            pass
    return mode, lines


def _alt_lines(lines: list[str]) -> list[str]:
    if not lines:
        return ["ОР НА СТРИМЕ", "СМОТРИ"]
    a = lines[0].strip().upper()
    b = (lines[1].strip().upper() if len(lines) > 1 else "СМОТРИ ДО КОНЦА")
    if len(a) > 28:
        a = a[:27] + "…"
    if len(b) > 28:
        b = b[:27] + "…"
    return [a, b]


def _ensure_frame(highlight_dir: Path, *, on_progress: ProgressCb = None) -> Path:
    frame = highlight_dir / "thumb_frame.jpg"
    if frame.is_file() and frame.stat().st_size > 2000:
        return frame
    for name in ("highlight.1080p.mp4", "highlight.mp4", "highlight.240p.mp4"):
        video = highlight_dir / name
        if video.is_file():
            if on_progress:
                on_progress(f"кадр из {name}")
            extract_frame(video, frame, 12.0)
            if frame.is_file() and frame.stat().st_size > 2000:
                return frame
    raise RuntimeError(
        f"Нет thumb_frame.jpg и highlight*.mp4 в {highlight_dir}. "
        "Сначала соберите хайлайт."
    )
