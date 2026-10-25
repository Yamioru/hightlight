from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from PIL import Image, ImageDraw

from highlight.config import write_json
from highlight.cover import extract_frame
from highlight.youtube import is_valid_video

ProgressCb = Callable[[str], None] | None

BOX_NAME = "webcam_box.json"
Box = tuple[int, int, int, int]


def box_file(highlight_dir: Path) -> Path:
    return highlight_dir / BOX_NAME


def load_manual_webcam_box(
    highlight_dir: Path, size: tuple[int, int]
) -> Box | None:
    """Normalized user box → pixels for this frame/clip size."""
    for path in (box_file(highlight_dir), highlight_dir / "short" / BOX_NAME):
        if not path.is_file():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(raw, dict):
            continue
        norm = raw.get("norm")
        if not isinstance(norm, list) or len(norm) != 4:
            continue
        w, h = size
        l = int(round(float(norm[0]) * w))
        t = int(round(float(norm[1]) * h))
        r = int(round(float(norm[2]) * w))
        b = int(round(float(norm[3]) * h))
        if r - l < 20 or b - t < 20:
            continue
        return (
            max(0, min(l, w - 4)),
            max(0, min(t, h - 4)),
            max(l + 4, min(r, w)),
            max(t + 4, min(b, h)),
        )
    return None


def save_manual_webcam_box(
    highlight_dir: Path, box: Box, size: tuple[int, int]
) -> Path:
    w, h = size
    l, t, r, b = box
    dest = box_file(highlight_dir)
    write_json(
        dest,
        {
            "manual": True,
            "norm": [l / w, t / h, r / w, b / h],
            "pixels": [l, t, r, b],
            "size": [w, h],
        },
    )
    preview = highlight_dir / "webcam_box_preview.jpg"
    try:
        src = highlight_dir / "_webcam_pick.jpg"
        if src.is_file():
            img = Image.open(src).convert("RGB")
            if img.size != (w, h):
                img = img.resize((w, h), Image.Resampling.LANCZOS)
            draw = ImageDraw.Draw(img)
            draw.rectangle([l, t, r, b], outline=(80, 220, 120), width=5)
            img.save(preview, "JPEG", quality=90)
    except Exception:
        pass
    return dest


def ensure_pick_frame(highlight_dir: Path) -> Path:
    """Still JPEG for the webcam picker (CLI window or browser canvas)."""
    return _prepare_pick_frame(highlight_dir)


def load_norm_webcam_box(highlight_dir: Path) -> list[float] | None:
    path = box_file(highlight_dir)
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    norm = raw.get("norm") if isinstance(raw, dict) else None
    if not isinstance(norm, list) or len(norm) != 4:
        return None
    return [float(x) for x in norm]


def save_norm_webcam_box(highlight_dir: Path, norm: list[float]) -> Path:
    """Save a 0..1 box from the browser picker; same file as the CLI."""
    if len(norm) != 4:
        raise RuntimeError("Нужны 4 числа norm (left, top, right, bottom).")
    frame = ensure_pick_frame(highlight_dir)
    img = Image.open(frame).convert("RGB")
    w, h = img.size
    l, t, r, b = (float(x) for x in norm)
    l, r = max(0.0, min(l, r)), min(1.0, max(l, r))
    t, b = max(0.0, min(t, b)), min(1.0, max(t, b))
    box: Box = (
        int(round(l * w)),
        int(round(t * h)),
        int(round(r * w)),
        int(round(b * h)),
    )
    if box[2] - box[0] < 24 or box[3] - box[1] < 24:
        raise RuntimeError("Область слишком маленькая.")
    return save_manual_webcam_box(highlight_dir, box, (w, h))


def pick_webcam_interactive(
    highlight_dir: Path,
    *,
    on_progress: ProgressCb = None,
) -> Path:
    """Open a frame; drag a rectangle around the webcam; save webcam_box.json."""
    frame = _prepare_pick_frame(highlight_dir)
    if on_progress:
        on_progress(f"кадр для выделения: {frame.name}")
    img = Image.open(frame).convert("RGB")
    box = _drag_box_window(img)
    if box is None:
        raise RuntimeError("Область не выделена (Esc / окно закрыто).")
    dest = save_manual_webcam_box(highlight_dir, box, img.size)
    if on_progress:
        on_progress(f"сохранил {dest}")
    return dest


def clear_manual_webcam_box(highlight_dir: Path) -> None:
    for path in (box_file(highlight_dir), highlight_dir / "webcam_box_preview.jpg"):
        if path.is_file():
            path.unlink()


def _prepare_pick_frame(highlight_dir: Path) -> Path:
    dest = highlight_dir / "_webcam_pick.jpg"
    dest.parent.mkdir(parents=True, exist_ok=True)
    for video, t in _preview_candidates(highlight_dir):
        try:
            extract_frame(video, dest, t)
            if dest.is_file() and dest.stat().st_size > 2000:
                return dest
        except Exception:
            continue
    still = highlight_dir / "thumb_frame.jpg"
    if still.is_file() and still.stat().st_size > 2000:
        return still
    raise RuntimeError(
        f"Нет кадра для выделения вебки в {highlight_dir}. "
        "Соберите хайлайт или шортс, чтобы появились клипы."
    )


def _preview_candidates(highlight_dir: Path) -> list[tuple[Path, float]]:
    out: list[tuple[Path, float]] = []
    story = highlight_dir / "short" / "clips" / "story.mp4"
    if is_valid_video(story):
        out.append((story, 1.6))
    work = highlight_dir.parent
    media: list[Path] = []
    for folder in sorted(work.glob("media_*"), reverse=True):
        cut = folder / "cut"
        if cut.is_dir():
            media.extend(sorted(cut.glob("clip_*.mp4")))
    if media:
        pick = media[min(len(media) - 1, max(0, len(media) * 2 // 3))]
        out.append((pick, 2.0))
    hl = highlight_dir / "highlight.mp4"
    if is_valid_video(hl):
        out.append((hl, 25.0))
    return out


def _drag_box_window(img: Image.Image) -> Box | None:
    try:
        import tkinter as tk

        from PIL import ImageTk
    except Exception as exc:
        raise RuntimeError(
            "Нет tkinter — не открыть окно выделения. "
            "Поставьте Python с tcl/tk или сохраните webcam_box.json вручную."
        ) from exc

    src_w, src_h = img.size
    max_w, max_h = 1280, 720
    scale = min(max_w / src_w, max_h / src_h, 1.0)
    disp_w, disp_h = max(320, int(src_w * scale)), max(180, int(src_h * scale))
    shown = img.resize((disp_w, disp_h), Image.Resampling.LANCZOS)

    result: dict[str, Box | None] = {"box": None}

    root = tk.Tk()
    root.title("Вебка: зажми мышь и обведи область. Enter — сохранить, Esc — отмена")
    root.resizable(False, False)
    hint = tk.Label(
        root,
        text="Обведи вебку прямоугольником. Enter / кнопка Сохранить. R — сброс.",
        font=("Segoe UI", 11),
    )
    hint.pack(pady=(8, 4))
    canvas = tk.Canvas(root, width=disp_w, height=disp_h, cursor="cross", highlightthickness=0)
    canvas.pack()
    photo = ImageTk.PhotoImage(shown)
    canvas.create_image(0, 0, anchor="nw", image=photo)
    canvas.image = photo  # type: ignore[attr-defined]

    state = {"x0": 0, "y0": 0, "rect": None}

    def to_src(x: int, y: int) -> tuple[int, int]:
        return int(x / scale), int(y / scale)

    def draw_rect(x0: int, y0: int, x1: int, y1: int) -> None:
        if state["rect"] is not None:
            canvas.delete(state["rect"])
        state["rect"] = canvas.create_rectangle(
            x0, y0, x1, y1, outline="#4ade80", width=3
        )

    def on_down(event: tk.Event) -> None:  # type: ignore[name-defined]
        state["x0"], state["y0"] = event.x, event.y
        draw_rect(event.x, event.y, event.x, event.y)

    def on_drag(event: tk.Event) -> None:  # type: ignore[name-defined]
        draw_rect(state["x0"], state["y0"], event.x, event.y)

    def commit() -> None:
        if state["rect"] is None:
            return
        coords = canvas.coords(state["rect"])
        if len(coords) != 4:
            return
        x0, y0, x1, y1 = coords
        sx0, sy0 = to_src(int(min(x0, x1)), int(min(y0, y1)))
        sx1, sy1 = to_src(int(max(x0, x1)), int(max(y0, y1)))
        if sx1 - sx0 < 24 or sy1 - sy0 < 24:
            return
        result["box"] = (
            max(0, sx0),
            max(0, sy0),
            min(src_w, sx1),
            min(src_h, sy1),
        )
        root.destroy()

    def cancel() -> None:
        result["box"] = None
        root.destroy()

    def reset() -> None:
        if state["rect"] is not None:
            canvas.delete(state["rect"])
            state["rect"] = None

    canvas.bind("<ButtonPress-1>", on_down)
    canvas.bind("<B1-Motion>", on_drag)
    canvas.bind("<ButtonRelease-1>", on_drag)
    root.bind("<Return>", lambda _e: commit())
    root.bind("<Escape>", lambda _e: cancel())
    root.bind("r", lambda _e: reset())
    root.bind("R", lambda _e: reset())

    bar = tk.Frame(root)
    bar.pack(fill="x", pady=8)
    tk.Button(bar, text="Сохранить", command=commit, width=14).pack(side="left", padx=12)
    tk.Button(bar, text="Сброс", command=reset, width=10).pack(side="left")
    tk.Button(bar, text="Отмена", command=cancel, width=10).pack(side="right", padx=12)

    root.mainloop()
    return result["box"]
