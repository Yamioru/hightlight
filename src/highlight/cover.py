from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from highlight.config import SHORT_CTA_BAR_ALPHA, SHORT_CTA_DEFAULT, run_cmd, which_ffmpeg
from highlight.models import Mode

COVER_W = 1280
COVER_H = 720


def extract_frame(video: Path, dest: Path, timestamp: float) -> Path:
    ffmpeg = which_ffmpeg()
    dest.parent.mkdir(parents=True, exist_ok=True)
    t = max(0.05, timestamp)
    run_cmd(
        [
            ffmpeg,
            "-y",
            "-ss",
            f"{t:.3f}",
            "-i",
            str(video),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(dest),
        ],
        capture=True,
    )
    if not dest.exists() or dest.stat().st_size < 1000:
        run_cmd(
            [
                ffmpeg,
                "-y",
                "-ss",
                f"{t + 0.5:.3f}",
                "-i",
                str(video),
                "-frames:v",
                "1",
                "-q:v",
                "2",
                str(dest),
            ],
            capture=True,
        )
    return dest


def underground_grade(
    img: Image.Image, size: tuple[int, int] | None = None
) -> Image.Image:
    w, h = size or (COVER_W, COVER_H)
    img = img.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    img = ImageEnhance.Color(img).enhance(0.72)
    img = ImageEnhance.Contrast(img).enhance(1.22)
    img = ImageEnhance.Brightness(img).enhance(0.88)
    img = ImageEnhance.Sharpness(img).enhance(1.15)
    overlay = Image.new("RGB", img.size, (18, 8, 4))
    img = Image.blend(img, overlay, 0.12)
    return _grain(img, amount=22)


def render_cover(
    frame_path: Path,
    dest: Path,
    *,
    mode: Mode,
    lines: list[str],
    size: tuple[int, int] | None = None,
    badge: str | None = None,
) -> Path:
    canvas = size or (COVER_W, COVER_H)
    img = underground_grade(Image.open(frame_path).convert("RGB"), size=canvas)
    overlay_cover_text(img, dest, mode=mode, lines=lines, size=canvas, badge=badge)
    return dest


def hype_cover_lines(lines: list[str] | None) -> list[str]:
    """Style E: uppercase lines for grade+text covers."""
    clean = [str(x).strip() for x in (lines or []) if str(x).strip()]
    if not clean:
        return ["ОР НА СТРИМЕ", "СМОТРИ"]
    a = clean[0].upper()
    b = (clean[1].upper() if len(clean) > 1 else "СМОТРИ ДО КОНЦА")
    if len(a) > 28:
        a = a[:27] + "…"
    if len(b) > 28:
        b = b[:27] + "…"
    return [a, b]


def overlay_cover_text(
    img: Image.Image,
    dest: Path,
    *,
    mode: Mode,
    lines: list[str],
    size: tuple[int, int] | None = None,
    badge: str | None = None,
) -> Path:
    w, h = size or (COVER_W, COVER_H)
    img = img.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    _bottom_gradient(draw, img.size, strength=200)
    big = 86 if h > w else (78 if mode != "stories" else 62)
    if h > w:
        big = 72 if mode == "stories" else 84
    font_big = _font(big, black=True)
    font_badge = _font(26 if h <= w else 32, black=True)
    label = badge if badge is not None else _badge_label(mode)
    _badge(draw, label, font_badge, origin=(48 if h <= w else 56, 40 if h <= w else 64))
    line_gap = 96 if h <= w else 110
    y = h - (70 if h <= w else 90) - line_gap * min(2, len(lines))
    for line in lines[:2]:
        text = line.strip()
        if mode == "hype":
            text = text.upper()
        else:
            text = text.lower()
        _stroked_text(overlay, text, font_big, y=y, width=w)
        y += line_gap
    out = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    out = _grain(out, amount=12)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.save(dest, "JPEG", quality=92)
    return dest


def render_title_card(
    dest: Path,
    *,
    mode: Mode,
    title: str,
    size: tuple[int, int] = (1920, 1080),
) -> Path:
    w, h = size
    img = Image.new("RGB", size, (10, 9, 8))
    img = _grain(img, amount=28)
    overlay = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _font(64 if mode != "stories" else 54, black=True)
    badge_font = _font(28, black=True)
    _badge(draw, _badge_label(mode), badge_font, origin=(80, 80))
    shown = title.lower() if mode != "hype" else title
    wrapped = _wrap(shown, font, w - 240)
    y = h // 2 - 42 * len(wrapped)
    for line in wrapped[:4]:
        _stroked_text(overlay, line, font, y=y, width=w)
        y += 86
    out = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.save(dest, "PNG")
    return dest


def render_short_cta_png(
    dest: Path,
    text: str,
    *,
    place: str = "seam",
    size: tuple[int, int] = (1080, 1920),
    seam_y: int | None = None,
) -> Path:
    """Transparent 9:16 overlay: hook bar starts inside the gameplay area."""
    w, h = size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    raw = " ".join(((text or "").strip() or SHORT_CTA_DEFAULT).split()).upper()
    font_size = 54
    max_text_w = int(w * 0.86)
    font = _font(font_size, black=True)
    lines = _wrap(raw, font, max_text_w)[:2]
    dummy = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    heights: list[int] = []
    widths: list[int] = []
    for line in lines:
        bbox = dummy.textbbox((0, 0), line, font=font)
        widths.append(bbox[2] - bbox[0])
        heights.append(bbox[3] - bbox[1])
    gap = 8
    text_h = sum(heights) + gap * max(0, len(lines) - 1)
    text_w = max(widths) if widths else int(w * 0.7)
    pad_x, pad_y = 36, 22
    bar_w = min(int(w * 0.92), max(int(w * 0.82), text_w + pad_x * 2))
    bar_h = text_h + pad_y * 2
    if (place or "seam").lower() == "low":
        top = h - 300 - bar_h
    else:
        split = seam_y if seam_y is not None else int(h * 0.42)
        # Keep the text completely off the webcam: it sits just below the seam,
        # at the very top of the lower gameplay panel.
        top = split + 16
    top = max(0, min(top, h - bar_h))
    left = (w - bar_w) // 2
    draw.rectangle(
        [left, top, left + bar_w, top + bar_h],
        fill=(0, 0, 0, SHORT_CTA_BAR_ALPHA),
    )
    y = top + pad_y
    for line in lines:
        _bar_text(overlay, line, font, y=y, width=w)
        bbox = dummy.textbbox((0, 0), line, font=font)
        y += (bbox[3] - bbox[1]) + gap
    dest.parent.mkdir(parents=True, exist_ok=True)
    overlay.save(dest, "PNG")
    return dest


def _badge_label(mode: Mode) -> str:
    if mode == "hype":
        return "хайлайт"
    if mode == "stories":
        return "истории"
    return "ну да"


def _grain(img: Image.Image, amount: int = 18) -> Image.Image:
    noise = Image.effect_noise(img.size, amount).convert("L")
    noise = ImageEnhance.Contrast(noise).enhance(1.4)
    colored = Image.merge("RGB", (noise, noise, noise))
    return Image.blend(img.convert("RGB"), colored, 0.14)


def _bottom_gradient(draw: ImageDraw.ImageDraw, size: tuple[int, int], strength: int) -> None:
    w, h = size
    band = int(h * 0.55)
    for i in range(band):
        alpha = int(strength * (i / band) ** 1.4)
        y = h - band + i
        draw.line([(0, y), (w, y)], fill=(0, 0, 0, alpha))


def _badge(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    origin: tuple[int, int] = (48, 40),
) -> None:
    x, y = origin
    bbox = draw.textbbox((x, y), text, font=font)
    pad = 12
    draw.rounded_rectangle(
        [bbox[0] - pad, bbox[1] - 6, bbox[2] + pad, bbox[3] + 8],
        radius=4,
        fill=(210, 198, 170, 230),
        outline=(20, 16, 12, 255),
        width=2,
    )
    draw.text((x, y), text, font=font, fill=(16, 12, 10))


def _stroked_text(
    overlay: Image.Image,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    *,
    y: int,
    width: int = COVER_W,
) -> None:
    dummy = ImageDraw.Draw(overlay)
    bbox = dummy.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    x = max(40, (width - tw) // 2)
    layer = Image.new("RGBA", overlay.size, (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    rad = 4
    for dx in range(-rad, rad + 1):
        for dy in range(-rad, rad + 1):
            if dx * dx + dy * dy > rad * rad:
                continue
            ld.text((x + dx, y + dy), text, font=font, fill=(0, 0, 0, 255))
    layer = layer.filter(ImageFilter.SMOOTH)
    overlay.alpha_composite(layer)
    ImageDraw.Draw(overlay).text((x, y), text, font=font, fill=(236, 228, 210, 255))


def _bar_text(
    overlay: Image.Image,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    *,
    y: int,
    width: int,
) -> None:
    dummy = ImageDraw.Draw(overlay)
    bbox = dummy.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    x = max(24, (width - tw) // 2)
    # Pillow's default text origin sits above the visible glyph bbox. Offset by
    # bbox.top so `y` means the actual painted top and vertical padding is equal.
    dummy.text((x, y - bbox[1]), text, font=font, fill=(255, 255, 255, 255))


def _wrap(text: str, font: ImageFont.ImageFont, max_w: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur: list[str] = []
    draw = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    for w in words:
        trial = " ".join(cur + [w])
        bbox = draw.textbbox((0, 0), trial, font=font)
        if bbox[2] - bbox[0] > max_w and cur:
            lines.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
    if cur:
        lines.append(" ".join(cur))
    return lines or [text]


def _font(size: int, *, black: bool) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = []
    if black:
        candidates += [
            Path(r"C:\Windows\Fonts\ariblk.ttf"),
            Path(r"C:\Windows\Fonts\ARIBLK.TTF"),
            Path(r"C:\Windows\Fonts\seguibl.ttf"),
            Path(r"C:\Windows\Fonts\SegoeUI-Black.ttf"),
        ]
    candidates += [
        Path(r"C:\Windows\Fonts\arialbd.ttf"),
        Path(r"C:\Windows\Fonts\ARIALBD.TTF"),
        Path(r"C:\Windows\Fonts\segoeuib.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()
