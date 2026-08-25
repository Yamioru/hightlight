from __future__ import annotations

import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from highlight.config import (
    ROOT,
    WEBCAM_MAX_H_RATIO,
    WEBCAM_MAX_W_RATIO,
    WEBCAM_MIN_H_RATIO,
    WEBCAM_MIN_W_RATIO,
)
from highlight.cover import COVER_H, COVER_W, overlay_cover_text, underground_grade
from highlight.models import Mode

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

BG_PROMPT = (
    "grimy underground stream thumbnail background, dirty film grain, crushed blacks, "
    "sickly color grade, post-ironic anti-hype, based on this video game screenshot, "
    "no text, no letters, no watermark, no webcam, no UI"
)

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)


def render_splash(
    frame_path: Path,
    dest: Path,
    *,
    mode: Mode,
    lines: list[str],
    work: Path,
    strength: float = 0.55,
    face_height_ratio: float = 0.72,
    no_text: bool = False,
) -> Path:
    """Local cover: SDXL-Turbo game bg + rembg webcam face, Pillow text."""
    work.mkdir(parents=True, exist_ok=True)
    img = Image.open(frame_path).convert("RGB")
    cam = _detect_webcam(img)
    face_rgba = _cutout_face(cam) if cam is not None else None
    if face_rgba is not None:
        face_rgba.save(work / "webcam_cutout.png", "PNG")
    game = img.resize((COVER_W, COVER_H), Image.Resampling.LANCZOS)
    game.save(work / "game_frame.jpg", "JPEG", quality=90)

    bg = _sdxl_background(
        game, work / "splash_bg.jpg", strength=strength
    )
    if bg is None:
        bg = underground_grade(game)

    if face_rgba is not None:
        bg = _paste_face(bg, face_rgba, height_ratio=face_height_ratio)

    dest.parent.mkdir(parents=True, exist_ok=True)
    if no_text:
        bg.convert("RGB").save(dest, "JPEG", quality=92)
        return dest
    overlay_cover_text(bg, dest, mode=mode, lines=lines)
    return dest


def frame_has_streamer_face(frame_path: Path) -> bool:
    try:
        img = Image.open(frame_path).convert("RGB")
    except Exception:
        return False
    return _detect_webcam(img) is not None


def intro_still(
    frame_path: Path, dest: Path, *, size: tuple[int, int] = (1920, 1080)
) -> tuple[Path, tuple[int, int, int, int] | None]:
    """Full-frame 1920×1080 underground grade (no crop, no text). Webcam box in dest pixels."""
    img = Image.open(frame_path).convert("RGB")
    box = webcam_box(img)
    graded = underground_grade(img, size=size)
    dest.parent.mkdir(parents=True, exist_ok=True)
    graded.save(dest, "JPEG", quality=95)
    mapped: tuple[int, int, int, int] | None = None
    if box is not None:
        sx = size[0] / max(1, img.width)
        sy = size[1] / max(1, img.height)
        mapped = (
            int(box[0] * sx),
            int(box[1] * sy),
            int(box[2] * sx),
            int(box[3] * sy),
        )
    return dest, mapped


def webcam_box(img: Image.Image) -> tuple[int, int, int, int] | None:
    """Padded corner-webcam rect (left, top, right, bottom) in image pixels."""
    hit = confident_webcam_box(img, min_score=0.5)
    return None if hit is None else hit[0]


def confident_webcam_box(
    img: Image.Image, *, min_score: float = 0.5
) -> tuple[tuple[int, int, int, int], float] | None:
    """Find streamer webcam via faces in corners (YuNet + Haar), not a tight face crop."""
    w, h = img.size
    faces = _faces_full_and_corners(img)
    if not faces:
        return None
    ranked: list[tuple[float, tuple[int, int, int, int], float]] = []
    area_frame = float(w * h)
    for x, y, fw, fh, score in faces:
        if score < min_score:
            continue
        cx, cy = x + fw / 2, y + fh / 2
        nx, ny = cx / w, cy / h
        face_area = fw * fh / area_frame
        # Overlay cam is a modest corner face; huge = in-game character, tiny = noise.
        if face_area > 0.18 or face_area < 0.0015:
            continue
        # Prefer true corners; still allow lower-third cams (not dead center).
        in_dead_center = 0.32 < nx < 0.68 and 0.28 < ny < 0.72
        if in_dead_center:
            continue
        corner = min(nx, 1 - nx) + min(ny, 1 - ny)
        skin = _skin_ratio(img.crop((x, y, x + fw, y + fh)))
        if skin < 0.04:
            continue
        rank = score * (1.6 - corner) * (0.5 + min(0.5, skin)) * (fw * fh)
        ranked.append((rank, (x, y, fw, fh), score))
    if not ranked:
        return None
    ranked.sort(key=lambda t: t[0], reverse=True)
    for _rank, (x, y, fw, fh), score in ranked:
        pad_x, pad_y = int(fw * 1.15), int(fh * 1.05)
        l = max(0, x - pad_x)
        t = max(0, y - pad_y)
        r = min(w, x + fw + pad_x)
        b = min(h, y + fh + int(fh * 0.85))
        crop = img.crop((l, t, r, b))
        if _looks_like_chat(crop):
            continue
        box = expand_webcam_slot((l, t, r, b), w, h)
        return box, float(score)
    return None


def expand_webcam_slot(
    box: tuple[int, int, int, int], width: int, height: int
) -> tuple[int, int, int, int]:
    """Grow a face crop to overlay size around the face; snap to an edge only if close."""
    l, t, r, b = box
    bw, bh = max(1, r - l), max(1, b - t)
    min_w = int(width * WEBCAM_MIN_W_RATIO)
    min_h = int(height * WEBCAM_MIN_H_RATIO)
    max_w = int(width * WEBCAM_MAX_W_RATIO)
    max_h = int(height * WEBCAM_MAX_H_RATIO)
    need_w = min(max(bw, min_w), max_w)
    need_h = min(max(bh, min_h), max_h)
    cx, cy = (l + r) / 2, (t + b) / 2
    l = int(round(cx - need_w / 2))
    t = int(round(cy - need_h / 2))
    r = l + need_w
    b = t + need_h
    if l < 0:
        r -= l
        l = 0
    if t < 0:
        b -= t
        t = 0
    if r > width:
        l -= r - width
        r = width
    if b > height:
        t -= b - height
        b = height
    l, t = max(0, l), max(0, t)
    r, b = min(width, r), min(height, b)
    edge = 0.14
    margin_x = max(8, int(width * 0.01))
    margin_y = max(8, int(height * 0.01))
    ncx, ncy = cx / max(1, width), cy / max(1, height)
    if ncx < edge:
        l = margin_x
        r = min(width, l + need_w)
    elif ncx > 1 - edge:
        r = width - margin_x
        l = max(0, r - need_w)
    if ncy < edge:
        t = margin_y
        b = min(height, t + need_h)
    elif ncy > 1 - edge:
        b = height - margin_y
        t = max(0, b - need_h)
    if r - l < 40 or b - t < 40:
        return box
    return (l, t, r, b)


def box_iou(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> float:
    al, at, ar, ab = a
    bl, bt, br, bb = b
    ix1, iy1 = max(al, bl), max(at, bt)
    ix2, iy2 = min(ar, br), min(ab, bb)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ar - al) * (ab - at))
    area_b = max(1, (br - bl) * (bb - bt))
    return inter / float(area_a + area_b - inter)


def box_center_in(
    inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]
) -> bool:
    cx = (inner[0] + inner[2]) / 2
    cy = (inner[1] + inner[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def _sdxl_background(
    src: Image.Image,
    dest: Path,
    *,
    strength: float = 0.55,
    steps: int = 4,
) -> Image.Image | None:
    if dest.exists() and dest.stat().st_size > 2000:
        dest.unlink()
    try:
        import torch
        from diffusers import AutoPipelineForImage2Image
    except Exception:
        return None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        return None
    try:
        pipe = AutoPipelineForImage2Image.from_pretrained(
            "stabilityai/sdxl-turbo",
            torch_dtype=torch.float16,
            variant="fp16",
        )
        pipe.to(device)
        init = src.convert("RGB").resize((1280, 720), Image.Resampling.LANCZOS)
        out = pipe(
            prompt=BG_PROMPT,
            image=init,
            num_inference_steps=max(2, int(steps)),
            strength=max(0.25, min(0.9, float(strength))),
            guidance_scale=0.0,
        ).images[0]
        img = out.resize((COVER_W, COVER_H), Image.Resampling.LANCZOS)
        img.save(dest, "JPEG", quality=92)
        return img
    except Exception:
        return None
    finally:
        try:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _cutout_face(cam: Image.Image) -> Image.Image | None:
    try:
        from rembg import remove
    except Exception:
        return cam.convert("RGBA")
    try:
        out = remove(cam.convert("RGB"))
        if isinstance(out, Image.Image):
            return out.convert("RGBA")
        from io import BytesIO

        return Image.open(BytesIO(out)).convert("RGBA")
    except Exception:
        return cam.convert("RGBA")


def _detect_webcam(img: Image.Image) -> Image.Image | None:
    box = webcam_box(img)
    if box is None:
        return None
    crop = img.crop(box)
    if crop.width < 40 or crop.height < 40:
        return None
    return crop


def _yunet_faces(img: Image.Image) -> list[tuple[int, int, int, int]]:
    return [(x, y, fw, fh) for x, y, fw, fh, _score in _yunet_faces_scored(img)]


def _yunet_faces_scored(
    img: Image.Image,
    *,
    min_face: int = 24,
    score_th: float = 0.5,
) -> list[tuple[int, int, int, int, float]]:
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
    try:
        import cv2
        import numpy as np
    except Exception:
        return []
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except Exception:
        pass
    model = _yunet_model()
    if model is None:
        return []
    arr = np.array(img.convert("RGB"))
    h, w = arr.shape[:2]
    try:
        det = cv2.FaceDetectorYN.create(str(model), "", (w, h), float(score_th), 0.3, 5000)
        det.setInputSize((w, h))
        _retval, faces = det.detect(arr)
    except Exception:
        return []
    if faces is None or len(faces) == 0:
        return []
    out: list[tuple[int, int, int, int, float]] = []
    for row in faces:
        x, y, fw, fh = [int(v) for v in row[:4]]
        score = float(row[14]) if len(row) > 14 else 0.7
        if fw < min_face or fh < min_face:
            continue
        out.append((max(0, x), max(0, y), fw, fh, score))
    return out


def _faces_full_and_corners(
    img: Image.Image,
) -> list[tuple[int, int, int, int, float]]:
    """YuNet on the full frame plus upscaled corner crops; Haar as backup."""
    w, h = img.size
    found: list[tuple[int, int, int, int, float]] = []
    found.extend(_yunet_faces_scored(img, min_face=28, score_th=0.45))
    # Webcam overlays are small; search each corner at 1.8× so the face is easier.
    regions = (
        (0.0, 0.0, 0.48, 0.55),
        (0.52, 0.0, 1.0, 0.55),
        (0.0, 0.45, 0.48, 1.0),
        (0.52, 0.45, 1.0, 1.0),
    )
    scale = 1.8
    for nx0, ny0, nx1, ny1 in regions:
        x0, y0 = int(nx0 * w), int(ny0 * h)
        x1, y1 = int(nx1 * w), int(ny1 * h)
        crop = img.crop((x0, y0, x1, y1))
        if crop.width < 40 or crop.height < 40:
            continue
        up = crop.resize(
            (max(80, int(crop.width * scale)), max(80, int(crop.height * scale))),
            Image.Resampling.LANCZOS,
        )
        for x, y, fw, fh, score in _yunet_faces_scored(up, min_face=22, score_th=0.4):
            found.append(
                (
                    x0 + int(x / scale),
                    y0 + int(y / scale),
                    max(8, int(fw / scale)),
                    max(8, int(fh / scale)),
                    score + 0.05,
                )
            )
        for x, y, fw, fh, score in _haar_faces(up):
            found.append(
                (
                    x0 + int(x / scale),
                    y0 + int(y / scale),
                    max(8, int(fw / scale)),
                    max(8, int(fh / scale)),
                    score,
                )
            )
    found.extend(_haar_faces(img))
    return found


def _haar_faces(img: Image.Image) -> list[tuple[int, int, int, int, float]]:
    try:
        import cv2
        import numpy as np
    except Exception:
        return []
    try:
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        det = cv2.CascadeClassifier(path)
        if det.empty():
            return []
        gray = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = det.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=5, minSize=(28, 28))
    except Exception:
        return []
    out: list[tuple[int, int, int, int, float]] = []
    for x, y, fw, fh in faces:
        out.append((int(x), int(y), int(fw), int(fh), 0.62))
    return out


def _skin_ratio(crop: Image.Image) -> float:
    try:
        import cv2
        import numpy as np
    except Exception:
        return 0.2
    arr = np.array(crop.convert("RGB"))
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    skin = cv2.inRange(hsv, (0, 40, 50), (25, 255, 255))
    skin2 = cv2.inRange(hsv, (160, 40, 50), (180, 255, 255))
    return float(((skin > 0) | (skin2 > 0)).mean())


def _yunet_model() -> Path | None:
    dest = ROOT / "assets" / "face_detection_yunet_2023mar.onnx"
    if dest.exists() and dest.stat().st_size > 10_000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        import httpx

        with httpx.Client(follow_redirects=True, timeout=60.0) as client:
            resp = client.get(YUNET_URL)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
        return dest if dest.stat().st_size > 10_000 else None
    except Exception:
        return None


def _looks_like_chat(crop: Image.Image) -> bool:
    """Chat overlays: lots of tiny edges, little skin."""
    try:
        import cv2
        import numpy as np
    except Exception:
        return False
    arr = np.array(crop.convert("RGB"))
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    skin = cv2.inRange(hsv, (0, 40, 50), (25, 255, 255))
    skin2 = cv2.inRange(hsv, (160, 40, 50), (180, 255, 255))
    skin_ratio = float(((skin > 0) | (skin2 > 0)).mean())
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 80, 180)
    edge_ratio = float((edges > 0).mean())
    if skin_ratio < 0.08 and edge_ratio > 0.12:
        return True
    if skin_ratio < 0.04:
        return True
    return False


def _paste_face(
    bg: Image.Image, face: Image.Image, *, height_ratio: float = 0.72
) -> Image.Image:
    bg = bg.convert("RGBA").resize((COVER_W, COVER_H), Image.Resampling.LANCZOS)
    face = face.convert("RGBA")
    target_h = int(COVER_H * max(0.4, min(0.92, height_ratio)))
    ratio = target_h / max(1, face.height)
    tw = max(80, int(face.width * ratio))
    face = face.resize((tw, target_h), Image.Resampling.LANCZOS)
    rgb = ImageEnhance.Contrast(face.convert("RGB")).enhance(1.12)
    face = Image.merge("RGBA", (*rgb.split(), face.split()[-1]))
    layer = Image.new("RGBA", bg.size, (0, 0, 0, 0))
    x = COVER_W - face.width - 36
    y = COVER_H - face.height - 48
    shadow = Image.new("RGBA", (face.width + 28, face.height + 28), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.ellipse(
        [0, int(face.height * 0.72), shadow.width, shadow.height], fill=(0, 0, 0, 110)
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(10))
    layer.alpha_composite(shadow, (x - 10, y + 8))
    layer.alpha_composite(face, (x, y))
    return Image.alpha_composite(bg, layer).convert("RGB")
