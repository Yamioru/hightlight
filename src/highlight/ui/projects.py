from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from highlight.config import HIGHLIGHT_YT_ID_FILE, load_highlight_youtube_id
from highlight.shorts import load_short_candidates, load_shorts_index


def output_root(path: Path) -> Path:
    return path.expanduser().resolve()


def project_dir(root: Path, stream_id: str) -> Path:
    sid = _safe_id(stream_id)
    return output_root(root) / sid


def highlight_dir(root: Path, stream_id: str) -> Path:
    return project_dir(root, stream_id) / "highlight"


def _safe_id(stream_id: str) -> str:
    sid = (stream_id or "").strip()
    if not sid or sid in {".", ".."} or "/" in sid or "\\" in sid:
        raise ValueError("Некорректный id стрима")
    if any(ch in sid for ch in '<>:"|?*'):
        raise ValueError("Некорректный id стрима")
    return sid


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return raw if isinstance(raw, dict) else {}


def _first_line(path: Path) -> str:
    if not path.is_file():
        return ""
    try:
        text = path.read_text(encoding="utf-8").strip()
    except Exception:
        return ""
    return text.splitlines()[0].strip() if text else ""


def project_payload(root: Path, stream_id: str) -> dict[str, Any]:
    work = project_dir(root, stream_id)
    hl = work / "highlight"
    short = hl / "short"
    meta = _read_json(work / "meta.json")
    plan = _read_json(hl / "highlight.json")
    title = (
        str(plan.get("title") or "").strip()
        or _first_line(hl / "title.txt")
        or str(meta.get("title") or "").strip()
        or stream_id
    )
    covers_dir = hl / "covers_ab"
    covers = []
    if covers_dir.is_dir():
        covers = sorted(p.name for p in covers_dir.glob("*.jpg") if p.is_file())
    yt_id = load_highlight_youtube_id(hl) if hl.is_dir() else ""
    shorts = _shorts_payload(hl)
    short_candidates = []
    for plan_row in load_short_candidates(hl):
        story = plan_row.story
        if story is None:
            continue
        short_candidates.append(
            {
                "rank": plan_row.rank,
                "title": plan_row.title,
                "cta": plan_row.cta,
                "reason": plan_row.reason,
                "start": story.start,
                "end": story.end,
                "duration": story.duration,
                "game_crop_norm": list(plan_row.game_crop_norm or []),
                "stream_url": (
                    f"https://youtu.be/{stream_id}?t={max(0, int(story.start))}"
                ),
            }
        )
    mtime = 0.0
    if work.is_dir():
        try:
            mtime = work.stat().st_mtime
        except OSError:
            mtime = 0.0
    return {
        "id": stream_id,
        "title": title,
        "source_title": str(meta.get("title") or ""),
        "uploader": str(meta.get("uploader") or ""),
        "mtime": mtime,
        "url": f"https://www.youtube.com/watch?v={stream_id}",
        "has_highlight": (hl / "highlight.mp4").is_file(),
        "can_resume": bool(meta) and not (hl / "highlight.mp4").is_file(),
        "has_highlight_json": (hl / "highlight.json").is_file(),
        "has_cover": (hl / "cover.jpg").is_file(),
        "has_title": (hl / "title.txt").is_file(),
        "has_short": (short / "short.mp4").is_file(),
        "has_short_captions": (short / "short_captions.mp4").is_file(),
        "has_short_title": (short / "title.txt").is_file(),
        "has_short_cover": (short / "cover.jpg").is_file(),
        "shorts": shorts,
        "shorts_count": len(shorts),
        "short_candidates": short_candidates,
        "has_webcam_box": (hl / "webcam_box.json").is_file(),
        "youtube_id": yt_id,
        "youtube_id_file": HIGHLIGHT_YT_ID_FILE,
        "covers_ab": covers,
        "paths": {
            "work": str(work),
            "highlight": str(hl),
            "short": str(short),
        },
    }


def _shorts_payload(hl: Path) -> list[dict[str, Any]]:
    rows = load_shorts_index(hl)
    out: list[dict[str, Any]] = []
    for row in rows:
        folder = hl / str(row["dir"])
        has_plain = (folder / "short.mp4").is_file()
        has_cap = (folder / "short_captions.mp4").is_file()
        default = "short_captions" if has_cap else ("short" if has_plain else "")
        title = str(row.get("title") or "").strip() or _first_line(folder / "title.txt")
        out.append(
            {
                "rank": int(row["rank"]),
                "dir": str(row["dir"]),
                "title": title,
                "include_hooks": bool(row.get("include_hooks", int(row["rank"]) == 1)),
                "has_short": has_plain,
                "has_short_captions": has_cap,
                "has_title": (folder / "title.txt").is_file(),
                "has_cover": (folder / "cover.jpg").is_file(),
                "default_file": default,
            }
        )
    return out


def list_projects(root: Path) -> list[dict[str, Any]]:
    base = output_root(root)
    if not base.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for child in base.iterdir():
        if not child.is_dir():
            continue
        try:
            rows.append(project_payload(base, child.name))
        except ValueError:
            continue
    rows.sort(key=lambda r: float(r.get("mtime") or 0), reverse=True)
    return rows


def resolve_under_project(root: Path, stream_id: str, rel: str) -> Path:
    """Resolve a relative path inside output/<id>/; reject escapes."""
    work = project_dir(root, stream_id).resolve()
    raw = (rel or "").replace("\\", "/").lstrip("/")
    if not raw or ".." in Path(raw).parts:
        raise ValueError("Некорректный путь")
    path = (work / raw).resolve()
    if path != work and work not in path.parents:
        raise ValueError("Путь вне проекта")
    return path
