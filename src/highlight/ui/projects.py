from __future__ import annotations

import json
import shutil
import time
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


def _win_file_busy(exc: OSError) -> bool:
    win = getattr(exc, "winerror", None)
    return win in {5, 32} or getattr(exc, "errno", None) in {11, 13, 16}


def delete_project(root: Path, stream_id: str) -> Path:
    """Remove output/<id>/ entirely (source, ASR, highlight, shorts)."""
    base = output_root(root).resolve()
    work = project_dir(root, stream_id).resolve()
    if work == base or base not in work.parents:
        raise ValueError("Некорректный путь проекта")
    if not work.is_dir():
        raise FileNotFoundError(work)
    last: OSError | None = None
    for i in range(12):
        try:
            shutil.rmtree(work)
            return work
        except OSError as exc:
            last = exc
            if not _win_file_busy(exc):
                raise
            time.sleep(0.25 * (i + 1))
    if last is not None:
        raise last
    return work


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
    shorts = _shorts_payload(hl, stream_id)
    draft_shorts = _draft_shorts_payload(hl, stream_id)
    draft_by_rank = {int(row["rank"]): row for row in draft_shorts}
    short_candidates = []
    for plan_row in load_short_candidates(hl):
        story = plan_row.story
        if story is None:
            continue
        draft = draft_by_rank.get(int(plan_row.rank))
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
                "has_draft": bool(draft),
                "draft_src": (draft or {}).get("src") or "",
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
    highlight_mp4 = hl / "highlight.mp4"
    preview = _preview_payload(
        stream_id,
        title,
        highlight_mp4 if highlight_mp4.is_file() else None,
        draft_shorts,
        shorts,
    )
    return {
        "id": stream_id,
        "title": title,
        "source_title": str(meta.get("title") or ""),
        "uploader": str(meta.get("uploader") or ""),
        "mtime": mtime,
        "url": f"https://www.youtube.com/watch?v={stream_id}",
        "has_highlight": highlight_mp4.is_file(),
        "can_resume": bool(meta) and not highlight_mp4.is_file(),
        "has_highlight_json": (hl / "highlight.json").is_file(),
        "has_cover": (hl / "cover.jpg").is_file(),
        "has_title": (hl / "title.txt").is_file(),
        "has_short": (short / "short.mp4").is_file(),
        "has_short_captions": (short / "short_captions.mp4").is_file(),
        "has_short_title": (short / "title.txt").is_file(),
        "has_short_cover": (short / "cover.jpg").is_file(),
        "shorts": shorts,
        "shorts_count": len(shorts),
        "draft_shorts": draft_shorts,
        "preview": preview,
        "short_candidates": short_candidates,
        "has_webcam_box": (hl / "webcam_box.json").is_file(),
        "has_audio": (work / "cache" / "audio.wav").is_file(),
        "youtube_id": yt_id,
        "youtube_id_file": HIGHLIGHT_YT_ID_FILE,
        "covers_ab": covers,
        "paths": {
            "work": str(work),
            "highlight": str(hl),
            "short": str(short),
        },
    }


def _file_src(stream_id: str, rel: str, path: Path | None = None) -> str:
    url = f"/api/files/{stream_id}/{rel.replace(chr(92), '/')}"
    stamp = path if path is not None else None
    if stamp is not None and stamp.is_file():
        try:
            url += f"?v={stamp.stat().st_mtime_ns}"
        except OSError:
            pass
    return url


def _draft_shorts_payload(hl: Path, stream_id: str) -> list[dict[str, Any]]:
    root = hl / "shorts_draft"
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for child in sorted(root.iterdir(), key=lambda p: p.name):
        if not child.is_dir() or not child.name.isdigit():
            continue
        mp4 = child / "short.mp4"
        if not mp4.is_file():
            continue
        rank = int(child.name)
        out.append(
            {
                "rank": rank,
                "title": _first_line(child / "title.txt") or f"#{rank}",
                "src": _file_src(
                    stream_id, f"highlight/shorts_draft/{rank}/short.mp4", mp4
                ),
            }
        )
    return out


def _preview_payload(
    stream_id: str,
    title: str,
    highlight_mp4: Path | None,
    draft_shorts: list[dict[str, Any]],
    shorts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if highlight_mp4 is not None:
        items.append(
            {
                "key": "highlight",
                "kind": "highlight",
                "rank": 0,
                "title": title,
                "label": "хайлайт",
                "src": _file_src(stream_id, "highlight/highlight.mp4", highlight_mp4),
                "portrait": False,
            }
        )
    for row in draft_shorts:
        rank = int(row["rank"])
        items.append(
            {
                "key": f"draft-{rank}",
                "kind": "draft",
                "rank": rank,
                "title": row.get("title") or f"#{rank}",
                "label": f"черновик #{rank}",
                "src": row["src"],
                "portrait": True,
            }
        )
    for row in shorts:
        if not row.get("has_short"):
            continue
        rank = int(row["rank"])
        rel = f"highlight/{row['dir']}/short.mp4"
        items.append(
            {
                "key": f"final-{rank}",
                "kind": "final",
                "rank": rank,
                "title": row.get("title") or f"#{rank}",
                "label": f"1080p #{rank}",
                "src": row.get("src") or _file_src(stream_id, rel),
                "portrait": True,
            }
        )
    return items


def _shorts_payload(hl: Path, stream_id: str = "") -> list[dict[str, Any]]:
    rows = load_shorts_index(hl)
    # Union with on-disk dirs: a manual 1080p rebuild rewrites shorts.json,
    # and older finals must not vanish from the UI while their files exist.
    known_dirs = {str(row["dir"]) for row in rows}
    extras: list[dict[str, Any]] = []
    hero = hl / "short"
    if "short" not in known_dirs and (hero / "short.mp4").is_file():
        extras.append(
            {"rank": 1, "include_hooks": True, "dir": "short", "title": ""}
        )
    shorts_root = hl / "shorts"
    if shorts_root.is_dir():
        for child in sorted(shorts_root.iterdir(), key=lambda p: p.name):
            if not child.is_dir() or not child.name.isdigit():
                continue
            rel = f"shorts/{child.name}"
            if rel in known_dirs or not (child / "short.mp4").is_file():
                continue
            extras.append(
                {
                    "rank": int(child.name),
                    "include_hooks": False,
                    "dir": rel,
                    "title": "",
                }
            )
    if extras:
        rows = sorted([*rows, *extras], key=lambda r: int(r["rank"]))
    out: list[dict[str, Any]] = []
    for row in rows:
        folder = hl / str(row["dir"])
        has_plain = (folder / "short.mp4").is_file()
        has_cap = (folder / "short_captions.mp4").is_file()
        default = "short_captions" if has_cap else ("short" if has_plain else "")
        title = str(row.get("title") or "").strip() or _first_line(folder / "title.txt")
        rel = f"highlight/{str(row['dir']).replace(chr(92), '/')}/short.mp4"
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
                "src": _file_src(stream_id, rel, folder / "short.mp4") if stream_id and has_plain else "",
            }
        )
    return out


def list_projects(root: Path) -> list[dict[str, Any]]:
    base = output_root(root)
    if not base.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for child in base.iterdir():
        if not child.is_dir() or child.name.startswith(("_", ".")):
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
