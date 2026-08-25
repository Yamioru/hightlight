from __future__ import annotations

import re
from dataclasses import dataclass, field

from highlight.config import format_ts_short, youtube_t_url
from highlight.models import HighlightClip

_YT_CHAPTER_MIN = 10.0
_TC_HEAD = re.compile(
    r"^(таймкоды?(?:\s+хайлайта|\s+стрима)?|на стриме|моменты на стриме)\s*:",
    re.I,
)
_TC_LINE = re.compile(r"^\d{1,2}:\d{2}(?::\d{2})?\s*[—–\-]")
_KIND_TITLE = {
    "greeting": "Приветствие",
    "farewell": "Прощание",
    "hook": "Хайп",
}


@dataclass
class Chapter:
    t: float
    title: str
    stream: float | None = None
    extras: list[tuple[str, float]] = field(default_factory=list)


def capitalize_line(text: str) -> str:
    """Uppercase the first letter (Latin/Cyrillic); leave the rest as-is."""
    s = (text or "").strip()
    if not s:
        return ""
    for i, ch in enumerate(s):
        if ch.isalpha():
            return s[:i] + ch.upper() + s[i + 1 :]
    return s


def capitalize_text(text: str) -> str:
    """Capitalize the first letter of every non-empty line (skip bare URLs)."""
    lines = (text or "").replace("\r\n", "\n").split("\n")
    out: list[str] = []
    for line in lines:
        raw = line.strip()
        if not raw:
            out.append("")
            continue
        if raw.startswith("http://") or raw.startswith("https://"):
            out.append(raw)
            continue
        out.append(capitalize_line(line))
    return "\n".join(out).strip()


def apply_real_chapters(
    description: str,
    clips: list[HighlightClip],
    *,
    video_id: str,
    intro_sec: float,
    bridge_sec: float,
    credits_sec: float = 0.0,
) -> str:
    prose = capitalize_text(strip_timecode_block(description))
    block = format_timecode_blocks(
        clips,
        video_id=video_id,
        intro_sec=intro_sec,
        bridge_sec=bridge_sec,
        credits_sec=credits_sec,
    )
    if not block:
        return prose
    if prose:
        return prose.rstrip() + "\n\n" + block
    return block


def strip_timecode_block(text: str) -> str:
    lines = (text or "").replace("\r\n", "\n").split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    cut = len(lines)
    i = len(lines) - 1
    while i >= 0:
        raw = lines[i].strip()
        if not raw:
            i -= 1
            continue
        if (
            _TC_LINE.match(raw)
            or _TC_HEAD.match(raw)
            or "youtu.be/" in raw
            or "youtube.com/" in raw
            or " ·  стрим " in raw
            or raw.startswith("стрим ")
        ):
            cut = i
            i -= 1
            continue
        break
    while cut > 0 and not lines[cut - 1].strip():
        cut -= 1
    return "\n".join(lines[:cut]).strip()


def format_timecode_blocks(
    clips: list[HighlightClip],
    *,
    video_id: str,
    intro_sec: float,
    bridge_sec: float,
    credits_sec: float = 0.0,
) -> str:
    hl, stream = _chapter_and_stream_lines(
        clips,
        video_id=video_id,
        intro_sec=intro_sec,
        bridge_sec=bridge_sec,
        credits_sec=credits_sec,
    )
    if not hl:
        return ""
    parts = ["Таймкоды:", *hl]
    if stream:
        parts += ["", "На стриме:", *stream]
    return "\n".join(parts)


def format_chapter_lines(
    clips: list[HighlightClip],
    *,
    video_id: str,
    intro_sec: float,
    bridge_sec: float,
    credits_sec: float = 0.0,
) -> list[str]:
    hl, stream = _chapter_and_stream_lines(
        clips,
        video_id=video_id,
        intro_sec=intro_sec,
        bridge_sec=bridge_sec,
        credits_sec=credits_sec,
    )
    if not stream:
        return hl
    return [*hl, "", "На стриме:", *stream]


def format_title_file(
    title: str,
    title_alt: list[str],
    description: str,
) -> str:
    """title.txt: capitalized title / alts / description (+ chapters already inside)."""
    head = capitalize_line(title)
    alts = [capitalize_line(a) for a in title_alt if (a or "").strip()]
    prose = capitalize_text(strip_timecode_block(description))
    # Chapter/stream block is already capitalized by format_timecode_blocks.
    block = ""
    full = (description or "").replace("\r\n", "\n")
    stripped = strip_timecode_block(full)
    if stripped and full.startswith(stripped):
        block = full[len(stripped) :].lstrip("\n")
    elif not stripped:
        block = full.strip()
    body = prose
    if prose and block:
        body = prose + "\n\n" + block.strip()
    elif block:
        body = block.strip()
    parts = [head]
    if alts:
        parts.append("")
        parts.extend(alts)
    if body:
        parts.append("")
        parts.append(body)
    return "\n".join(parts).rstrip() + "\n"


def _chapter_and_stream_lines(
    clips: list[HighlightClip],
    *,
    video_id: str,
    intro_sec: float,
    bridge_sec: float,
    credits_sec: float,
) -> tuple[list[str], list[str]]:
    chapters = build_chapters(
        clips,
        intro_sec=intro_sec,
        bridge_sec=bridge_sec,
        credits_sec=credits_sec,
    )
    hl: list[str] = []
    stream: list[str] = []
    for ch in chapters:
        hl.append(f"{format_ts_short(ch.t)} — {ch.title}")
        if ch.extras:
            points = list(ch.extras)
        elif ch.stream is not None:
            points = [(ch.title, ch.stream)]
        else:
            points = []
        seen: set[tuple[str, int]] = set()
        for label, src in points:
            key = (label, int(src))
            if key in seen:
                continue
            seen.add(key)
            line = capitalize_line(label)
            if video_id:
                line += f"  {youtube_t_url(video_id, src)}"
            stream.append(line)
    return hl, stream


def build_chapters(
    clips: list[HighlightClip],
    *,
    intro_sec: float,
    bridge_sec: float,
    credits_sec: float = 0.0,
) -> list[Chapter]:
    raw: list[Chapter] = [Chapter(0.0, "Заставка")]
    t = max(0.0, intro_sec)
    bridge_left = max(0.0, bridge_sec)
    hook_group: list[HighlightClip] = []

    def flush_hooks() -> None:
        nonlocal hook_group
        if not hook_group:
            return
        extras = [(_clip_title(h), h.start) for h in hook_group]
        raw.append(Chapter(t_at_hooks, "Хайп", None, extras))
        hook_group = []

    t_at_hooks = t
    for clip in clips:
        if clip.kind == "hook":
            if not hook_group:
                t_at_hooks = t
            hook_group.append(clip)
            t += clip.duration
            continue
        flush_hooks()
        if clip.kind == "greeting" and bridge_left:
            t += bridge_left
            bridge_left = 0.0
        raw.append(Chapter(t, _clip_title(clip), clip.start))
        t += clip.duration
    flush_hooks()
    if credits_sec > 0.4:
        raw.append(Chapter(t, "Титры чата"))
    return _merge_short(raw)


def _merge_short(chapters: list[Chapter]) -> list[Chapter]:
    if not chapters:
        return chapters
    out = [chapters[0]]
    for ch in chapters[1:]:
        prev = out[-1]
        if ch.t - prev.t < _YT_CHAPTER_MIN:
            if ch.stream is not None:
                prev.extras.append((ch.title, ch.stream))
            prev.extras.extend(ch.extras)
            if prev.title == "Заставка" and ch.title != "Заставка":
                prev.title = ch.title
                if prev.stream is None:
                    prev.stream = ch.stream
            continue
        out.append(ch)
    if out[0].t != 0:
        out[0].t = 0.0
    return out


def _clip_title(clip: HighlightClip) -> str:
    if clip.kind in {"greeting", "farewell"}:
        return _KIND_TITLE[clip.kind]
    text = (clip.hook or "").strip().replace("\n", " ")
    if ";" in text:
        text = text.split(";", 1)[0].strip()
    if not text:
        text = _KIND_TITLE.get(clip.kind, clip.kind)
    if len(text) > 72:
        text = text[:69].rstrip() + "…"
    return capitalize_line(text)
