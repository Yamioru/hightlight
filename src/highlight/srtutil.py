from __future__ import annotations

from pathlib import Path

from highlight.models import HighlightClip, Utterance


def write_highlight_srt(
    path: Path,
    clips: list[HighlightClip],
    utterances: list[Utterance],
    *,
    stories: bool = False,
    offset: float = 0.0,
    bridge_sec: float = 0.0,
) -> Path:
    """SRT относительно готового ролика (интро и bridge сдвигают таймкоды)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    t = max(0.0, offset)
    idx = 1
    blocks: list[str] = []
    bridge_left = max(0.0, bridge_sec)
    for clip in clips:
        if clip.kind == "greeting" and bridge_left:
            t += bridge_left
            bridge_left = 0.0
        for u in utterances:
            if u.end <= clip.start or u.start >= clip.end:
                continue
            rel_s = max(0.0, u.start - clip.start)
            rel_e = min(clip.duration, u.end - clip.start)
            if rel_e - rel_s < 0.2:
                continue
            start = t + rel_s
            end = t + rel_e
            text = u.text.strip()
            if not text:
                continue
            blocks.append(
                f"{idx}\n{_srt_ts(start)} --> {_srt_ts(end)}\n{text}\n"
            )
            idx += 1
        t += clip.duration
    path.write_text("\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")
    return path


def _srt_ts(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    if ms >= 1000:
        ms = 0
        s += 1
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
